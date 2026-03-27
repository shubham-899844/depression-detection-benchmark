"""Standard DAIC-WOZ split: train on train, validate on dev, test on test."""
import os, json, csv, random, numpy as np, torch
import torch.nn as nn, torch.nn.functional as F
import soundfile as sf, librosa
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from transformers import WavLMModel
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, classification_report
from collections import defaultdict

random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
device = torch.device("cuda:0")
meta = json.load(open("/home/ubuntu/shubham_DAIC/data/processed/metadata.json"))

def get_utterances(audio_path, transcript_path):
    utts = []
    if not os.path.exists(transcript_path): return utts
    with open(transcript_path) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            if row.get("speaker","").strip() == "Participant":
                s, e = float(row["start_time"]), float(row["stop_time"])
                if 1.0 <= e-s <= 15.0: utts.append((s, e, e-s))
    return utts

def load_split_data(split_items):
    data = []
    for item in split_items:
        if not item["audio_path"] or not os.path.exists(str(item["audio_path"])): continue
        tpath = item["audio_path"].replace("_AUDIO.wav", "_TRANSCRIPT.csv")
        utts = get_utterances(item["audio_path"], tpath)
        if not utts: continue
        utts.sort(key=lambda x: -x[2])
        for start, stop, dur in utts[:20]:
            wav, _ = sf.read(item["audio_path"], start=int(start*16000), stop=int(stop*16000), dtype="float32")
            if wav.ndim > 1: wav = wav.mean(axis=1)
            target = 10*16000
            if len(wav) > target: wav = wav[:target]
            elif len(wav) < target: wav = np.pad(wav, (0, target-len(wav)))
            data.append({"wav": wav, "label": item["phq8_binary"], "sid": item["session_id"]})
    dep = sum(1 for d in data if d["label"]==1)
    return data, dep

print("Loading standard split...")
train_data, tr_dep = load_split_data(meta["train"])
dev_data, dv_dep = load_split_data(meta["dev"])
test_data, te_dep = load_split_data(meta["test"])
print(f"  Train: {len(train_data)} utts ({tr_dep} dep) from 107 sessions")
print(f"  Dev:   {len(dev_data)} utts ({dv_dep} dep) from 35 sessions")
print(f"  Test:  {len(test_data)} utts ({te_dep} dep) from 47 sessions")

class D(Dataset):
    def __init__(self, data): self.data = data
    def __len__(self): return len(self.data)
    def __getitem__(self, i):
        d = self.data[i]
        return torch.from_numpy(d["wav"].astype(np.float32)), \
               torch.tensor(d["label"], dtype=torch.long), d["sid"]

def col(batch):
    ws, ls, si = zip(*batch)
    return torch.stack(ws), torch.stack(ls), list(si)

class WavLMFT(nn.Module):
    def __init__(self):
        super().__init__()
        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base")
        self.wavlm.feature_extractor._freeze_parameters()
        for p in self.wavlm.feature_projection.parameters(): p.requires_grad = False
        for i, layer in enumerate(self.wavlm.encoder.layers):
            if i < 10:
                for p in layer.parameters(): p.requires_grad = False
        self.ssl_attn = nn.Sequential(nn.Linear(768, 128), nn.Tanh(), nn.Linear(128, 1))
        self.head = nn.Sequential(
            nn.Linear(768, 128), nn.GELU(), nn.Dropout(0.5),
            nn.Linear(128, 2))
    def forward(self, wav):
        out = self.wavlm(wav).last_hidden_state
        attn = F.softmax(self.ssl_attn(out), dim=1)
        pooled = (out * attn).sum(1)
        return self.head(pooled)

def sess_eval(sids, probs, labels):
    d = defaultdict(lambda:{"p":[],"l":None})
    for s,p,l in zip(sids,probs,labels): d[s]["p"].append(p); d[s]["l"]=l
    sl=[v["l"] for v in d.values()]
    sp=[int(np.mean([pp[1] for pp in v["p"]])>=0.5) for v in d.values()]
    return f1_score(sl,sp,average="macro",zero_division=0), sl, sp

print("\nBuilding model...")
model = WavLMFT().to(device)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Trainable: {trainable:,}")

tr_dl = DataLoader(D(train_data), batch_size=8, shuffle=True, collate_fn=col, drop_last=True)
dv_dl = DataLoader(D(dev_data), batch_size=8, shuffle=False, collate_fn=col)
te_dl = DataLoader(D(test_data), batch_size=8, shuffle=False, collate_fn=col)

labs = [d["label"] for d in train_data]
c = np.bincount(labs); cw = torch.FloatTensor(len(labs)/(len(c)*c.astype(float))).to(device)
criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)

wavlm_p = [p for n,p in model.named_parameters() if "wavlm" in n and p.requires_grad]
head_p = [p for n,p in model.named_parameters() if "wavlm" not in n]
opt = AdamW([{"params": wavlm_p, "lr": 5e-6}, {"params": head_p, "lr": 1e-3}], weight_decay=0.01)
scaler = GradScaler()

best_val_f1 = 0; best_state = None
print("\n  Training (selecting best model by dev F1)...")
for ep in range(20):
    model.train()
    tl = 0; n = 0
    for w, l, _ in tr_dl:
        w, l = w.to(device), l.to(device)
        opt.zero_grad()
        with autocast(): loss = criterion(model(w), l)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        tl += loss.item(); n += 1

    # Evaluate on DEV for model selection
    model.eval(); ap,al,apr,asid=[],[],[],[]
    with torch.no_grad():
        for w, l, s in dv_dl:
            with autocast(): logits = model(w.to(device))
            pr = torch.softmax(logits.float(), -1).cpu().numpy()
            ap.extend(np.argmax(pr,1).tolist()); al.extend(l.tolist())
            apr.extend(pr.tolist()); asid.extend(s)
    val_f1 = f1_score(al, ap, average="macro", zero_division=0)
    val_sf1, _, _ = sess_eval(asid, apr, al)

    # Also peek at test (for reporting, not selection)
    ap2,al2,apr2,asid2=[],[],[],[]
    with torch.no_grad():
        for w, l, s in te_dl:
            with autocast(): logits = model(w.to(device))
            pr = torch.softmax(logits.float(), -1).cpu().numpy()
            ap2.extend(np.argmax(pr,1).tolist()); al2.extend(l.tolist())
            apr2.extend(pr.tolist()); asid2.extend(s)
    test_sf1, _, _ = sess_eval(asid2, apr2, al2)

    print(f"  Ep {ep+1:2d} | Loss {tl/n:.4f} | Val-F1 {val_f1:.4f} | Val-SF1 {val_sf1:.4f} | Test-SF1 {test_sf1:.4f}")

    if val_sf1 > best_val_f1:
        best_val_f1 = val_sf1
        best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
        best_ep = ep + 1

# Final test with best model
model.load_state_dict(best_state); model.eval()
ap,al,apr,asid=[],[],[],[]
with torch.no_grad():
    for w, l, s in te_dl:
        with autocast(): logits = model(w.to(device))
        pr = torch.softmax(logits.float(), -1).cpu().numpy()
        ap.extend(np.argmax(pr,1).tolist()); al.extend(l.tolist())
        apr.extend(pr.tolist()); asid.extend(s)

test_f1 = f1_score(al, ap, average="macro", zero_division=0)
test_sf1, true_s, pred_s = sess_eval(asid, apr, al)
prec = precision_score(true_s, pred_s, average="macro", zero_division=0)
rec = recall_score(true_s, pred_s, average="macro", zero_division=0)
try: auc = roc_auc_score(al, [p[1] for p in apr])
except: auc = 0

print(f"\n{'='*55}")
print(f"  STANDARD SPLIT RESULTS (WavLM-FT, SSL-only)")
print(f"  Best Val Sess-F1: {best_val_f1:.4f} (epoch {best_ep})")
print(f"  Test Seg-F1:      {test_f1:.4f}")
print(f"  Test Sess-F1:     {test_sf1:.4f}")
print(f"  Test Precision:   {prec:.4f}")
print(f"  Test Recall:      {rec:.4f}")
print(f"  Test AUC:         {auc:.4f}")
print(f"  Sessions: {len(true_s)} ({sum(true_s)} dep)")
print(f"{'='*55}")
print(f"\nSession-level classification report:")
print(classification_report(true_s, pred_s, target_names=["Control","Depressed"]))

json.dump({"best_val_sf1": best_val_f1, "best_epoch": best_ep,
           "test_seg_f1": test_f1, "test_sess_f1": test_sf1,
           "test_prec": prec, "test_rec": rec, "test_auc": auc},
    open("/home/ubuntu/shubham_DAIC/results/standard_split.json","w"), indent=2)
print("Saved!")
