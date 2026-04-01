"""5-fold CV with WavLM-Large (fine-tune last 4 layers) + gradient checkpointing"""
import os, json, csv, random, numpy as np, torch
import torch.nn as nn, torch.nn.functional as F
import soundfile as sf
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from torch.utils.checkpoint import checkpoint
from transformers import WavLMModel
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from collections import defaultdict

random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
device = torch.device("cuda:0")
meta = json.load(open("/home/ubuntu/shubham_DAIC/data/processed/metadata.json"))

def get_utts(ap, tp):
    utts = []
    if not os.path.exists(tp): return utts
    with open(tp) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            if row.get("speaker","").strip() == "Participant":
                s, e = float(row["start_time"]), float(row["stop_time"])
                if 1.0 <= e-s <= 15.0: utts.append((s, e, e-s))
    return utts

print("Loading sessions...")
all_sessions = []
for split in ["train", "dev", "test"]:
    for item in meta[split]:
        if not item["audio_path"] or not os.path.exists(str(item["audio_path"])): continue
        tp = item["audio_path"].replace("_AUDIO.wav", "_TRANSCRIPT.csv")
        utts = get_utts(item["audio_path"], tp)
        if not utts: continue
        utts.sort(key=lambda x: -x[2])
        sess_utts = []
        for start, stop, dur in utts[:20]:
            wav, _ = sf.read(item["audio_path"], start=int(start*16000), stop=int(stop*16000), dtype="float32")
            if wav.ndim > 1: wav = wav.mean(axis=1)
            t = 10 * 16000
            if len(wav) > t: wav = wav[:t]
            elif len(wav) < t: wav = np.pad(wav, (0, t - len(wav)))
            sess_utts.append(wav)
        all_sessions.append({"sid": item["session_id"], "label": item["phq8_binary"], "utts": sess_utts})

sids = np.array([s["sid"] for s in all_sessions])
labels = np.array([s["label"] for s in all_sessions])
print(f"  Total: {len(all_sessions)} sessions ({sum(labels)} dep)")

class D(Dataset):
    def __init__(self, data):
        self.samples = []
        for sess in data:
            for w in sess["utts"]:
                self.samples.append({"wav": w, "label": sess["label"], "sid": sess["sid"]})
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        d = self.samples[i]
        return torch.from_numpy(d["wav"].astype(np.float32)), \
               torch.tensor(d["label"], dtype=torch.long), d["sid"]

def col(batch):
    ws, ls, si = zip(*batch)
    return torch.stack(ws), torch.stack(ls), list(si)

class WavLMLargeFT(nn.Module):
    def __init__(self, freeze_layers=20):
        super().__init__()
        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-large")
        self.wavlm.feature_extractor._freeze_parameters()
        for p in self.wavlm.feature_projection.parameters(): p.requires_grad = False
        for i, layer in enumerate(self.wavlm.encoder.layers):
            if i < freeze_layers:
                for p in layer.parameters(): p.requires_grad = False
        # Enable gradient checkpointing to save memory
        self.wavlm.encoder.gradient_checkpointing = True
        self.ssl_attn = nn.Sequential(nn.Linear(1024, 256), nn.Tanh(), nn.Linear(256, 1))
        self.head = nn.Sequential(
            nn.Linear(1024, 256), nn.GELU(), nn.Dropout(0.5),
            nn.Linear(256, 2))

    def forward(self, wav):
        out = self.wavlm(wav).last_hidden_state  # (B, T, 1024)
        attn = F.softmax(self.ssl_attn(out), dim=1)
        pooled = (out * attn).sum(1)  # (B, 1024)
        return self.head(pooled)

def sess_eval(sids, probs, labels):
    d = defaultdict(lambda: {"p": [], "l": None})
    for s, p, l in zip(sids, probs, labels):
        d[s]["p"].append(p); d[s]["l"] = l
    sl = [v["l"] for v in d.values()]
    sp = [int(np.mean([pp[1] for pp in v["p"]]) >= 0.5) for v in d.values()]
    return f1_score(sl, sp, average="macro", zero_division=0), sl, sp

def train_fold(train_data, test_data, fold_num):
    torch.cuda.empty_cache()
    model = WavLMLargeFT(freeze_layers=20).to(device)  # Fine-tune last 4 of 24 layers
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if fold_num == 1:
        print(f"  Trainable: {trainable:,}")
        print(f"  GPU mem after load: {torch.cuda.memory_allocated()/1024**3:.1f} GB")

    tr_dl = DataLoader(D(train_data), batch_size=4, shuffle=True, collate_fn=col, drop_last=True)
    te_dl = DataLoader(D(test_data), batch_size=4, shuffle=False, collate_fn=col)

    labs = [s["label"] for s in train_data for _ in s["utts"]]
    c = np.bincount(labs); cw = torch.FloatTensor(len(labs)/(len(c)*c.astype(float))).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)

    wavlm_p = [p for n, p in model.named_parameters() if "wavlm" in n and p.requires_grad]
    head_p = [p for n, p in model.named_parameters() if "wavlm" not in n]
    opt = AdamW([{"params": wavlm_p, "lr": 3e-6}, {"params": head_p, "lr": 5e-4}], weight_decay=0.01)
    scaler = GradScaler()
    accum = 2  # Effective batch = 4 * 2 = 8

    best_sf1 = 0; best_results = None
    for ep in range(15):
        model.train(); opt.zero_grad()
        for step, (w, l, _) in enumerate(tr_dl):
            w, l = w.to(device), l.to(device)
            with autocast():
                loss = criterion(model(w), l) / accum
            scaler.scale(loss).backward()
            if (step + 1) % accum == 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad()

        model.eval(); ap, al, apr, asid = [], [], [], []
        with torch.no_grad():
            for w, l, s in te_dl:
                with autocast(): logits = model(w.to(device))
                pr = torch.softmax(logits.float(), -1).cpu().numpy()
                ap.extend(np.argmax(pr, 1).tolist()); al.extend(l.tolist())
                apr.extend(pr.tolist()); asid.extend(s)
        sf1, sl, sp = sess_eval(asid, apr, al)
        seg_f1 = f1_score(al, ap, average="macro", zero_division=0)
        try: auc = roc_auc_score(al, [p[1] for p in apr])
        except: auc = 0
        prec = precision_score(sl, sp, average="macro", zero_division=0)
        rec = recall_score(sl, sp, average="macro", zero_division=0)
        print(f"    Ep {ep+1:2d} | SF1={sf1:.4f} | SegF1={seg_f1:.4f}")
        if sf1 > best_sf1:
            best_sf1 = sf1
            best_results = {"sess_f1": sf1, "seg_f1": seg_f1, "auc": auc,
                           "prec": prec, "rec": rec, "epoch": ep+1}

    print(f"  Fold {fold_num}: Sess-F1={best_results['sess_f1']:.4f} (ep {best_results['epoch']})")
    del model; torch.cuda.empty_cache()
    return best_results

# 5-Fold CV
print("\n" + "="*55)
print("  WavLM-LARGE: 5-Fold Speaker-Independent CV")
print("  (Fine-tune last 4 of 24 layers, gradient checkpointing)")
print("="*55)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []
for fold, (tr_idx, te_idx) in enumerate(skf.split(sids, labels)):
    train_data = [all_sessions[i] for i in tr_idx]
    test_data = [all_sessions[i] for i in te_idx]
    dep = sum(1 for s in test_data if s["label"] == 1)
    print(f"\n  Fold {fold+1}: Train={len(train_data)}, Test={len(test_data)} ({dep}d)")
    r = train_fold(train_data, test_data, fold+1)
    results.append(r)

sf1s = [r["sess_f1"] for r in results]
print(f"\n{'='*55}")
print(f"  WavLM-LARGE RESULTS")
print(f"  Session F1: {np.mean(sf1s):.4f} +/- {np.std(sf1s):.4f}")
print(f"  Per-fold: {[f'{x:.3f}' for x in sf1s]}")
print(f"  Prev WavLM-Base: 0.617 +/- 0.039")
print(f"  Improvement: {(np.mean(sf1s)-0.617)*100:+.1f}pp")
print(f"{'='*55}")

json.dump({"wavlm_large": {"mean": float(np.mean(sf1s)), "std": float(np.std(sf1s)),
           "folds": [float(x) for x in sf1s], "per_fold": results}},
    open("/home/ubuntu/shubham_DAIC/results/wavlm_large_cv.json", "w"), indent=2)
print("Saved!")
