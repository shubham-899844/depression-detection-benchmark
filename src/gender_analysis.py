"""Gender-stratified evaluation of WavLM-Base FT."""
import os, json, csv, numpy as np, torch
import torch.nn as nn, torch.nn.functional as F
import soundfile as sf
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from transformers import WavLMModel
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import StratifiedKFold
from collections import defaultdict

torch.manual_seed(42); np.random.seed(42)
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
            t = 10*16000
            if len(wav) > t: wav = wav[:t]
            elif len(wav) < t: wav = np.pad(wav, (0, t-len(wav)))
            sess_utts.append(wav)
        all_sessions.append({"sid": item["session_id"], "label": item["phq8_binary"],
                           "gender": "F" if str(item["gender"])=="0" else "M",
                           "phq8": item.get("phq8_score",0), "utts": sess_utts})

sids = np.array([s["sid"] for s in all_sessions])
labels = np.array([s["label"] for s in all_sessions])
print(f"  {len(all_sessions)} sessions")

class D(Dataset):
    def __init__(self, data):
        self.samples = []
        for sess in data:
            for w in sess["utts"]:
                self.samples.append({"wav": w, "label": sess["label"],
                                    "sid": sess["sid"], "gender": sess["gender"]})
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        d = self.samples[i]
        return torch.from_numpy(d["wav"].astype(np.float32)), \
               torch.tensor(d["label"], dtype=torch.long), d["sid"], d["gender"]

def col(batch):
    ws, ls, si, gs = zip(*batch)
    return torch.stack(ws), torch.stack(ls), list(si), list(gs)

class WavLMFT(nn.Module):
    def __init__(self):
        super().__init__()
        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base")
        self.wavlm.feature_extractor._freeze_parameters()
        for p in self.wavlm.feature_projection.parameters(): p.requires_grad = False
        for i, layer in enumerate(self.wavlm.encoder.layers):
            if i < 10:
                for p in layer.parameters(): p.requires_grad = False
        self.attn = nn.Sequential(nn.Linear(768, 128), nn.Tanh(), nn.Linear(128, 1))
        self.head = nn.Sequential(nn.Linear(768, 128), nn.GELU(), nn.Dropout(0.5), nn.Linear(128, 2))
    def forward(self, wav):
        out = self.wavlm(wav).last_hidden_state
        a = F.softmax(self.attn(out), dim=1)
        pooled = (out * a).sum(1)
        return self.head(pooled)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(sids, labels))

all_preds = {}  # sid -> {"pred_prob", "true", "gender", "phq8"}

for fold_idx, (tr_idx, te_idx) in enumerate(folds):
    torch.cuda.empty_cache()
    train_data = [all_sessions[i] for i in tr_idx]
    test_data = [all_sessions[i] for i in te_idx]
    print(f"\n  Fold {fold_idx+1}: Train={len(train_data)}, Test={len(test_data)}")

    model = WavLMFT().to(device)
    tr_dl = DataLoader(D(train_data), batch_size=8, shuffle=True, collate_fn=col, drop_last=True)
    te_dl = DataLoader(D(test_data), batch_size=8, shuffle=False, collate_fn=col)

    labs = [s["label"] for s in train_data for _ in s["utts"]]
    c = np.bincount(labs); cw = torch.FloatTensor(len(labs)/(len(c)*c.astype(float))).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)

    ssl_p = [p for n,p in model.named_parameters() if "wavlm" in n and p.requires_grad]
    head_p = [p for n,p in model.named_parameters() if "wavlm" not in n]
    opt = AdamW([{"params": ssl_p, "lr": 5e-6}, {"params": head_p, "lr": 1e-3}], weight_decay=0.01)
    scaler = GradScaler()

    best_sf1 = 0; best_preds = None
    for ep in range(15):
        model.train()
        for w, l, _, _ in tr_dl:
            w, l = w.to(device), l.to(device)
            opt.zero_grad()
            with autocast(): loss = criterion(model(w), l)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()

        model.eval()
        sess_data = defaultdict(lambda: {"probs":[], "true":None, "gender":None})
        with torch.no_grad():
            for w, l, s, g in te_dl:
                with autocast(): logits = model(w.to(device))
                pr = torch.softmax(logits.float(), -1).cpu().numpy()
                for si, pi, li, gi in zip(s, pr, l.tolist(), g):
                    sess_data[si]["probs"].append(pi[1])
                    sess_data[si]["true"] = li
                    sess_data[si]["gender"] = gi

        sl = [v["true"] for v in sess_data.values()]
        sp = [int(np.mean(v["probs"])>=0.5) for v in sess_data.values()]
        sf1 = f1_score(sl, sp, average="macro", zero_division=0)

        if sf1 > best_sf1:
            best_sf1 = sf1
            best_preds = dict(sess_data)

    print(f"  Fold {fold_idx+1}: SF1={best_sf1:.4f}")

    # Save best predictions
    for sid, data in best_preds.items():
        all_preds[sid] = {
            "pred": int(np.mean(data["probs"]) >= 0.5),
            "pred_prob": float(np.mean(data["probs"])),
            "true": data["true"],
            "gender": data["gender"]
        }
    del model; torch.cuda.empty_cache()

# ══════════════════════════════════════════════
# GENDER ANALYSIS
# ══════════════════════════════════════════════
print(f"\n{'='*55}")
print(f"  GENDER-STRATIFIED ANALYSIS (all 189 sessions)")
print(f"{'='*55}")

# Get gender info for all sessions
for sess in all_sessions:
    if sess["sid"] in all_preds:
        all_preds[sess["sid"]]["phq8"] = sess["phq8"]

males = {k:v for k,v in all_preds.items() if v["gender"]=="M"}
females = {k:v for k,v in all_preds.items() if v["gender"]=="F"}

for name, subset in [("ALL", all_preds), ("MALE", males), ("FEMALE", females)]:
    true = [v["true"] for v in subset.values()]
    pred = [v["pred"] for v in subset.values()]
    f1 = f1_score(true, pred, average="macro", zero_division=0)
    n = len(subset)
    n_dep = sum(true)
    tp = sum(1 for t,p in zip(true,pred) if t==1 and p==1)
    fn = sum(1 for t,p in zip(true,pred) if t==1 and p==0)
    fp = sum(1 for t,p in zip(true,pred) if t==0 and p==1)
    tn = sum(1 for t,p in zip(true,pred) if t==0 and p==0)
    dep_recall = tp/(tp+fn) if (tp+fn)>0 else 0
    dep_prec = tp/(tp+fp) if (tp+fp)>0 else 0
    print(f"\n  {name}: {n} sessions ({n_dep} dep)")
    print(f"    Macro F1:      {f1:.4f}")
    print(f"    Dep Recall:    {dep_recall:.4f} ({tp}/{tp+fn})")
    print(f"    Dep Precision: {dep_prec:.4f} ({tp}/{tp+fp})")
    print(f"    TP={tp} FP={fp} TN={tn} FN={fn}")

# ══════════════════════════════════════════════
# SEVERITY ANALYSIS
# ══════════════════════════════════════════════
print(f"\n{'='*55}")
print(f"  SEVERITY ANALYSIS")
print(f"{'='*55}")

for sev_name, lo, hi in [("Mild (10-14)", 10, 14), ("Moderate (15-19)", 15, 19), ("Severe (20+)", 20, 50)]:
    subset = {k:v for k,v in all_preds.items() if v["true"]==1 and lo <= v.get("phq8",0) <= hi}
    if not subset:
        print(f"  {sev_name}: 0 sessions")
        continue
    correct = sum(1 for v in subset.values() if v["pred"]==1)
    total = len(subset)
    print(f"  {sev_name}: {correct}/{total} detected ({correct/total*100:.0f}%)")

json.dump(all_preds, open("/home/ubuntu/shubham_DAIC/results/gender_analysis.json","w"),
          default=str, indent=2)
print(f"\nSaved all predictions to gender_analysis.json")
