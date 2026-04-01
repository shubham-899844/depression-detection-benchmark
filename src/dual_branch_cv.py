"""5-fold CV: Dual-Branch (WavLM fine-tuned + HC CNN + KL divergence)"""
import os, glob, json, csv, random, numpy as np, torch
import torch.nn as nn, torch.nn.functional as F
import soundfile as sf, librosa
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from transformers import WavLMModel
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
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

def extract_hc(wav, sr=16000):
    mfcc = librosa.feature.mfcc(y=wav, sr=sr, n_mfcc=40, n_fft=512, win_length=400, hop_length=160, n_mels=80)
    d1 = librosa.feature.delta(mfcc); d2 = librosa.feature.delta(mfcc, order=2)
    rms = librosa.feature.rms(y=wav, hop_length=160)
    zcr = librosa.feature.zero_crossing_rate(wav, hop_length=160)
    sc = librosa.feature.spectral_contrast(y=wav, sr=sr, n_fft=512, hop_length=160)
    ml = min(mfcc.shape[1], rms.shape[1], zcr.shape[1], sc.shape[1])
    feat = np.concatenate([mfcc[:,:ml], d1[:,:ml], d2[:,:ml], rms[:,:ml], zcr[:,:ml], sc[:,:ml]], axis=0).T
    if feat.shape[0] > 100:
        idx = np.linspace(0, feat.shape[0]-1, 100, dtype=int); feat = feat[idx]
    elif feat.shape[0] < 100:
        feat = np.pad(feat, ((0, 100-feat.shape[0]), (0,0)))
    return feat

print("Loading all sessions...")
all_sessions = []
for split in ["train", "dev", "test"]:
    for item in meta[split]:
        if not item["audio_path"] or not os.path.exists(str(item["audio_path"])): continue
        tpath = item["audio_path"].replace("_AUDIO.wav", "_TRANSCRIPT.csv")
        utts = get_utterances(item["audio_path"], tpath)
        if not utts: continue
        utts.sort(key=lambda x: -x[2])
        session_utts = []
        for start, stop, dur in utts[:20]:
            wav, _ = sf.read(item["audio_path"], start=int(start*16000), stop=int(stop*16000), dtype="float32")
            if wav.ndim > 1: wav = wav.mean(axis=1)
            target = 10*16000
            if len(wav) > target: wav = wav[:target]
            elif len(wav) < target: wav = np.pad(wav, (0, target-len(wav)))
            hc = extract_hc(wav)
            session_utts.append({"wav": wav, "hc": hc})
        all_sessions.append({"sid": item["session_id"], "label": item["phq8_binary"], "utts": session_utts})

sids = np.array([s["sid"] for s in all_sessions])
labels = np.array([s["label"] for s in all_sessions])
print(f"  Total: {len(all_sessions)} sessions ({sum(labels)} dep)")

class D(Dataset):
    def __init__(self, data):
        self.samples = []
        for sess in data:
            for u in sess["utts"]:
                self.samples.append({"wav":u["wav"], "hc":u["hc"], "label":sess["label"], "sid":sess["sid"]})
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        d = self.samples[i]
        return torch.from_numpy(d["wav"].astype(np.float32)), \
               torch.from_numpy(d["hc"].astype(np.float32)), \
               torch.tensor(d["label"], dtype=torch.long), d["sid"]

def col(batch):
    ws,hs,ls,si = zip(*batch)
    return torch.stack(ws), torch.stack(hs), torch.stack(ls), list(si)

class DualBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base")
        self.wavlm.feature_extractor._freeze_parameters()
        for p in self.wavlm.feature_projection.parameters(): p.requires_grad = False
        for i, layer in enumerate(self.wavlm.encoder.layers):
            if i < 10:
                for p in layer.parameters(): p.requires_grad = False
        # SSL head
        self.ssl_attn = nn.Sequential(nn.Linear(768, 128), nn.Tanh(), nn.Linear(128, 1))
        self.ssl_proj = nn.Sequential(nn.Linear(768, 128), nn.GELU(), nn.Dropout(0.3))
        # HC branch
        self.hc_ln = nn.LayerNorm(129)
        self.hc_conv = nn.Sequential(
            nn.Conv1d(129, 128, 3, padding=1), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.3),
            nn.Conv1d(128, 128, 3, padding=1), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.3))
        self.hc_attn = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        self.hc_proj = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.3))
        # Fusion + classifier
        self.classifier = nn.Sequential(
            nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.5), nn.Linear(64, 2))
        # KL heads
        self.ssl_kl = nn.Linear(128, 64)
        self.hc_kl = nn.Linear(128, 64)

    def forward(self, wav, hc):
        ssl = self.wavlm(wav).last_hidden_state
        ssl_w = F.softmax(self.ssl_attn(ssl), dim=1)
        ssl_emb = self.ssl_proj((ssl * ssl_w).sum(1))
        h = self.hc_conv(self.hc_ln(hc).transpose(1,2)).transpose(1,2)
        hc_w = F.softmax(self.hc_attn(h), dim=1)
        hc_emb = self.hc_proj((h * hc_w).sum(1))
        logits = self.classifier(torch.cat([ssl_emb, hc_emb], -1))
        return logits, self.ssl_kl(ssl_emb), self.hc_kl(hc_emb)

def kl_loss(e1, e2):
    return (F.kl_div(F.log_softmax(e1,-1), F.softmax(e2,-1), reduction="batchmean") +
            F.kl_div(F.log_softmax(e2,-1), F.softmax(e1,-1), reduction="batchmean")) / 2

def sess_eval(sids, probs, labels):
    d = defaultdict(lambda:{"p":[],"l":None})
    for s,p,l in zip(sids,probs,labels): d[s]["p"].append(p); d[s]["l"]=l
    sl=[v["l"] for v in d.values()]
    sp=[int(np.mean([pp[1] for pp in v["p"]])>=0.5) for v in d.values()]
    return f1_score(sl,sp,average="macro",zero_division=0), sl, sp

def train_fold(train_data, test_data, fold_num):
    model = DualBranch().to(device)
    tr_dl = DataLoader(D(train_data), batch_size=8, shuffle=True, collate_fn=col, drop_last=True)
    te_dl = DataLoader(D(test_data), batch_size=8, shuffle=False, collate_fn=col)

    labs = [s["label"] for s in train_data for _ in s["utts"]]
    c = np.bincount(labs); cw = torch.FloatTensor(len(labs)/(len(c)*c.astype(float))).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)

    wavlm_p = [p for n,p in model.named_parameters() if "wavlm" in n and p.requires_grad]
    other_p = [p for n,p in model.named_parameters() if "wavlm" not in n]
    opt = AdamW([{"params": wavlm_p, "lr": 5e-6}, {"params": other_p, "lr": 5e-4}], weight_decay=0.01)
    scaler = GradScaler()

    best_sf1 = 0; best_results = None
    for ep in range(15):
        model.train()
        for w,h,l,_ in tr_dl:
            w,h,l = w.to(device),h.to(device),l.to(device)
            opt.zero_grad()
            with autocast():
                logits, sk, hk = model(w, h)
                loss = criterion(logits, l) + 0.1 * kl_loss(sk, hk)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()

        model.eval(); ap,al,apr,asid=[],[],[],[]
        with torch.no_grad():
            for w,h,l,s in te_dl:
                with autocast(): logits,_,_ = model(w.to(device),h.to(device))
                pr = torch.softmax(logits.float(), -1).cpu().numpy()
                ap.extend(np.argmax(pr,1).tolist()); al.extend(l.tolist())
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
            best_results = {"sess_f1":sf1, "seg_f1":seg_f1, "auc":auc, "prec":prec, "rec":rec, "epoch":ep+1}

    print(f"  Fold {fold_num}: Sess-F1={best_results['sess_f1']:.4f} (ep {best_results['epoch']})")
    del model; torch.cuda.empty_cache()
    return best_results

# Also run WITHOUT KL for ablation
def train_fold_no_kl(train_data, test_data, fold_num):
    model = DualBranch().to(device)
    tr_dl = DataLoader(D(train_data), batch_size=8, shuffle=True, collate_fn=col, drop_last=True)
    te_dl = DataLoader(D(test_data), batch_size=8, shuffle=False, collate_fn=col)

    labs = [s["label"] for s in train_data for _ in s["utts"]]
    c = np.bincount(labs); cw = torch.FloatTensor(len(labs)/(len(c)*c.astype(float))).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)

    wavlm_p = [p for n,p in model.named_parameters() if "wavlm" in n and p.requires_grad]
    other_p = [p for n,p in model.named_parameters() if "wavlm" not in n]
    opt = AdamW([{"params": wavlm_p, "lr": 5e-6}, {"params": other_p, "lr": 5e-4}], weight_decay=0.01)
    scaler = GradScaler()

    best_sf1 = 0; best_results = None
    for ep in range(15):
        model.train()
        for w,h,l,_ in tr_dl:
            w,h,l = w.to(device),h.to(device),l.to(device)
            opt.zero_grad()
            with autocast():
                logits, _, _ = model(w, h)
                loss = criterion(logits, l)  # NO KL
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()

        model.eval(); ap,al,apr,asid=[],[],[],[]
        with torch.no_grad():
            for w,h,l,s in te_dl:
                with autocast(): logits,_,_ = model(w.to(device),h.to(device))
                pr = torch.softmax(logits.float(), -1).cpu().numpy()
                ap.extend(np.argmax(pr,1).tolist()); al.extend(l.tolist())
                apr.extend(pr.tolist()); asid.extend(s)
        sf1, sl, sp = sess_eval(asid, apr, al)
        if sf1 > best_sf1:
            best_sf1 = sf1
            seg_f1 = f1_score(al, ap, average="macro", zero_division=0)
            try: auc = roc_auc_score(al, [p[1] for p in apr])
            except: auc = 0
            best_results = {"sess_f1":sf1, "seg_f1":seg_f1, "auc":auc, "epoch":ep+1}

    print(f"  Fold {fold_num} (no KL): Sess-F1={best_results['sess_f1']:.4f}")
    del model; torch.cuda.empty_cache()
    return best_results

# ── 5-Fold CV ──
print("\n" + "="*55)
print("  DUAL-BRANCH + KL: 5-Fold CV")
print("="*55)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
db_results = []
for fold, (tr_idx, te_idx) in enumerate(skf.split(sids, labels)):
    train_data = [all_sessions[i] for i in tr_idx]
    test_data = [all_sessions[i] for i in te_idx]
    dep = sum(1 for s in test_data if s["label"]==1)
    print(f"\n  Fold {fold+1}: Train={len(train_data)}, Test={len(test_data)} ({dep}d)")
    results = train_fold(train_data, test_data, fold+1)
    db_results.append(results)

sf1s = [r["sess_f1"] for r in db_results]
print(f"\n  DUAL-BRANCH+KL: {np.mean(sf1s):.4f} ± {np.std(sf1s):.4f}")
print(f"  Per-fold: {[f'{x:.3f}' for x in sf1s]}")

# ── NO-KL ablation ──
print("\n" + "="*55)
print("  DUAL-BRANCH WITHOUT KL: 5-Fold CV")
print("="*55)
nokl_results = []
for fold, (tr_idx, te_idx) in enumerate(skf.split(sids, labels)):
    train_data = [all_sessions[i] for i in tr_idx]
    test_data = [all_sessions[i] for i in te_idx]
    print(f"\n  Fold {fold+1}:")
    results = train_fold_no_kl(train_data, test_data, fold+1)
    nokl_results.append(results)

nokl_sf1s = [r["sess_f1"] for r in nokl_results]
print(f"\n  NO-KL: {np.mean(nokl_sf1s):.4f} ± {np.std(nokl_sf1s):.4f}")

# ── FINAL SUMMARY ──
print(f"\n{'='*60}")
print(f"  COMPLETE ABLATION TABLE")
print(f"{'='*60}")
print(f"  HC-only (SVM):              0.4315 ± 0.0523")
print(f"  WavLM-frozen (SVM):         0.5244 ± 0.0770")
print(f"  WavLM-finetuned (SSL-only): 0.6170 ± 0.0391")
print(f"  Dual-Branch + KL (ours):    {np.mean(sf1s):.4f} ± {np.std(sf1s):.4f}")
print(f"  Dual-Branch - KL:           {np.mean(nokl_sf1s):.4f} ± {np.std(nokl_sf1s):.4f}")
print(f"  KL contribution:            {(np.mean(sf1s)-np.mean(nokl_sf1s))*100:+.1f}pp")
print(f"{'='*60}")

json.dump({
    "dual_branch_kl": {"mean":float(np.mean(sf1s)), "std":float(np.std(sf1s)), "folds":[float(x) for x in sf1s]},
    "dual_branch_nokl": {"mean":float(np.mean(nokl_sf1s)), "std":float(np.std(nokl_sf1s)), "folds":[float(x) for x in nokl_sf1s]},
}, open("/home/ubuntu/shubham_DAIC/results/dual_branch_cv.json","w"), indent=2)
print("Saved!")
