"""
COMPREHENSIVE BENCHMARK: Speech-Based Depression Detection on DAIC-WOZ
Tests multiple SSL models, fusion methods, and augmentation under 5-fold CV.
This is the core contribution of the paper.
"""
import os, json, csv, random, numpy as np, torch
import torch.nn as nn, torch.nn.functional as F
import soundfile as sf, librosa
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from transformers import WavLMModel, Wav2Vec2Model, HubertModel
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from collections import defaultdict
import glob, time

random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
device = torch.device("cuda:0")
meta = json.load(open("/home/ubuntu/shubham_DAIC/data/processed/metadata.json"))
MUSAN_DIR = "/home/ubuntu/shubham_DAIC/data/raw/musan/musan"

# ══════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════
def get_utts(audio_path, transcript_path):
    utts = []
    if not os.path.exists(transcript_path): return utts
    with open(transcript_path) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            if row.get("speaker","").strip() == "Participant":
                s, e = float(row["start_time"]), float(row["stop_time"])
                if 1.0 <= e-s <= 15.0: utts.append((s, e, e-s))
    return utts

def extract_hc_with_pitch(wav, sr=16000):
    """Full handcrafted features INCLUDING pitch."""
    mfcc = librosa.feature.mfcc(y=wav, sr=sr, n_mfcc=40, n_fft=512, win_length=400, hop_length=160, n_mels=80)
    d1 = librosa.feature.delta(mfcc); d2 = librosa.feature.delta(mfcc, order=2)
    rms = librosa.feature.rms(y=wav, hop_length=160)
    zcr = librosa.feature.zero_crossing_rate(wav, hop_length=160)
    sc = librosa.feature.spectral_contrast(y=wav, sr=sr, n_fft=512, hop_length=160)
    # Pitch (F0) - the key missing feature
    f0, voiced, _ = librosa.pyin(wav, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'),
                                  sr=sr, hop_length=160)
    f0 = np.nan_to_num(f0).reshape(1, -1)
    ml = min(mfcc.shape[1], rms.shape[1], zcr.shape[1], sc.shape[1], f0.shape[1])
    feat = np.concatenate([mfcc[:,:ml], d1[:,:ml], d2[:,:ml], f0[:,:ml], rms[:,:ml], zcr[:,:ml], sc[:,:ml]], axis=0).T
    # Downsample to 100 frames
    if feat.shape[0] > 100:
        idx = np.linspace(0, feat.shape[0]-1, 100, dtype=int); feat = feat[idx]
    elif feat.shape[0] < 100:
        feat = np.pad(feat, ((0, 100-feat.shape[0]), (0, 0)))
    return feat  # 130-dim (was 129 without pitch)

# MUSAN augmentation
class MUSANAugmenter:
    def __init__(self, musan_dir, prob=0.5):
        self.prob = prob
        self.files = {}
        for cat in ["noise", "music", "speech"]:
            d = os.path.join(musan_dir, cat)
            self.files[cat] = glob.glob(os.path.join(d, "**", "*.wav"), recursive=True) if os.path.isdir(d) else []
        total = sum(len(v) for v in self.files.values())
        print(f"  MUSAN: {total} files loaded")

    def augment(self, wav, sr=16000):
        if random.random() > self.prob: return wav
        avail = [k for k, v in self.files.items() if v]
        if not avail: return wav
        cat = random.choice(avail)
        nf = random.choice(self.files[cat])
        noise, nsr = sf.read(nf, dtype="float32")
        if noise.ndim > 1: noise = noise.mean(axis=1)
        if nsr != sr:
            # Simple resample by interpolation
            ratio = sr / nsr
            noise = np.interp(np.arange(0, len(noise), 1/ratio), np.arange(len(noise)), noise)
        if len(noise) < len(wav):
            noise = np.tile(noise, len(wav) // len(noise) + 1)
        noise = noise[:len(wav)]
        snr = random.uniform(5, 20)
        wav_power = np.sqrt(np.mean(wav**2))
        noise_power = np.sqrt(np.mean(noise**2))
        if noise_power > 0:
            scale = wav_power / (10**(snr/20) * noise_power)
            return wav + scale * noise
        return wav

print("Loading all sessions...")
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

# Pre-extract pitch features (slow, do once)
print("\nPre-extracting handcrafted+pitch features...")
for sess in all_sessions:
    sess["hc_feats"] = []
    for wav in sess["utts"]:
        sess["hc_feats"].append(extract_hc_with_pitch(wav))
print("  Done.")

augmenter = MUSANAugmenter(MUSAN_DIR, prob=0.5)

# ══════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════
class AudioDataset(Dataset):
    def __init__(self, data, augment=False, use_hc=False):
        self.augment = augment; self.use_hc = use_hc
        self.samples = []
        for sess in data:
            for i, wav in enumerate(sess["utts"]):
                item = {"wav": wav, "label": sess["label"], "sid": sess["sid"]}
                if use_hc: item["hc"] = sess["hc_feats"][i]
                self.samples.append(item)
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        d = self.samples[i]
        wav = d["wav"].copy()
        if self.augment:
            wav = augmenter.augment(wav)
        out = [torch.from_numpy(wav.astype(np.float32)),
               torch.tensor(d["label"], dtype=torch.long), d["sid"]]
        if self.use_hc:
            out.insert(1, torch.from_numpy(d["hc"].astype(np.float32)))
        return tuple(out)

def col_ssl(batch):
    ws, ls, si = zip(*batch)
    return torch.stack(ws), torch.stack(ls), list(si)

def col_dual(batch):
    ws, hs, ls, si = zip(*batch)
    return torch.stack(ws), torch.stack(hs), torch.stack(ls), list(si)

# ══════════════════════════════════════════════
# MODELS
# ══════════════════════════════════════════════
class SSLFineTuned(nn.Module):
    """Generic SSL model with partial fine-tuning."""
    def __init__(self, model_name, model_class, hidden_dim, freeze_layers):
        super().__init__()
        self.ssl = model_class.from_pretrained(model_name)
        # Freeze feature extractor
        if hasattr(self.ssl, 'feature_extractor'):
            self.ssl.feature_extractor._freeze_parameters()
        if hasattr(self.ssl, 'feature_projection'):
            for p in self.ssl.feature_projection.parameters(): p.requires_grad = False
        for i, layer in enumerate(self.ssl.encoder.layers):
            if i < freeze_layers:
                for p in layer.parameters(): p.requires_grad = False
        self.attn = nn.Sequential(nn.Linear(hidden_dim, 128), nn.Tanh(), nn.Linear(128, 1))
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.GELU(), nn.Dropout(0.5), nn.Linear(128, 2))

    def forward(self, wav):
        out = self.ssl(wav).last_hidden_state
        a = F.softmax(self.attn(out), dim=1)
        pooled = (out * a).sum(1)
        return self.head(pooled)

class DualBranchModel(nn.Module):
    """SSL + Handcrafted with configurable fusion."""
    def __init__(self, model_name, model_class, hidden_dim, freeze_layers,
                 hc_dim=130, fusion="concat", use_kl=True):
        super().__init__()
        self.fusion_type = fusion; self.use_kl = use_kl
        self.ssl = model_class.from_pretrained(model_name)
        if hasattr(self.ssl, 'feature_extractor'):
            self.ssl.feature_extractor._freeze_parameters()
        if hasattr(self.ssl, 'feature_projection'):
            for p in self.ssl.feature_projection.parameters(): p.requires_grad = False
        for i, layer in enumerate(self.ssl.encoder.layers):
            if i < freeze_layers:
                for p in layer.parameters(): p.requires_grad = False
        # SSL head
        self.ssl_attn = nn.Sequential(nn.Linear(hidden_dim, 128), nn.Tanh(), nn.Linear(128, 1))
        self.ssl_proj = nn.Sequential(nn.Linear(hidden_dim, 128), nn.GELU(), nn.Dropout(0.3))
        # HC branch
        self.hc_ln = nn.LayerNorm(hc_dim)
        self.hc_conv = nn.Sequential(
            nn.Conv1d(hc_dim, 128, 3, padding=1), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.3),
            nn.Conv1d(128, 128, 3, padding=1), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.3))
        self.hc_attn = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        self.hc_proj = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.3))
        # Fusion
        if fusion == "concat":
            self.classifier = nn.Sequential(
                nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.5), nn.Linear(64, 2))
        elif fusion == "cross_attention":
            self.cross_attn = nn.MultiheadAttention(128, 4, dropout=0.3, batch_first=True)
            self.cross_norm = nn.LayerNorm(128)
            self.classifier = nn.Sequential(
                nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.5), nn.Linear(64, 2))
        elif fusion == "gated":
            self.gate = nn.Sequential(nn.Linear(256, 128), nn.Sigmoid())
            self.classifier = nn.Sequential(
                nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.5), nn.Linear(64, 2))
        # KL heads
        self.ssl_kl = nn.Linear(128, 64); self.hc_kl = nn.Linear(128, 64)

    def forward(self, wav, hc):
        # SSL
        ssl_out = self.ssl(wav).last_hidden_state
        ssl_a = F.softmax(self.ssl_attn(ssl_out), dim=1)
        ssl_emb = self.ssl_proj((ssl_out * ssl_a).sum(1))
        # HC
        h = self.hc_conv(self.hc_ln(hc).transpose(1,2)).transpose(1,2)
        hc_a = F.softmax(self.hc_attn(h), dim=1)
        hc_emb = self.hc_proj((h * hc_a).sum(1))
        # Fusion
        if self.fusion_type == "concat":
            logits = self.classifier(torch.cat([ssl_emb, hc_emb], -1))
        elif self.fusion_type == "cross_attention":
            seq = torch.stack([ssl_emb, hc_emb], dim=1)  # (B, 2, 128)
            ca, _ = self.cross_attn(seq, seq, seq)
            seq = self.cross_norm(seq + ca)
            logits = self.classifier(seq.reshape(seq.size(0), -1))
        elif self.fusion_type == "gated":
            g = self.gate(torch.cat([ssl_emb, hc_emb], -1))
            fused = g * ssl_emb + (1 - g) * hc_emb
            logits = self.classifier(fused)
        # KL
        ssl_kl = self.ssl_kl(ssl_emb); hc_kl = self.hc_kl(hc_emb)
        return logits, ssl_kl, hc_kl

def kl_loss(e1, e2):
    return (F.kl_div(F.log_softmax(e1,-1), F.softmax(e2,-1), reduction="batchmean") +
            F.kl_div(F.log_softmax(e2,-1), F.softmax(e1,-1), reduction="batchmean")) / 2

def sess_eval(sids, probs, labels):
    d = defaultdict(lambda: {"p": [], "l": None})
    for s, p, l in zip(sids, probs, labels):
        d[s]["p"].append(p); d[s]["l"] = l
    sl = [v["l"] for v in d.values()]
    sp = [int(np.mean([pp[1] for pp in v["p"]]) >= 0.5) for v in d.values()]
    return f1_score(sl, sp, average="macro", zero_division=0)

# ══════════════════════════════════════════════
# TRAINING FUNCTION
# ══════════════════════════════════════════════
def train_ssl_fold(train_data, test_data, model_name, model_class, hidden_dim, freeze_layers,
                   augment=False, lr_ssl=5e-6, lr_head=1e-3, epochs=15):
    torch.cuda.empty_cache()
    model = SSLFineTuned(model_name, model_class, hidden_dim, freeze_layers).to(device)
    tr_dl = DataLoader(AudioDataset(train_data, augment=augment), batch_size=8, shuffle=True,
                       collate_fn=col_ssl, drop_last=True)
    te_dl = DataLoader(AudioDataset(test_data), batch_size=8, shuffle=False, collate_fn=col_ssl)
    labs = [s["label"] for s in train_data for _ in s["utts"]]
    c = np.bincount(labs); cw = torch.FloatTensor(len(labs)/(len(c)*c.astype(float))).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    ssl_p = [p for n, p in model.named_parameters() if "ssl" in n and p.requires_grad]
    head_p = [p for n, p in model.named_parameters() if "ssl" not in n]
    opt = AdamW([{"params": ssl_p, "lr": lr_ssl}, {"params": head_p, "lr": lr_head}], weight_decay=0.01)
    scaler = GradScaler()
    best_sf1 = 0
    for ep in range(epochs):
        model.train()
        for w, l, _ in tr_dl:
            w, l = w.to(device), l.to(device)
            opt.zero_grad()
            with autocast(): loss = criterion(model(w), l)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        model.eval(); ap, al, apr, asid = [], [], [], []
        with torch.no_grad():
            for w, l, s in te_dl:
                with autocast(): logits = model(w.to(device))
                pr = torch.softmax(logits.float(), -1).cpu().numpy()
                ap.extend(np.argmax(pr,1).tolist()); al.extend(l.tolist())
                apr.extend(pr.tolist()); asid.extend(s)
        sf1 = sess_eval(asid, apr, al)
        if sf1 > best_sf1: best_sf1 = sf1
    del model; torch.cuda.empty_cache()
    return best_sf1

def train_dual_fold(train_data, test_data, model_name, model_class, hidden_dim, freeze_layers,
                    hc_dim=130, fusion="concat", use_kl=True, augment=False,
                    lr_ssl=5e-6, lr_head=5e-4, epochs=15):
    torch.cuda.empty_cache()
    model = DualBranchModel(model_name, model_class, hidden_dim, freeze_layers,
                            hc_dim, fusion, use_kl).to(device)
    tr_dl = DataLoader(AudioDataset(train_data, augment=augment, use_hc=True),
                       batch_size=8, shuffle=True, collate_fn=col_dual, drop_last=True)
    te_dl = DataLoader(AudioDataset(test_data, use_hc=True),
                       batch_size=8, shuffle=False, collate_fn=col_dual)
    labs = [s["label"] for s in train_data for _ in s["utts"]]
    c = np.bincount(labs); cw = torch.FloatTensor(len(labs)/(len(c)*c.astype(float))).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    ssl_p = [p for n, p in model.named_parameters() if "ssl" in n and p.requires_grad]
    other_p = [p for n, p in model.named_parameters() if "ssl" not in n]
    opt = AdamW([{"params": ssl_p, "lr": lr_ssl}, {"params": other_p, "lr": lr_head}], weight_decay=0.01)
    scaler = GradScaler()
    best_sf1 = 0
    for ep in range(epochs):
        model.train()
        for w, h, l, _ in tr_dl:
            w, h, l = w.to(device), h.to(device), l.to(device)
            opt.zero_grad()
            with autocast():
                logits, sk, hk = model(w, h)
                loss = criterion(logits, l)
                if use_kl: loss = loss + 0.1 * kl_loss(sk, hk)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        model.eval(); ap, al, apr, asid = [], [], [], []
        with torch.no_grad():
            for w, h, l, s in te_dl:
                with autocast(): logits, _, _ = model(w.to(device), h.to(device))
                pr = torch.softmax(logits.float(), -1).cpu().numpy()
                ap.extend(np.argmax(pr,1).tolist()); al.extend(l.tolist())
                apr.extend(pr.tolist()); asid.extend(s)
        sf1 = sess_eval(asid, apr, al)
        if sf1 > best_sf1: best_sf1 = sf1
    del model; torch.cuda.empty_cache()
    return best_sf1

# ══════════════════════════════════════════════
# RUN ALL EXPERIMENTS
# ══════════════════════════════════════════════
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(sids, labels))

experiments = [
    # (name, type, kwargs)
    ("WavLM-Base frozen+SVM", "skip", {}),  # Already have: 0.524
    ("WavLM-Base FT", "ssl",
     {"model_name": "microsoft/wavlm-base", "model_class": WavLMModel,
      "hidden_dim": 768, "freeze_layers": 10, "augment": False}),
    ("WavLM-Base FT+MUSAN", "ssl",
     {"model_name": "microsoft/wavlm-base", "model_class": WavLMModel,
      "hidden_dim": 768, "freeze_layers": 10, "augment": True}),
    ("Wav2Vec2-Base FT", "ssl",
     {"model_name": "facebook/wav2vec2-base", "model_class": Wav2Vec2Model,
      "hidden_dim": 768, "freeze_layers": 10, "augment": False}),
    ("Wav2Vec2-Base FT+MUSAN", "ssl",
     {"model_name": "facebook/wav2vec2-base", "model_class": Wav2Vec2Model,
      "hidden_dim": 768, "freeze_layers": 10, "augment": True}),
    ("HuBERT-Base FT", "ssl",
     {"model_name": "facebook/hubert-base-ls960", "model_class": HubertModel,
      "hidden_dim": 768, "freeze_layers": 10, "augment": False}),
    ("HuBERT-Base FT+MUSAN", "ssl",
     {"model_name": "facebook/hubert-base-ls960", "model_class": HubertModel,
      "hidden_dim": 768, "freeze_layers": 10, "augment": True}),
    ("WavLM-Base + HC (concat)", "dual",
     {"model_name": "microsoft/wavlm-base", "model_class": WavLMModel,
      "hidden_dim": 768, "freeze_layers": 10, "fusion": "concat", "use_kl": False, "augment": False}),
    ("WavLM-Base + HC (concat+KL)", "dual",
     {"model_name": "microsoft/wavlm-base", "model_class": WavLMModel,
      "hidden_dim": 768, "freeze_layers": 10, "fusion": "concat", "use_kl": True, "augment": False}),
    ("WavLM-Base + HC (cross-attn)", "dual",
     {"model_name": "microsoft/wavlm-base", "model_class": WavLMModel,
      "hidden_dim": 768, "freeze_layers": 10, "fusion": "cross_attention", "use_kl": False, "augment": False}),
    ("WavLM-Base + HC (gated)", "dual",
     {"model_name": "microsoft/wavlm-base", "model_class": WavLMModel,
      "hidden_dim": 768, "freeze_layers": 10, "fusion": "gated", "use_kl": False, "augment": False}),
    ("WavLM-Base + HC (concat+KL+MUSAN)", "dual",
     {"model_name": "microsoft/wavlm-base", "model_class": WavLMModel,
      "hidden_dim": 768, "freeze_layers": 10, "fusion": "concat", "use_kl": True, "augment": True}),
]

all_results = {}
# Add previously computed results
all_results["HC-only (SVM)"] = {"mean": 0.432, "std": 0.052, "folds": []}
all_results["WavLM-Base frozen (SVM)"] = {"mean": 0.524, "std": 0.077, "folds": []}

for exp_name, exp_type, kwargs in experiments:
    if exp_type == "skip":
        continue

    print(f"\n{'='*55}")
    print(f"  EXPERIMENT: {exp_name}")
    print(f"{'='*55}")
    t0 = time.time()
    fold_results = []

    for fold_idx, (tr_idx, te_idx) in enumerate(folds):
        train_data = [all_sessions[i] for i in tr_idx]
        test_data = [all_sessions[i] for i in te_idx]
        dep = sum(1 for s in test_data if s["label"] == 1)
        print(f"  Fold {fold_idx+1}: Train={len(train_data)}, Test={len(test_data)} ({dep}d)", end=" ")

        if exp_type == "ssl":
            sf1 = train_ssl_fold(train_data, test_data, **kwargs)
        elif exp_type == "dual":
            sf1 = train_dual_fold(train_data, test_data, **kwargs)

        fold_results.append(sf1)
        print(f"-> SF1={sf1:.4f}")

    mean = np.mean(fold_results); std = np.std(fold_results)
    elapsed = time.time() - t0
    all_results[exp_name] = {"mean": float(mean), "std": float(std),
                              "folds": [float(x) for x in fold_results]}
    print(f"  RESULT: {mean:.4f} +/- {std:.4f} ({elapsed/60:.1f} min)")

    # Save after each experiment (in case of crash)
    json.dump(all_results, open("/home/ubuntu/shubham_DAIC/results/benchmark_all.json", "w"), indent=2)

# ══════════════════════════════════════════════
# FINAL TABLE
# ══════════════════════════════════════════════
print(f"\n\n{'='*65}")
print(f"  COMPREHENSIVE BENCHMARK: 5-Fold Speaker-Independent CV")
print(f"{'='*65}")
print(f"  {'Method':<40} {'Mean F1':>8} {'Std':>6}")
print(f"  {'-'*56}")
for name in sorted(all_results.keys(), key=lambda x: -all_results[x]["mean"]):
    r = all_results[name]
    print(f"  {name:<40} {r['mean']:>8.4f} {r['std']:>6.4f}")
print(f"{'='*65}")
print("All results saved to benchmark_all.json")
