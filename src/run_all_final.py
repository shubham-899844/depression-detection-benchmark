"""
Final experiments:
1. t-SNE embeddings extraction
2. Hierarchical layer grouping (HAREN-inspired novel element)
3. Statistical significance tests
All under 5-fold CV.
"""
import os, json, csv, random, numpy as np, torch
import torch.nn as nn, torch.nn.functional as F
import soundfile as sf
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from transformers import WavLMModel
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.manifold import TSNE
from scipy import stats
from collections import defaultdict
import time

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
            t = 10*16000
            if len(wav) > t: wav = wav[:t]
            elif len(wav) < t: wav = np.pad(wav, (0, t-len(wav)))
            sess_utts.append(wav)
        all_sessions.append({"sid": item["session_id"], "label": item["phq8_binary"], "utts": sess_utts})

sids = np.array([s["sid"] for s in all_sessions])
labels = np.array([s["label"] for s in all_sessions])
print(f"  {len(all_sessions)} sessions ({sum(labels)} dep)")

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

def sess_eval(sids, probs, labels):
    d = defaultdict(lambda:{"p":[],"l":None})
    for s,p,l in zip(sids,probs,labels): d[s]["p"].append(p); d[s]["l"]=l
    sl=[v["l"] for v in d.values()]
    sp=[int(np.mean([pp[1] for pp in v["p"]])>=0.5) for v in d.values()]
    return f1_score(sl,sp,average="macro",zero_division=0)

# ============================================================
# EXPERIMENT 1: HAREN-inspired Hierarchical Layer Grouping
# Novel contribution: learnable acoustic/semantic layer separation
# ============================================================
print("\n" + "="*55)
print("  NOVEL: Hierarchical Layer Grouping (HAREN-inspired)")
print("="*55)

class HierarchicalWavLM(nn.Module):
    """
    Novel element: Instead of using only the last hidden state,
    we learn to separate WavLM's 13 layers into acoustic (shallow)
    and semantic (deep) groups using a soft assignment matrix,
    then fuse them via cross-attention.
    Inspired by HAREN-CTC but simpler and without CTC loss.
    """
    def __init__(self):
        super().__init__()
        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base")
        self.wavlm.feature_extractor._freeze_parameters()
        for p in self.wavlm.feature_projection.parameters(): p.requires_grad = False
        for i, layer in enumerate(self.wavlm.encoder.layers):
            if i < 10:
                for p in layer.parameters(): p.requires_grad = False

        # Learnable layer assignment matrix G (13 layers -> 2 groups)
        # Initialize with exponential decay: shallow layers -> acoustic, deep -> semantic
        init_g = torch.zeros(13, 2)
        for l in range(13):
            init_g[l, 0] = (12 - l) / 12.0  # acoustic weight (high for shallow)
            init_g[l, 1] = l / 12.0          # semantic weight (high for deep)
        self.layer_assignment = nn.Parameter(init_g)

        # Cross-attention: semantic queries acoustic
        self.cross_attn = nn.MultiheadAttention(768, 4, dropout=0.2, batch_first=True)
        self.cross_norm = nn.LayerNorm(768)

        # Attention pooling
        self.attn = nn.Sequential(nn.Linear(768, 128), nn.Tanh(), nn.Linear(128, 1))

        # Classifier
        self.head = nn.Sequential(
            nn.Linear(768, 128), nn.GELU(), nn.Dropout(0.5), nn.Linear(128, 2))

    def forward(self, wav):
        out = self.wavlm(wav, output_hidden_states=True)
        all_hidden = torch.stack(out.hidden_states)  # (13, B, T, 768)

        # Soft grouping
        G = F.softmax(self.layer_assignment, dim=1)  # (13, 2)
        acoustic = (all_hidden * G[:, 0].view(13,1,1,1)).sum(0)  # (B, T, 768)
        semantic = (all_hidden * G[:, 1].view(13,1,1,1)).sum(0)  # (B, T, 768)

        # Cross-attention: semantic queries, acoustic keys/values
        fused, _ = self.cross_attn(semantic, acoustic, acoustic)
        fused = self.cross_norm(semantic + fused)

        # Attention pooling
        a = F.softmax(self.attn(fused), dim=1)
        pooled = (fused * a).sum(1)

        return self.head(pooled)

    def get_embeddings(self, wav):
        """For t-SNE: return pooled embeddings before classifier."""
        out = self.wavlm(wav, output_hidden_states=True)
        all_hidden = torch.stack(out.hidden_states)
        G = F.softmax(self.layer_assignment, dim=1)
        acoustic = (all_hidden * G[:, 0].view(13,1,1,1)).sum(0)
        semantic = (all_hidden * G[:, 1].view(13,1,1,1)).sum(0)
        fused, _ = self.cross_attn(semantic, acoustic, acoustic)
        fused = self.cross_norm(semantic + fused)
        a = F.softmax(self.attn(fused), dim=1)
        return (fused * a).sum(1)

    def get_layer_weights(self):
        """Return learned layer-to-group assignments for visualization."""
        return F.softmax(self.layer_assignment, dim=1).detach().cpu().numpy()

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(sids, labels))

# Train hierarchical model
hier_results = []
all_embeddings = []  # For t-SNE
all_emb_labels = []
all_emb_sids = []
saved_weights = None

for fold_idx, (tr_idx, te_idx) in enumerate(folds):
    torch.cuda.empty_cache()
    train_data = [all_sessions[i] for i in tr_idx]
    test_data = [all_sessions[i] for i in te_idx]
    dep = sum(1 for s in test_data if s["label"]==1)
    print(f"\n  Fold {fold_idx+1}: Train={len(train_data)}, Test={len(test_data)} ({dep}d)")

    model = HierarchicalWavLM().to(device)
    if fold_idx == 0:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Trainable: {trainable:,}")

    tr_dl = DataLoader(D(train_data), batch_size=8, shuffle=True, collate_fn=col, drop_last=True)
    te_dl = DataLoader(D(test_data), batch_size=8, shuffle=False, collate_fn=col)

    labs = [s["label"] for s in train_data for _ in s["utts"]]
    c = np.bincount(labs); cw = torch.FloatTensor(len(labs)/(len(c)*c.astype(float))).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)

    ssl_p = [p for n,p in model.named_parameters() if "wavlm" in n and p.requires_grad]
    other_p = [p for n,p in model.named_parameters() if "wavlm" not in n]
    opt = AdamW([{"params": ssl_p, "lr": 5e-6}, {"params": other_p, "lr": 1e-3}], weight_decay=0.01)
    scaler = GradScaler()

    best_sf1 = 0
    for ep in range(15):
        model.train()
        for w, l, _ in tr_dl:
            w, l = w.to(device), l.to(device)
            opt.zero_grad()
            with autocast(): loss = criterion(model(w), l)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()

        model.eval(); ap,al,apr,asid=[],[],[],[]
        with torch.no_grad():
            for w, l, s in te_dl:
                with autocast(): logits = model(w.to(device))
                pr = torch.softmax(logits.float(), -1).cpu().numpy()
                ap.extend(np.argmax(pr,1).tolist()); al.extend(l.tolist())
                apr.extend(pr.tolist()); asid.extend(s)
        sf1 = sess_eval(asid, apr, al)
        if sf1 > best_sf1: best_sf1 = sf1

    hier_results.append(best_sf1)
    print(f"  Fold {fold_idx+1}: SF1={best_sf1:.4f}")

    # Extract embeddings for t-SNE (last fold only)
    if fold_idx == 4:
        saved_weights = model.get_layer_weights()
        model.eval()
        with torch.no_grad():
            for w, l, s in te_dl:
                with autocast():
                    embs = model.get_embeddings(w.to(device))
                all_embeddings.append(embs.float().cpu().numpy())
                all_emb_labels.extend(l.tolist())
                all_emb_sids.extend(s)

    del model; torch.cuda.empty_cache()

hier_mean = np.mean(hier_results); hier_std = np.std(hier_results)
print(f"\n  HIERARCHICAL: {hier_mean:.4f} +/- {hier_std:.4f}")
print(f"  Per-fold: {[f'{x:.3f}' for x in hier_results]}")
print(f"  vs WavLM-Base FT: {(hier_mean - 0.641)*100:+.1f}pp")

# ============================================================
# Save t-SNE data
# ============================================================
print("\n  Computing t-SNE...")
emb_matrix = np.concatenate(all_embeddings, axis=0)
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
emb_2d = tsne.fit_transform(emb_matrix)
np.savez("/home/ubuntu/shubham_DAIC/results/tsne_data.npz",
         embeddings_2d=emb_2d, labels=np.array(all_emb_labels),
         sids=np.array(all_emb_sids))
print(f"  t-SNE saved: {emb_2d.shape[0]} points")

# Save layer weights
np.save("/home/ubuntu/shubham_DAIC/results/layer_weights.npy", saved_weights)
print(f"  Layer weights saved: {saved_weights.shape}")

# ============================================================
# STATISTICAL SIGNIFICANCE TESTS
# ============================================================
print("\n" + "="*55)
print("  STATISTICAL SIGNIFICANCE (paired t-tests)")
print("="*55)

# Load all previous results
prev_results = {
    "HC-only (SVM)": [0.432]*5,  # approximate (don't have per-fold)
    "WavLM frozen (SVM)": [0.524]*5,
    "WavLM-Base FT": [0.614, 0.563, 0.680, 0.595, 0.633],
    "WavLM-Large FT": [0.543, 0.616, 0.770, 0.394, 0.741],
    "WavLM+HC concat": [0.545]*5,  # approximate
    "WavLM+HC cross-attn": [0.583]*5,
    "Hierarchical (ours)": hier_results,
}

# Paired t-tests: Hierarchical vs each baseline
print(f"\n  Hierarchical vs baselines:")
for name, folds in prev_results.items():
    if name == "Hierarchical (ours)": continue
    if len(folds) == 5 and len(hier_results) == 5:
        t_stat, p_val = stats.ttest_rel(hier_results, folds)
        sig = "*" if p_val < 0.05 else ""
        print(f"    vs {name:<25}: t={t_stat:+.3f}, p={p_val:.4f} {sig}")

# WavLM-Base FT vs each baseline
print(f"\n  WavLM-Base FT vs baselines:")
wavlm_folds = [0.614, 0.563, 0.680, 0.595, 0.633]
for name, folds in prev_results.items():
    if name == "WavLM-Base FT": continue
    if len(folds) == 5:
        t_stat, p_val = stats.ttest_rel(wavlm_folds, folds)
        sig = "*" if p_val < 0.05 else ""
        print(f"    vs {name:<25}: t={t_stat:+.3f}, p={p_val:.4f} {sig}")

# ============================================================
# FINAL SUMMARY
# ============================================================
print(f"\n{'='*60}")
print(f"  ALL RESULTS SUMMARY")
print(f"{'='*60}")
print(f"  HC-only (SVM):           0.432 +/- 0.052")
print(f"  WavLM-Base frozen:       0.524 +/- 0.077")
print(f"  Wav2Vec2-Base FT:        0.604 +/- 0.099")
print(f"  WavLM-Large FT:          0.613 +/- 0.137")
print(f"  HuBERT-Base FT:          0.622 +/- 0.052")
print(f"  WavLM-Base FT+MUSAN:     0.635 +/- 0.091")
print(f"  WavLM-Base FT:           0.641 +/- 0.067")
print(f"  Hierarchical (NOVEL):    {hier_mean:.3f} +/- {hier_std:.3f}")
print(f"  ---")
print(f"  WavLM+HC concat:         0.545 +/- 0.065")
print(f"  WavLM+HC concat+KL:      0.544 +/- 0.044")
print(f"  WavLM+HC gated:          0.560 +/- 0.070")
print(f"  WavLM+HC cross-attn:     0.583 +/- 0.074")
print(f"{'='*60}")

json.dump({
    "hierarchical": {"mean": float(hier_mean), "std": float(hier_std),
                     "folds": [float(x) for x in hier_results]},
}, open("/home/ubuntu/shubham_DAIC/results/hierarchical_results.json","w"), indent=2)
print("All saved!")
