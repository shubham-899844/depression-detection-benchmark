import os, csv, glob, random, numpy as np, torch, torch.nn.functional as F
import torchaudio, librosa, soundfile as sf
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional

def parse_daic_woz_metadata(data_dir):
    metadata = {"train": [], "dev": [], "test": []}
    csv_map = {
        "train": ["train_split_Depression_AVEC2017.csv"],
        "dev": ["dev_split_Depression_AVEC2017.csv"],
        "test": ["full_test_split.csv", "test_split_Depression_AVEC2017.csv"],
    }
    for split, candidates in csv_map.items():
        csv_path = next((os.path.join(data_dir, c) for c in candidates if os.path.exists(os.path.join(data_dir, c))), None)
        if csv_path is None:
            print(f"  [WARN] No CSV for {split}"); continue
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                sid = int(row.get("Participant_ID", row.get("participant_id", 0)))
                phq = int(row.get("PHQ8_Score", row.get("PHQ_Score", -1)))
                pbin = int(row.get("PHQ8_Binary", row.get("PHQ_Binary", -1)))
                if pbin == -1 and phq >= 0: pbin = 1 if phq >= 10 else 0
                gender = row.get("Gender", row.get("gender", "unknown"))
                audio = None
                for pat in [f"{sid}_AUDIO.wav", f"{sid}_P/{sid}_AUDIO.wav", f"{sid}_P/{sid}_P_AUDIO.wav", f"{sid}/{sid}_AUDIO.wav"]:
                    p = os.path.join(data_dir, pat)
                    if os.path.exists(p): audio = p; break
                if audio is None:
                    for fd in [f"{sid}_P", str(sid)]:
                        d = os.path.join(data_dir, fd)
                        if os.path.isdir(d):
                            wavs = glob.glob(os.path.join(d, "*AUDIO*.wav"))
                            if wavs: audio = wavs[0]; break
                metadata[split].append({"session_id": sid, "phq8_score": phq, "phq8_binary": pbin,
                                        "gender": gender, "audio_path": audio, "split": split})
    for s in ["train", "dev", "test"]:
        items = metadata[s]; found = sum(1 for i in items if i["audio_path"])
        dep = sum(1 for i in items if i["phq8_binary"] == 1)
        ctrl = sum(1 for i in items if i["phq8_binary"] == 0)
        print(f"  {s.upper():>5}: {len(items)} sessions ({found} audio) | {dep} dep, {ctrl} ctrl")
    return metadata

def extract_handcrafted(wav, sr=16000, n_mfcc=40, n_mels=80, n_fft=512, win_length=400, hop_length=160):
    mfcc = librosa.feature.mfcc(y=wav, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, win_length=win_length, hop_length=hop_length, n_mels=n_mels)
    d1 = librosa.feature.delta(mfcc); d2 = librosa.feature.delta(mfcc, order=2)
    f0, _, _ = librosa.pyin(wav, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr, hop_length=hop_length)
    f0 = np.nan_to_num(f0).reshape(1, -1)
    rms = librosa.feature.rms(y=wav, hop_length=hop_length)
    zcr = librosa.feature.zero_crossing_rate(wav, hop_length=hop_length)
    sc = librosa.feature.spectral_contrast(y=wav, sr=sr, n_fft=n_fft, hop_length=hop_length)
    ml = min(mfcc.shape[1], f0.shape[1], rms.shape[1], zcr.shape[1], sc.shape[1])
    return np.concatenate([mfcc[:,:ml], d1[:,:ml], d2[:,:ml], f0[:,:ml], rms[:,:ml], zcr[:,:ml], sc[:,:ml]], axis=0).T

class MUSANAugmenter:
    def __init__(self, musan_dir, noise_snr=(5,20), music_snr=(5,15), speech_snr=(13,20), prob=0.5):
        self.prob = prob; self.snr = {"noise": noise_snr, "music": music_snr, "speech": speech_snr}
        self.files = {}
        for cat in ["noise", "music", "speech"]:
            d = os.path.join(musan_dir, cat)
            self.files[cat] = glob.glob(os.path.join(d, "**", "*.wav"), recursive=True) if os.path.exists(d) else []
        print(f"  MUSAN: {sum(len(v) for v in self.files.values())} files")
    def augment(self, wav, sr=16000):
        if random.random() > self.prob: return wav
        avail = [k for k,v in self.files.items() if v]
        if not avail: return wav
        cat = random.choice(avail); nf = random.choice(self.files[cat])
        noise_np, nsr = sf.read(nf, dtype="float32"); noise = torch.from_numpy(noise_np).unsqueeze(0) if noise_np.ndim==1 else torch.from_numpy(noise_np.T)
        if nsr != sr: noise = torchaudio.functional.resample(noise, nsr, sr) if hasattr(torchaudio.functional, "resample") else noise
        if noise.shape[0] > 1: noise = noise.mean(0, keepdim=True)
        if wav.dim() == 1: wav = wav.unsqueeze(0)
        if noise.shape[1] < wav.shape[1]: noise = noise.repeat(1, wav.shape[1]//noise.shape[1]+1)
        noise = noise[:, :wav.shape[1]]
        lo, hi = self.snr[cat]; snr = random.uniform(lo, hi)
        sp = wav.norm(p=2); np_ = noise.norm(p=2)
        if np_ > 0: return (wav + (sp / (10**(snr/20) * np_)) * noise).squeeze(0)
        return wav.squeeze(0)

def time_freq_mask(feat, tmax=50, fmax=10):
    T, F = feat.shape
    if tmax > 0 and T > tmax:
        t0 = random.randint(0, T-tmax); feat[t0:t0+random.randint(1,tmax), :] = 0
    if fmax > 0 and F > fmax:
        f0 = random.randint(0, F-fmax); feat[:, f0:f0+random.randint(1,fmax)] = 0
    return feat

class DAICWOZDataset(Dataset):
    def __init__(self, meta_list, config, augmenter=None, is_train=False):
        self.config = config; self.aug = augmenter; self.is_train = is_train
        self.sr = config.data.sample_rate; self.samples = []
        for item in meta_list:
            if not item["audio_path"] or not os.path.exists(str(item["audio_path"])): continue
            try:
                sfinfo = sf.info(item["audio_path"])
                dur = sfinfo.frames / sfinfo.samplerate
                sl = config.data.max_audio_length_sec; hop = sl - config.data.segment_overlap_sec
                for si in range(max(1, int((dur - sl) / hop) + 1)):
                    self.samples.append({**item, "seg_idx": si, "seg_start": si * hop})
            except Exception as e: print(f"    [WARN] {item['audio_path']}: {e}")
        print(f"    Dataset: {len(self.samples)} segments (train={is_train})")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]; exp_len = int(self.config.data.max_audio_length_sec * self.sr)
        wav_np, sr = sf.read(item["audio_path"], start=int(item["seg_start"]*self.sr), stop=int(item["seg_start"]*self.sr)+exp_len, dtype="float32")
        if wav_np.ndim > 1: wav_np = wav_np.mean(axis=1)
        wav = torch.from_numpy(wav_np)
        if wav.shape[0] < exp_len: wav = F.pad(wav, (0, exp_len - wav.shape[0]))
        if self.is_train and self.aug: wav = self.aug.augment(wav, self.sr)
        # Speed perturbation skipped (torchaudio sox unavailable)
        hc = extract_handcrafted(wav.numpy(), self.sr, self.config.handcrafted.n_mfcc,
            self.config.handcrafted.n_mels, self.config.handcrafted.n_fft,
            self.config.handcrafted.win_length, self.config.handcrafted.hop_length)
        hc = torch.FloatTensor(hc)
        if self.is_train and self.config.augmentation.time_mask_enabled:
            hc = time_freq_mask(hc, self.config.augmentation.time_mask_max_len,
                self.config.augmentation.freq_mask_max_len if self.config.augmentation.freq_mask_enabled else 0)
        return {"waveform": wav, "handcrafted": hc, "label": torch.tensor(item["phq8_binary"], dtype=torch.long),
                "session_id": item["session_id"], "segment_idx": item["seg_idx"]}

def collate_fn(batch):
    wavs = torch.stack([b["waveform"] for b in batch])
    labs = torch.stack([b["label"] for b in batch])
    sids = [b["session_id"] for b in batch]; segs = [b["segment_idx"] for b in batch]
    hcs = [b["handcrafted"] for b in batch]; mt = max(h.shape[0] for h in hcs); fd = hcs[0].shape[1]
    hp = torch.zeros(len(hcs), mt, fd); hm = torch.zeros(len(hcs), mt, dtype=torch.bool)
    for i, h in enumerate(hcs): hp[i, :h.shape[0]] = h; hm[i, :h.shape[0]] = True
    return {"waveform": wavs, "handcrafted": hp, "hc_mask": hm, "label": labs, "session_id": sids, "segment_idx": segs}

def create_dataloaders(metadata, config):
    aug = None
    if config.augmentation.musan_enabled and os.path.exists(config.paths.musan_dir):
        aug = MUSANAugmenter(config.paths.musan_dir, config.augmentation.musan_noise_snr_range,
            config.augmentation.musan_music_snr_range, config.augmentation.musan_speech_snr_range,
            config.augmentation.musan_probability)
    loaders = {}
    for split in ["train", "dev", "test"]:
        istr = split == "train"
        ds = DAICWOZDataset(metadata[split], config, aug if istr else None, istr)
        loaders[split] = DataLoader(ds, batch_size=config.training.batch_size, shuffle=istr,
            num_workers=config.training.num_workers, collate_fn=collate_fn, pin_memory=True, drop_last=istr)
    return loaders
