import os
from dataclasses import dataclass, field
from typing import List

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@dataclass
class PathConfig:
    project_root: str = PROJECT_ROOT
    raw_data_dir: str = os.path.join(PROJECT_ROOT, "data", "raw", "daic_woz")
    musan_dir: str = os.path.join(PROJECT_ROOT, "data", "raw", "musan")
    processed_data_dir: str = os.path.join(PROJECT_ROOT, "data", "processed")
    features_dir: str = os.path.join(PROJECT_ROOT, "data", "features")
    checkpoints_dir: str = os.path.join(PROJECT_ROOT, "checkpoints")
    logs_dir: str = os.path.join(PROJECT_ROOT, "logs")
    results_dir: str = os.path.join(PROJECT_ROOT, "results")
    ui_logs_dir: str = os.path.join(PROJECT_ROOT, "ui_data")
    def ensure_dirs(self):
        for p in [self.raw_data_dir, self.musan_dir, self.processed_data_dir,
                  self.features_dir, self.checkpoints_dir, self.logs_dir,
                  self.results_dir, self.ui_logs_dir]:
            os.makedirs(p, exist_ok=True)

@dataclass
class DataConfig:
    phq8_threshold: int = 10
    sample_rate: int = 16000
    max_audio_length_sec: float = 30.0
    segment_overlap_sec: float = 5.0

@dataclass
class Wav2VecConfig:
    model_name: str = "facebook/wav2vec2-base"
    embedding_dim: int = 768
    extract_layer: int = -1
    freeze_encoder: bool = True
    proj_hidden_dim: int = 256
    proj_output_dim: int = 128
    proj_dropout: float = 0.3

@dataclass
class HandcraftedConfig:
    n_mfcc: int = 40
    n_mels: int = 80
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    cnn_channels: List[int] = field(default_factory=lambda: [64, 128, 256])
    cnn_kernel_sizes: List[int] = field(default_factory=lambda: [5, 3, 3])
    cnn_pool_sizes: List[int] = field(default_factory=lambda: [4, 4, 2])
    cnn_dropout: float = 0.3
    cnn_output_dim: int = 128

@dataclass
class FusionConfig:
    fusion_method: str = "concat_attention"
    attention_heads: int = 4
    fused_dim: int = 256
    classifier_hidden: int = 128
    classifier_dropout: float = 0.4
    num_classes: int = 2

@dataclass
class KLConfig:
    enabled: bool = True
    apply_to: str = "embeddings"
    symmetric: bool = True
    lambda_kl: float = 0.1

@dataclass
class AugmentationConfig:
    musan_enabled: bool = True
    musan_noise_snr_range: tuple = (5, 20)
    musan_music_snr_range: tuple = (5, 15)
    musan_speech_snr_range: tuple = (13, 20)
    musan_probability: float = 0.5
    speed_perturb: bool = True
    speed_factors: List[float] = field(default_factory=lambda: [0.9, 1.0, 1.1])
    time_mask_enabled: bool = True
    time_mask_max_len: int = 50
    freq_mask_enabled: bool = True
    freq_mask_max_len: int = 10

@dataclass
class TrainingConfig:
    optimizer: str = "adamw"
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    wav2vec_lr: float = 1e-5
    batch_size: int = 16
    num_epochs: int = 50
    patience: int = 10
    scheduler: str = "cosine"
    warmup_epochs: int = 5
    use_class_weights: bool = True
    use_amp: bool = True
    seed: int = 42
    gpu_id: int = 0
    num_workers: int = 4

@dataclass
class ExperimentConfig:
    name: str = "dual_branch_v1"
    description: str = "Dual-branch fusion: Wav2Vec2 + Handcrafted"
    paths: PathConfig = field(default_factory=PathConfig)
    data: DataConfig = field(default_factory=DataConfig)
    wav2vec: Wav2VecConfig = field(default_factory=Wav2VecConfig)
    handcrafted: HandcraftedConfig = field(default_factory=HandcraftedConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    kl: KLConfig = field(default_factory=KLConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    def __post_init__(self):
        self.paths.ensure_dirs()

def get_ablation_configs():
    c = {}
    c["full_model"] = ExperimentConfig(name="full_model", description="Complete dual-branch + KL")
    c["wav2vec_only"] = ExperimentConfig(name="wav2vec_only", description="Wav2Vec2 only",
        fusion=FusionConfig(fusion_method="single_branch"), kl=KLConfig(enabled=False))
    c["handcrafted_only"] = ExperimentConfig(name="handcrafted_only", description="Handcrafted only",
        fusion=FusionConfig(fusion_method="single_branch"), kl=KLConfig(enabled=False))
    c["no_kl"] = ExperimentConfig(name="no_kl", description="No KL regularization",
        kl=KLConfig(enabled=False))
    c["concat_only"] = ExperimentConfig(name="concat_only", description="Simple concat fusion",
        fusion=FusionConfig(fusion_method="concat"))
    c["wav2vec_finetuned"] = ExperimentConfig(name="wav2vec_finetuned", description="Wav2Vec fine-tuned",
        wav2vec=Wav2VecConfig(freeze_encoder=False),
        training=TrainingConfig(learning_rate=5e-5, wav2vec_lr=1e-5))
    c["no_augmentation"] = ExperimentConfig(name="no_augmentation", description="No augmentation",
        augmentation=AugmentationConfig(musan_enabled=False, speed_perturb=False,
            time_mask_enabled=False, freq_mask_enabled=False))
    return c
