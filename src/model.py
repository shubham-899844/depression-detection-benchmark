import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2Model
from typing import Dict, Optional

class Wav2VecBranch(nn.Module):
    def __init__(self, model_name="facebook/wav2vec2-base", freeze=True,
                 proj_hidden=256, proj_output=128, dropout=0.3):
        super().__init__()
        self.freeze = freeze
        self.wav2vec = Wav2Vec2Model.from_pretrained(model_name)
        if freeze:
            for p in self.wav2vec.parameters():
                p.requires_grad = False
            self.wav2vec.eval()
        self.hidden_size = self.wav2vec.config.hidden_size
        self.layer_weights = nn.Parameter(torch.ones(self.wav2vec.config.num_hidden_layers + 1))
        self.attn_pool = nn.Sequential(nn.Linear(self.hidden_size, 128), nn.Tanh(), nn.Linear(128, 1))
        self.projection = nn.Sequential(
            nn.Linear(self.hidden_size, proj_hidden), nn.BatchNorm1d(proj_hidden),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(proj_hidden, proj_output), nn.BatchNorm1d(proj_output))

    def forward(self, waveform):
        if self.freeze:
            with torch.no_grad():
                out = self.wav2vec(waveform, output_hidden_states=True)
        else:
            out = self.wav2vec(waveform, output_hidden_states=True)
        stacked = torch.stack(out.hidden_states, dim=0)
        w = F.softmax(self.layer_weights, dim=0)
        weighted = (stacked * w.view(-1, 1, 1, 1)).sum(dim=0)
        attn = F.softmax(self.attn_pool(weighted), dim=1)
        pooled = (weighted * attn).sum(dim=1)
        return self.projection(pooled), pooled

class HandcraftedBranch(nn.Module):
    def __init__(self, input_dim=130, channels=(64, 128, 256),
                 kernel_sizes=(5, 3, 3), pool_sizes=(4, 4, 2),
                 dropout=0.3, proj_output=128):
        super().__init__()
        layers = []
        prev = input_dim
        for ch, k, p in zip(channels, kernel_sizes, pool_sizes):
            layers.extend([nn.Conv1d(prev, ch, k, padding=k//2),
                          nn.BatchNorm1d(ch), nn.GELU(), nn.MaxPool1d(p), nn.Dropout(dropout)])
            prev = ch
        self.cnn = nn.Sequential(*layers)
        self.final_ch = channels[-1]
        self.attn_pool = nn.Sequential(nn.Linear(self.final_ch, 64), nn.Tanh(), nn.Linear(64, 1))
        self.projection = nn.Sequential(
            nn.Linear(self.final_ch, 256), nn.BatchNorm1d(256),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, proj_output), nn.BatchNorm1d(proj_output))

    def forward(self, features, mask=None):
        x = features.transpose(1, 2)
        x = self.cnn(x).transpose(1, 2)
        attn = F.softmax(self.attn_pool(x), dim=1)
        pooled = (x * attn).sum(dim=1)
        return self.projection(pooled), pooled

class AttentionFusion(nn.Module):
    def __init__(self, embed_dim=128, num_heads=4, fused_dim=256, dropout=0.3):
        super().__init__()
        self.proj = nn.Linear(embed_dim, fused_dim)
        self.self_attn = nn.MultiheadAttention(fused_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(fused_dim)
        self.ffn = nn.Sequential(nn.Linear(fused_dim, fused_dim*2), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(fused_dim*2, fused_dim), nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(fused_dim)

    def forward(self, emb1, emb2):
        seq = torch.cat([self.proj(emb1).unsqueeze(1), self.proj(emb2).unsqueeze(1)], dim=1)
        attn_out, _ = self.self_attn(seq, seq, seq)
        seq = self.norm1(seq + attn_out)
        seq = self.norm2(seq + self.ffn(seq))
        return seq.mean(dim=1)

class GatedFusion(nn.Module):
    def __init__(self, embed_dim=128, fused_dim=256):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(embed_dim*2, embed_dim), nn.Sigmoid())
        self.proj = nn.Linear(embed_dim, fused_dim)
    def forward(self, emb1, emb2):
        g = self.gate(torch.cat([emb1, emb2], -1))
        return self.proj(g * emb1 + (1 - g) * emb2)

class DualBranchDepressionDetector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wav2vec_branch = Wav2VecBranch(
            config.wav2vec.model_name, config.wav2vec.freeze_encoder,
            config.wav2vec.proj_hidden_dim, config.wav2vec.proj_output_dim, config.wav2vec.proj_dropout)
        self.handcrafted_branch = HandcraftedBranch(
            129, tuple(config.handcrafted.cnn_channels), tuple(config.handcrafted.cnn_kernel_sizes),
            tuple(config.handcrafted.cnn_pool_sizes), config.handcrafted.cnn_dropout, config.handcrafted.cnn_output_dim)
        embed_dim = config.wav2vec.proj_output_dim
        fm = config.fusion.fusion_method
        if fm == "concat_attention":
            self.fusion = AttentionFusion(embed_dim, config.fusion.attention_heads, config.fusion.fused_dim, config.fusion.classifier_dropout)
        elif fm == "gated":
            self.fusion = GatedFusion(embed_dim, config.fusion.fused_dim)
        elif fm == "concat":
            self.fusion = nn.Sequential(nn.Linear(embed_dim*2, config.fusion.fused_dim), nn.GELU(), nn.Dropout(config.fusion.classifier_dropout))
        elif fm == "single_branch":
            self.fusion = nn.Identity()
        cls_in = config.fusion.fused_dim if fm != "single_branch" else embed_dim
        self.classifier = nn.Sequential(
            nn.Linear(cls_in, config.fusion.classifier_hidden), nn.GELU(),
            nn.Dropout(config.fusion.classifier_dropout), nn.Linear(config.fusion.classifier_hidden, config.fusion.num_classes))

    def forward(self, waveform, handcrafted, hc_mask=None):
        fm = self.config.fusion.fusion_method
        if fm == "single_branch":
            if "wav2vec" in self.config.name:
                emb, _ = self.wav2vec_branch(waveform)
                return {"logits": self.classifier(emb), "w2v_emb": emb, "hc_emb": None, "fused": emb}
            else:
                emb, _ = self.handcrafted_branch(handcrafted, hc_mask)
                return {"logits": self.classifier(emb), "w2v_emb": None, "hc_emb": emb, "fused": emb}
        w2v_emb, _ = self.wav2vec_branch(waveform)
        hc_emb, _ = self.handcrafted_branch(handcrafted, hc_mask)
        if isinstance(self.fusion, (AttentionFusion, GatedFusion)):
            fused = self.fusion(w2v_emb, hc_emb)
        else:
            fused = self.fusion(torch.cat([w2v_emb, hc_emb], -1))
        return {"logits": self.classifier(fused), "w2v_emb": w2v_emb, "hc_emb": hc_emb, "fused": fused}

def kl_divergence_loss(emb1, emb2, symmetric=True):
    p = F.log_softmax(emb1, -1)
    q = F.softmax(emb2, -1)
    kl = F.kl_div(p, q, reduction="batchmean")
    if symmetric:
        kl2 = F.kl_div(F.log_softmax(emb2, -1), F.softmax(emb1, -1), reduction="batchmean")
        return (kl + kl2) / 2
    return kl

class DepressionDetectionLoss(nn.Module):
    def __init__(self, config, class_weights=None):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.use_kl = config.kl.enabled
        self.kl_lambda = config.kl.lambda_kl
        self.kl_sym = config.kl.symmetric
    def forward(self, outputs, labels):
        ce = self.ce(outputs["logits"], labels)
        kl = torch.tensor(0.0, device=ce.device)
        if self.use_kl and outputs["w2v_emb"] is not None and outputs["hc_emb"] is not None:
            kl = kl_divergence_loss(outputs["w2v_emb"], outputs["hc_emb"], self.kl_sym)
        return {"total_loss": ce + self.kl_lambda * kl, "ce_loss": ce, "kl_loss": kl}
