# -*- coding: utf-8 -*-
# @Time    : 2025/9/19
# @Author  : XCC
# @File    : Multimodal_MoE.py
# @Software: PyCharm
from typing import Optional, Sequence
from types import SimpleNamespace
import argparse
import torch
import torch.nn as nn
from transformers import ClapModel
from torchinfo import summary

from .Conformer import ConformerBlock, AttentivePool, SinusoidalPositionalEncoding
from .CNN_ref import CNN

Tensor = torch.Tensor

class TimeConformerBranch(nn.Module):
    """Conformer encoder for 1D audio features."""
    def __init__(
        self,
        input_dim: int = 128,
        d_model: int = 128,
        n_blocks: int = 4,
        ff_expansion_factor: int = 4,
        conv_expansion_factor: int = 2,
        heads: int = 8,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
        max_len: int = 10000,
        target_dim: int = 512
    ):
        super().__init__()
        self.input_dim = input_dim
        self.in_proj = nn.Linear(input_dim, d_model) if input_dim != d_model else nn.Identity()
        self.blocks = nn.ModuleList(
            [
                ConformerBlock(
                    dim=d_model,
                    ff_expansion_factor=ff_expansion_factor,
                    conv_expansion_factor=conv_expansion_factor,
                    heads=heads,
                    conv_kernel_size=conv_kernel_size,
                    dropout=dropout,
                    max_len=max_len,
                )
                for _ in range(n_blocks)
            ]
        )
        self.pool = AttentivePool(d_model)
        self.out_proj = nn.Linear(d_model, target_dim) if d_model != target_dim else nn.Identity()
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len)

    def forward(self, time, lengths=None):
        """Returns pooled Conformer features."""
        time = time.squeeze(1)
        time = time.transpose(1, 2)
        x = self.in_proj(time)
        # 转换为 (seq_len, batch, dim) 以匹配 Conformer 输入
        sequence = x.transpose(0, 1)
        sequence = self.pos_enc(sequence)
        for block in self.blocks:
            sequence = block(sequence)
        # 转回 (batch, seq_len, dim)
        sequence = sequence.transpose(0, 1)

        if lengths is None:
            device = sequence.device
            lengths = torch.full((sequence.size(0),), sequence.size(1), dtype=torch.long, device=device)

        pooled = self.pool(sequence, lengths)

        return self.out_proj(pooled)

class SpectrogramCNNBranch(nn.Module):
    """CNN branch for 2D spectrograms using the reference CNN."""

    def __init__(self, target_dim: int = 512):
        super().__init__()
        self.cnn = CNN()
        with torch.no_grad():
            dummy = torch.randn(1, 1, 40, 94)
            out = self.cnn(dummy)
            self.feature_dim = out.view(1, -1).size(1)
        self.proj = nn.Linear(self.feature_dim, target_dim) if target_dim != self.feature_dim else nn.Identity()

    def forward(self, spectrogram):
        """Returns pooled CNN features for inputs shaped (batch, 1, freq, time)."""
        features = self.cnn(spectrogram)
        return self.proj(features)

class ClapTextBranch(nn.Module):
    """Frozen CLAP text encoder branch."""

    # def __init__(self, pretrained_model_name: str = r"E:\数据集\Research_Project\Zero-Shot_Project\clap-htsat-unfused", target_dim: int = 512):
    # def __init__(self, pretrained_model_name=r"X:\数据集\Research_Project\Zero-Shot_Project\clap-htsat-unfused", target_dim: int = 512):
    def __init__(self, args, target_dim: int = 512):
        super().__init__()
        # self.processor = ClapProcessor.from_pretrained(pretrained_model_name, local_files_only=True)
        self.pretrained_model_name = args.clap_model_path
        self.text_model = ClapModel.from_pretrained(self.pretrained_model_name, local_files_only=True)
        self.text_model.eval()
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.text_model.to(self.device)
        text_dim = self._infer_text_dim()
        self.proj = nn.Linear(text_dim, target_dim) if target_dim != text_dim else nn.Identity()

        for param in self.text_model.parameters():
            param.requires_grad_(False)

    def _infer_text_dim(self) -> int:
        projection = getattr(self.text_model, "text_projection", None)

        if projection is not None:
            if hasattr(projection, "out_features"):
                return projection.out_features
            if hasattr(projection, "weight"):
                return projection.weight.size(0)
            if hasattr(projection, "in_features"):
                return projection.in_features
        
        inner_proj = getattr(projection, "projection", None)
        if inner_proj is not None:
            if hasattr(inner_proj, "out_features"):
                return inner_proj.out_features
            if hasattr(inner_proj, "weight"):
                return inner_proj.weight.size(0)
            if hasattr(inner_proj, "in_features"):
                return inner_proj.in_features

        cfg = getattr(self.text_model, "config", None)
        if cfg is not None:
            if hasattr(cfg, "projection_dim"):
                return cfg.projection_dim
            if hasattr(cfg, "text_embed_dim"):
                return cfg.text_embed_dim

        text_cfg = getattr(cfg, "text_config", None) if cfg is not None else None
        if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
            return text_cfg.hidden_size

        raise AttributeError(
            "Unable to infer CLAP text embedding dimension from the loaded model."
        )

    def forward(self, tokenized_inputs):
        tokenized_inputs = {k: v.to(self.device) for k, v in tokenized_inputs.items()}
        text_feat = self.text_model.get_text_features(**tokenized_inputs)
        return self.proj(text_feat)

    def train(self, mode: bool = True):
        super().train(mode)
        self.text_model.eval()
        return self

class CrossAttentionBlock(nn.Module):
    """Single cross-attention block with residual feed-forward."""
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1, ff_multiplier: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_multiplier * embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_multiplier * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )
        self.ln2 = nn.LayerNorm(embed_dim)

    def forward(self, query: Tensor, context: Tensor) -> Tensor:
        attn_out, _ = self.attn(query, context, context, need_weights=False)
        query = self.ln1(query + self.dropout(attn_out))
        ff_out = self.ffn(query)
        return self.ln2(query + ff_out)

class CrossAttentionFusionHead(nn.Module):
    """Learns a fused representation by querying modality features via cross-attention."""
    def __init__(
        self,
        embed_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        ff_multiplier: int = 4,
        output_dim: Optional[int] = None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.layers = nn.ModuleList(
            [
                CrossAttentionBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    ff_multiplier=ff_multiplier,
                )
                for _ in range(num_layers)
            ]
        )
        self.fusion_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, features: Sequence[Tensor]) -> Tensor:
        valid_features = [feat for feat in features if feat is not None]
        if not valid_features:
            raise ValueError("CrossAttentionFusionHead expects at least one modality feature.")

        batch_size = valid_features[0].size(0)
        if any(feat.size(0) != batch_size for feat in valid_features):
            raise ValueError("All modality features must share the same batch dimension.")

        device = self.fusion_token.device
        processed = [feat.to(device) if feat.device != device else feat for feat in valid_features]
        context = torch.stack(processed, dim=1)
        fusion = self.fusion_token.expand(batch_size, -1, -1)
        for layer in self.layers:
            fusion = layer(fusion, context)
        fused = self.norm(fusion).squeeze(1)
        return fused

class TopKMoEClassifier(nn.Module):
    """Mixture-of-experts classifier that operates on fused embeddings."""
    def __init__(
        self,
        input_dim: int,
        expert_num: int = 8,
        output_dim: int = 4,
        top_k: int = 3,
        balance_wt: float = 0.01,
    ):
        super().__init__()
        if expert_num < 1:
            raise ValueError('expert_num must be at least 1.')
        self.input_dim = input_dim
        self.expert_num = expert_num
        self.output_dim = output_dim
        self.top_k = max(1, min(top_k, expert_num))
        self.balance_wt = balance_wt
        self.routing = nn.Linear(input_dim, expert_num)
        self.experts = nn.ModuleList(
            [nn.Linear(input_dim, output_dim) for _ in range(expert_num)]
        )

    def forward(self, features):
        return self.forward_from_features(features)

    def forward_from_features(self, features):
        routing_score = self.routing(features)
        routing_prob = torch.softmax(routing_score, dim=-1)

        k = self.top_k
        top_values, top_indices = routing_prob.topk(k, dim=1)
        weights = top_values / top_values.sum(dim=1, keepdim=True).clamp_min(1e-9)

        expert_outputs = torch.stack(
            [expert(features) for expert in self.experts], dim=1
        )
        gathered = expert_outputs.gather(
            1, top_indices.unsqueeze(-1).expand(-1, -1, self.output_dim)
        )
        logits = (weights.unsqueeze(-1) * gathered).sum(dim=1)

        pi = routing_prob.mean(dim=0)
        balance_term = torch.log(
            torch.tensor(self.expert_num, dtype=pi.dtype, device=pi.device)
        )
        balance_loss = self.balance_wt * (
            (pi * pi.clamp_min(1e-9).log()).sum() + balance_term
        )

        return logits, balance_loss

class MultimodalModel(nn.Module):
    """Complete multimodal encoder with cross-attention fusion head and MoE classifier."""
    def __init__(
        self,
        args,
        time_branch = None,
        spectrogram_branch = None,
        text_branch = None,
        fusion_embed_dim = 512,
        fusion_heads = 8,
        fusion_layers = 2,
        ff_multiplier = 4,
        dropout = 0.1,
        fusion_output_dim = None,
        num_classes = 4,
        classifier = None,
        classifier_kwargs = None,
    ):
        super().__init__()
        fusion_output_dim = fusion_embed_dim if fusion_output_dim is None else fusion_output_dim
        self.time_branch = time_branch or TimeConformerBranch(target_dim=fusion_embed_dim)
        self.spectrogram_branch = spectrogram_branch or SpectrogramCNNBranch(target_dim=fusion_embed_dim)
        self.text_branch = text_branch or ClapTextBranch(args, target_dim=fusion_embed_dim)
        self.modality_norms = nn.ModuleDict({
            "time": nn.LayerNorm(fusion_embed_dim),
            "spectrogram": nn.LayerNorm(fusion_embed_dim),
            "text": nn.LayerNorm(fusion_embed_dim),
        })
        self.fusion_head = CrossAttentionFusionHead(
            embed_dim=fusion_embed_dim,
            num_heads=fusion_heads,
            num_layers=fusion_layers,
            dropout=dropout,
            ff_multiplier=ff_multiplier,
            output_dim=fusion_output_dim,
        )

        classifier_kwargs = dict(classifier_kwargs or {})
        classifier_kwargs.setdefault('input_dim', fusion_output_dim)
        classifier_kwargs.setdefault('output_dim', num_classes)
        if classifier is None:
            self.classifier = TopKMoEClassifier(**classifier_kwargs)
        else:
            self.classifier = classifier

    def forward(
        self,
        time=None,
        spectrogram=None,
        text_tokens=None,
        audio_lengths=None,
    ):
        outputs = {}
        features = []

        if time is not None:
            time_feat = self.time_branch(time, lengths=audio_lengths)
            time_feat = self.modality_norms["time"](time_feat)
            outputs['time'] = time_feat
            features.append(time_feat)
        if spectrogram is not None:
            spec_feat = self.spectrogram_branch(spectrogram)
            spec_feat = self.modality_norms["spectrogram"](spec_feat)
            outputs['spectrogram'] = spec_feat
            features.append(spec_feat)
        if text_tokens is not None:
            text_feat = self.text_branch(text_tokens)
            text_feat = self.modality_norms["text"](text_feat)
            outputs['text'] = text_feat
            features.append(text_feat)

        fusion_feat = self.fusion_head(features)
        outputs['fusion'] = fusion_feat

        classifier_input = fusion_feat
        logits, balance_loss = self._apply_classifier(classifier_input)
        outputs['logits'] = logits
        if balance_loss is not None:
            outputs['balance_loss'] = balance_loss

        return outputs

    def _apply_classifier(self, features):
        if hasattr(self.classifier, 'forward_from_features'):
            return self.classifier.forward_from_features(features)
        logits = self.classifier(features)
        return logits, None

if __name__ == "__main__":
    args = argparse.Namespace(
        num_classes=4,
        expert_num=8,
        top_k=3,
        fusion_embed_dim=512,
        clap_model_path=r"/root/autodl-tmp/DeepShip_Dataset/clap-htsat-unfused",
        # clap_model_path=r"X:\数据集\Research_Project\Zero-Shot_Project\clap-htsat-unfused",
    )

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    classifier_kwargs = {
        'expert_num': args.expert_num,
        'top_k': args.top_k,
        'balance_wt': 0.01,
    }

    model = MultimodalModel(
        args,
        fusion_embed_dim=args.fusion_embed_dim,
        fusion_output_dim=args.fusion_embed_dim,
        num_classes=args.num_classes,
        classifier_kwargs=classifier_kwargs,
        text_branch=nn.Identity(),
    ).to(device)

    summary(
        model,
        input_data={
            'time': torch.randn(1, 128, 94, device=device),
            'spectrogram': torch.randn(1, 1, 40, 94, device=device),
        },
        device=device,
    )