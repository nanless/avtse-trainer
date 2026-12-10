"""Pure PyTorch 2.10 Zero-Fairseq Native `AV-HuBERT` Visual Speech Backbone (+ Optional LoRA).

Loads official Meta `AV-HuBERT` checkpoints (`large_vox_iter5.pt`, `base_vox_iter5.pt`,
`base_lrs3_iter5.pt`, or fine-tuned `large_noise_pt_noise_ft_433h_only_weights.pt`) directly into
clean PyTorch modules WITHOUT installing legacy `fairseq` or `omegaconf`:
  - Reconstructs exact 3D-Conv + 2D-ResNet18 (`PReLU` or `ReLU`) visual frontend (`feature_extractor_video`).
  - Matches exact `AVHubertModel` modality-concatenation projection:
    `cat([zeros_audio_D, video_D], dim=1) -> LayerNorm(2*D) -> post_extract_proj(2*D -> D)`.
  - Reconstructs `dim=2` weight-normalized grouped positional convolution (`encoder.pos_conv.0`)
    and 12/24-layer Pre-LN (`layer_norm_first=True`) or Post-LN Transformer encoder layers.
  - Supports lightweight rank-`r` LoRA injection on `q_proj` and `v_proj` + intermediate layer extraction.
"""
from __future__ import annotations

import math
from pathlib import Path
import pickle
import types
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


class _FairseqDummyObject:
    """Placeholder class absorbing serialized `fairseq`/`omegaconf` config objects in `.pt` files."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


class _FairseqBypassUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module.startswith(("fairseq", "omegaconf", "hydra")):
            return _FairseqDummyObject
        try:
            return super().find_class(module, name)
        except Exception:
            return _FairseqDummyObject


def load_avhubert_state_dict_zero_fairseq(ckpt_path: str | Path) -> dict[str, torch.Tensor]:
    """Load official `AV-HuBERT` `.pt` weights on Python 3.10+ / PyTorch 2.x without `fairseq`."""
    bypass_mod = types.ModuleType("_fairseq_bypass_pickle")
    bypass_mod.Unpickler = _FairseqBypassUnpickler  # type: ignore[attr-defined]
    bypass_mod.load = lambda f, **kw: _FairseqBypassUnpickler(f).load()  # type: ignore[attr-defined]

    raw = torch.load(str(ckpt_path), map_location="cpu", pickle_module=bypass_mod)
    sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    if not isinstance(sd, dict):
        raise ValueError(f"Checkpoint {ckpt_path} did not contain a state_dict mapping.")

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        nk = k
        for prefix in ("w2v_encoder.w2v_model.", "encoder.w2v_model.", "model."):
            if nk.startswith(prefix):
                nk = nk[len(prefix) :]
        cleaned[nk] = v
    return cleaned


class LoRALinear(nn.Module):
    """Rank-`r` Low-Rank Adaptation wrapper preserving frozen pretrained `nn.Linear` weights."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / max(1, self.rank)
        self.lora_a = nn.Parameter(torch.empty((self.rank, base.in_features)))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, self.rank)))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale
        return out + delta


class _AVHuBERTBasicBlock(nn.Module):
    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        use_prelu: bool = True,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu1: nn.Module = nn.PReLU(num_parameters=planes) if use_prelu else nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu2: nn.Module = nn.PReLU(num_parameters=planes) if use_prelu else nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu2(out + residual)


class _AVHuBERTResNetTrunk(nn.Module):
    def __init__(self, use_prelu: bool = True) -> None:
        super().__init__()
        self.inplanes = 64
        self.use_prelu = use_prelu
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [_AVHuBERTBasicBlock(self.inplanes, planes, stride, downsample, self.use_prelu)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(_AVHuBERTBasicBlock(self.inplanes, planes, 1, None, self.use_prelu))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.avgpool(x).flatten(1)


class _AVHuBERTResEncoder(nn.Module):
    def __init__(self, use_prelu: bool = True) -> None:
        super().__init__()
        act: nn.Module = nn.PReLU(num_parameters=64) if use_prelu else nn.ReLU(inplace=True)
        self.frontend3D = nn.Sequential(
            nn.Conv3d(1, 64, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(64),
            act,
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )
        self.trunk = _AVHuBERTResNetTrunk(use_prelu=use_prelu)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, T, 88, 88)
        B = x.shape[0]
        h = self.frontend3D(x)  # (B, 64, T, 22, 22)
        T_new = h.shape[2]
        h2d = h.transpose(1, 2).contiguous().reshape(B * T_new, h.shape[1], h.shape[3], h.shape[4])
        out = self.trunk(h2d).reshape(B, T_new, 512).transpose(1, 2).contiguous()
        return out  # (B, 512, T)


class _AVHuBERTVideoSubModel(nn.Module):
    def __init__(self, embed_dim: int, use_prelu: bool = True) -> None:
        super().__init__()
        self.resnet = _AVHuBERTResEncoder(use_prelu=use_prelu)
        self.proj = nn.Linear(512, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.resnet(x)  # (B, 512, T)
        return self.proj(h.transpose(1, 2)).transpose(1, 2).contiguous()  # (B, D, T)


class _Dim2WeightNormConv1d(nn.Module):
    """Exact replica of Fairseq `weight_norm(Conv1d(D, D, K, padding=K//2, groups=G), dim=2)`."""

    def __init__(self, channels: int, kernel_size: int = 128, groups: int = 16) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.groups = groups
        self.padding = kernel_size // 2
        self.weight_g = nn.Parameter(torch.ones((1, 1, kernel_size)))
        self.weight_v = nn.Parameter(
            torch.randn((channels, channels // groups, kernel_size)) * 0.02
        )
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_v = torch.linalg.vector_norm(self.weight_v, dim=(0, 1), keepdim=True).clamp_min(1e-12)
        weight = self.weight_v * (self.weight_g / norm_v)
        out = F.conv1d(x, weight, self.bias, padding=self.padding, groups=self.groups)
        if self.kernel_size % 2 == 0:
            out = out[:, :, :-1]  # Fairseq SamePad(128) trims 1 trailing frame
        return F.gelu(out)


class _AVHuBERTSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj: nn.Module = nn.Linear(embed_dim, embed_dim)
        self.k_proj: nn.Module = nn.Linear(embed_dim, embed_dim)
        self.v_proj: nn.Module = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = dropout

    def inject_lora(self, rank: int = 8, alpha: float = 16.0) -> None:
        if isinstance(self.q_proj, nn.Linear):
            self.q_proj = LoRALinear(self.q_proj, rank=rank, alpha=alpha)
        if isinstance(self.v_proj, nn.Linear):
            self.v_proj = LoRALinear(self.v_proj, rank=rank, alpha=alpha)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        if key_padding_mask is not None and torch.any(key_padding_mask):
            # key_padding_mask: True on padded positions -> float mask (-inf on True)
            attn_mask = torch.zeros((B, 1, 1, T), dtype=q.dtype, device=q.device)
            attn_mask = attn_mask.masked_fill(key_padding_mask.view(B, 1, 1, T), float("-inf"))

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out)


class _AVHuBERTEncoderLayer(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        ffn_dim: int,
        num_heads: int,
        layer_norm_first: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layer_norm_first = layer_norm_first
        self.self_attn = _AVHuBERTSelfAttention(embed_dim, num_heads, dropout=dropout)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.layer_norm_first:
            res = x
            x = self.self_attn(self.self_attn_layer_norm(x), key_padding_mask=padding_mask)
            x = res + self.dropout(x)
            res = x
            x = self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))
            return res + self.dropout(x)

        res = x
        x = self.self_attn_layer_norm(res + self.dropout(self.self_attn(x, key_padding_mask=padding_mask)))
        res = x
        x = self.final_layer_norm(res + self.dropout(self.fc2(F.gelu(self.fc1(x)))))
        return x


class _AVHuBERTTransformerEncoder(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        ffn_dim: int,
        num_heads: int,
        num_layers: int,
        pos_groups: int = 16,
        layer_norm_first: bool = True,
    ) -> None:
        super().__init__()
        self.layer_norm_first = layer_norm_first
        self.pos_conv = nn.Sequential(
            _Dim2WeightNormConv1d(embed_dim, kernel_size=128, groups=pos_groups)
        )
        self.layers = nn.ModuleList(
            [
                _AVHuBERTEncoderLayer(
                    embed_dim=embed_dim,
                    ffn_dim=ffn_dim,
                    num_heads=num_heads,
                    layer_norm_first=layer_norm_first,
                )
                for _ in range(num_layers)
            ]
        )
        self.layer_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        *,
        padding_mask: torch.Tensor | None = None,
        output_layer: int | None = None,
    ) -> torch.Tensor:
        if padding_mask is not None and torch.any(padding_mask):
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        x_conv = self.pos_conv[0](x.transpose(1, 2)).transpose(1, 2)
        x = x + x_conv
        if not self.layer_norm_first:
            x = self.layer_norm(x)

        stop_idx = len(self.layers) if output_layer is None else min(len(self.layers), max(1, int(output_layer)))
        for idx in range(stop_idx):
            x = self.layers[idx](x, padding_mask=padding_mask)

        if self.layer_norm_first and stop_idx == len(self.layers):
            x = self.layer_norm(x)
        return x


class NativeAVHuBERTVisualEncoder(nn.Module):
    """Zero-Fairseq Native PyTorch `AV-HuBERT` Visual Speech Encoder (`(B, 1, T, 88, 88) -> (B, T, D)`)."""

    def __init__(
        self,
        *,
        embed_dim: int = 1024,
        ffn_dim: int = 4096,
        num_heads: int = 16,
        num_layers: int = 24,
        fuse_mode: str = "concat",
        use_prelu: bool = True,
        pos_groups: int = 16,
        layer_norm_first: bool = True,
        output_layer: int | None = 18,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)
        self.fuse_mode = fuse_mode
        self.output_layer = output_layer

        self.feature_extractor_video = _AVHuBERTVideoSubModel(self.embed_dim, use_prelu=use_prelu)
        in_norm_dim = self.embed_dim * 2 if fuse_mode == "concat" else self.embed_dim
        self.layer_norm = nn.LayerNorm(in_norm_dim)
        self.post_extract_proj = (
            nn.Linear(in_norm_dim, self.embed_dim) if in_norm_dim != self.embed_dim else None
        )
        self.encoder = _AVHuBERTTransformerEncoder(
            embed_dim=self.embed_dim,
            ffn_dim=ffn_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            pos_groups=pos_groups,
            layer_norm_first=layer_norm_first,
        )

    @classmethod
    def from_pretrained_or_init(
        cls,
        ckpt_path: str | Path | None = None,
        *,
        output_layer: int | None = 18,
        freeze_base: bool = True,
        unfreeze_top_k_layers: int = 0,
        use_lora: bool = True,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        fallback_embed_dim: int = 256,
        fallback_layers: int = 2,
    ) -> tuple[NativeAVHuBERTVisualEncoder, dict[str, Any]]:
        """Instantiate from an official Meta `AV-HuBERT` `.pt` checkpoint or lightweight scratch config."""
        if ckpt_path and Path(ckpt_path).is_file():
            sd = load_avhubert_state_dict_zero_fairseq(ckpt_path)
            embed_dim = int(sd["feature_extractor_video.proj.weight"].shape[0])
            ffn_dim = int(sd["encoder.layers.0.fc1.weight"].shape[0])
            layer_ids = {
                int(k.split(".")[2]) for k in sd if k.startswith("encoder.layers.") and k.split(".")[2].isdigit()
            }
            num_layers = max(layer_ids) + 1
            num_heads = 16 if embed_dim == 1024 else (12 if embed_dim == 768 else max(4, embed_dim // 32))
            ln_dim = int(sd["layer_norm.weight"].shape[0])
            fuse_mode = "concat" if ln_dim == embed_dim * 2 else "add"
            use_prelu = "feature_extractor_video.resnet.frontend3D.2.weight" in sd
            pos_groups = embed_dim // int(sd["encoder.pos_conv.0.weight_v"].shape[1])

            model = cls(
                embed_dim=embed_dim,
                ffn_dim=ffn_dim,
                num_heads=num_heads,
                num_layers=num_layers,
                fuse_mode=fuse_mode,
                use_prelu=use_prelu,
                pos_groups=pos_groups,
                layer_norm_first=True,
                output_layer=output_layer,
            )
            own_keys = set(model.state_dict().keys())
            filtered_sd = {k: v for k, v in sd.items() if k in own_keys}
            missing, unexpected = model.load_state_dict(filtered_sd, strict=False)
            if missing:
                raise RuntimeError(f"Missing visual/encoder keys when loading AV-HuBERT {ckpt_path}: {missing[:10]}")

            if freeze_base:
                for p in model.parameters():
                    p.requires_grad_(False)
                if unfreeze_top_k_layers > 0:
                    for layer in model.encoder.layers[-int(unfreeze_top_k_layers) :]:
                        for p in layer.parameters():
                            p.requires_grad_(True)
                if use_lora:
                    stop_l = num_layers if output_layer is None else min(num_layers, int(output_layer))
                    for layer in model.encoder.layers[:stop_l]:
                        layer.self_attn.inject_lora(rank=lora_rank, alpha=lora_alpha)

            info = {
                "loaded_pretrained": True,
                "ckpt_path": str(ckpt_path),
                "embed_dim": embed_dim,
                "num_layers": num_layers,
                "output_layer": output_layer,
                "matched_tensors": len(filtered_sd),
                "missing_keys": len(missing),
                "unexpected_filtered": len(unexpected),
                "lora_enabled": bool(freeze_base and use_lora),
            }
            return model, info

        # Lightweight scratch configuration (used for unit tests or scratch pretraining without .pt)
        d = int(fallback_embed_dim)
        model = cls(
            embed_dim=d,
            ffn_dim=d * 4,
            num_heads=max(4, d // 64),
            num_layers=int(fallback_layers),
            fuse_mode="concat",
            use_prelu=True,
            pos_groups=max(1, min(16, d // 16)),
            layer_norm_first=True,
            output_layer=None,
        )
        return model, {
            "loaded_pretrained": False,
            "ckpt_path": None,
            "embed_dim": d,
            "num_layers": int(fallback_layers),
            "output_layer": None,
            "matched_tensors": 0,
            "missing_keys": 0,
            "lora_enabled": False,
        }

    def forward(
        self,
        lip_88_gray_5d: torch.Tensor,
        *,
        padding_mask_25hz: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode `(B, 1, T, 88, 88)` normalized mouth sequence -> `(B, T, embed_dim)` at 25Hz."""
        feat_video = self.feature_extractor_video(lip_88_gray_5d)  # (B, D, T)
        if self.fuse_mode == "concat":
            # CRITICAL: Meta AVHubertModel concatenates [zeros_audio, feat_video] along channel dim=1!
            zeros_audio = torch.zeros_like(feat_video)
            fused = torch.cat([zeros_audio, feat_video], dim=1)
        else:
            fused = feat_video

        x = self.layer_norm(fused.transpose(1, 2))
        if self.post_extract_proj is not None:
            x = self.post_extract_proj(x)
        return self.encoder(x, padding_mask=padding_mask_25hz, output_layer=self.output_layer)

    def forward_all_layers(
        self,
        lip_88_gray_5d: torch.Tensor,
        *,
        padding_mask_25hz: torch.Tensor | None = None,
        max_layer: int | None = None,
    ) -> list[torch.Tensor]:
        """Return all intermediate Transformer states `[h_1, ..., h_L]` for SUPERB layer pooling."""
        feat_video = self.feature_extractor_video(lip_88_gray_5d)
        fused = torch.cat([torch.zeros_like(feat_video), feat_video], dim=1) if self.fuse_mode == "concat" else feat_video
        x = self.layer_norm(fused.transpose(1, 2))
        if self.post_extract_proj is not None:
            x = self.post_extract_proj(x)
        if padding_mask_25hz is not None and torch.any(padding_mask_25hz):
            x = x.masked_fill(padding_mask_25hz.unsqueeze(-1), 0.0)
        x = x + self.encoder.pos_conv[0](x.transpose(1, 2)).transpose(1, 2)
        if not self.encoder.layer_norm_first:
            x = self.encoder.layer_norm(x)
        stop = len(self.encoder.layers) if max_layer is None else min(len(self.encoder.layers), max(1, int(max_layer)))
        states: list[torch.Tensor] = []
        for idx in range(stop):
            x = self.encoder.layers[idx](x, padding_mask=padding_mask_25hz)
            states.append(self.encoder.layer_norm(x) if (self.encoder.layer_norm_first and idx == len(self.encoder.layers) - 1) else x)
        return states


class AVHuBERTSUPERBLayerPool(nn.Module):
    """SUPERB-style Per-Layer Non-Affine LayerNorm + Softmax-Simplex Weighted Sum across `L` layers."""

    def __init__(self, num_layers: int, embed_dim: int, peak_ratio: float = 0.65) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.embed_dim = int(embed_dim)
        # Mild Gaussian prior centered around middle-upper viseme/phonetic layers (e.g. L14-18 of 24)
        idx = torch.linspace(0.0, 1.0, steps=self.num_layers)
        init_logits = -1.5 * (idx - float(peak_ratio)).pow(2)
        self.layer_logits = nn.Parameter(init_logits)

    def forward(self, layer_states: list[torch.Tensor]) -> torch.Tensor:
        n = min(len(layer_states), self.num_layers)
        weights = torch.softmax(self.layer_logits[:n], dim=0)
        acc = torch.zeros_like(layer_states[0])
        for i in range(n):
            normed = F.layer_norm(layer_states[i], (self.embed_dim,))
            acc = acc + weights[i] * normed
        return acc
