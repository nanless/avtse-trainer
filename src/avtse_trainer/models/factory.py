"""Model Factory instantiating `Large` (`AVRoGridNetLarge`), `Streaming` (`CausalAVSubbandStreamNet`), or Legacy `AVTFGridNetV2`."""
from __future__ import annotations

from torch import nn

from avtse_trainer.config import TrainerConfig
from avtse_trainer.models.large_rogridnet import AVRoGridNetLarge
from avtse_trainer.models.streaming_subband import CausalAVSubbandStreamNet
from avtse_trainer.models.tfgridnet_avtse import AVTFGridNetV2

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "av_rogridnet_large": AVRoGridNetLarge,
    "large": AVRoGridNetLarge,
    "causal_av_subband_stream": CausalAVSubbandStreamNet,
    "streaming": CausalAVSubbandStreamNet,
    "small": CausalAVSubbandStreamNet,
    "av_tfgridnet_v2": AVTFGridNetV2,
}


def build_avtse_model(cfg: TrainerConfig) -> nn.Module:
    """Instantiate the configured AV-TSE model architecture from `cfg.get('model.arch', ...)`."""
    arch = str(cfg.get("model.arch", "av_tfgridnet_v2")).strip().lower()
    if arch not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model.arch={arch!r}. Supported: {sorted(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[arch](cfg)
