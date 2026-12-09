"""Unit tests for Zero-Fairseq Native AV-HuBERT, LoRA injection, and 3-mode Dual-Stream Visual Frontend."""
from __future__ import annotations

from pathlib import Path
import torch

from avtse_trainer.models.avhubert_native import NativeAVHuBERTVisualEncoder
from avtse_trainer.models.visual_frontend import DualStreamVisualFrontend


def test_native_avhubert_scratch_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    # Build a synthetic Fairseq-shaped AV-HuBERT checkpoint (`embed_dim=128, num_layers=2`)
    ref_model = NativeAVHuBERTVisualEncoder(
        embed_dim=128,
        ffn_dim=512,
        num_heads=4,
        num_layers=2,
        fuse_mode="concat",
        use_prelu=True,
        pos_groups=8,
        layer_norm_first=True,
        output_layer=2,
    ).eval()
    ckpt_file = tmp_path / "mock_avhubert.pt"
    torch.save({"model": ref_model.state_dict()}, str(ckpt_file))

    loaded, info = NativeAVHuBERTVisualEncoder.from_pretrained_or_init(
        ckpt_file,
        output_layer=2,
        freeze_base=True,
        use_lora=True,
        lora_rank=4,
        lora_alpha=8.0,
    )
    assert info["loaded_pretrained"] is True
    assert info["missing_keys"] == 0
    assert info["lora_enabled"] is True

    # Base weights frozen, LoRA A/B weights trainable
    trainable_names = [n for n, p in loaded.named_parameters() if p.requires_grad]
    assert len(trainable_names) == 2 * 2 * 2  # 2 layers * (q_proj, v_proj) * (lora_a, lora_b)

    lip_in = torch.randn((2, 1, 16, 88, 88), dtype=torch.float32)
    # Since lora_b is initialized to zero, initial forward output matches reference bit-for-bit!
    with torch.no_grad():
        y_ref = ref_model(lip_in)
        y_lora = loaded.eval()(lip_in)
    assert y_lora.shape == (2, 16, 128)
    assert torch.allclose(y_ref, y_lora, atol=1e-5)


def test_dual_stream_visual_frontend_all_three_modes(tmp_path: Path) -> None:
    ref_model = NativeAVHuBERTVisualEncoder(
        embed_dim=128,
        ffn_dim=512,
        num_heads=4,
        num_layers=2,
        fuse_mode="concat",
        use_prelu=True,
        pos_groups=8,
        layer_norm_first=True,
        output_layer=2,
    )
    ckpt_file = tmp_path / "mock_avhubert_modes.pt"
    torch.save({"model": ref_model.state_dict()}, str(ckpt_file))

    vid = torch.rand((2, 20, 3, 112, 112), dtype=torch.float32)
    vf = torch.tensor([20, 15], dtype=torch.long)

    for mode in ("dual_avhubert_face", "distilled_fullface_student", "lip_only_avhubert"):
        fe = DualStreamVisualFrontend(
            mode=mode,
            avhubert_ckpt_path=str(ckpt_file),
            avhubert_output_layer=2,
            freeze_avhubert=True,
            use_lora=(mode != "distilled_fullface_student"),
            lora_rank=4,
            face_dim=64,
            fused_dim=96,
        ).train()
        out = fe(vid, valid_frames_25hz=vf)
        assert out["visual_feat_25hz"].shape == (2, 20, 96)
        assert out["visual_pvad_logits_25hz"].shape == (2, 20)
        if mode == "distilled_fullface_student":
            assert float(out["distill_loss"].item()) > 0.0
        loss = out["visual_feat_25hz"].pow(2).mean() + out["distill_loss"]
        loss.backward()
