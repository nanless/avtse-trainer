#!/usr/bin/env python3
"""Launch single-GPU or multi-GPU DDP training (`torchrun --nproc_per_node=2 scripts/train.py ...`)."""
from avtse_trainer.cli import main_train

if __name__ == "__main__":
    main_train()
