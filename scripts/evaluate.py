#!/usr/bin/env python3
"""Evaluate an `AVTFGridNetV2` checkpoint across all 6 active + silent AV-TSE metrics."""
from avtse_trainer.cli import main_eval

if __name__ == "__main__":
    main_eval()
