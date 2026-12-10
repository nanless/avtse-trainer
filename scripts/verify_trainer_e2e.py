#!/usr/bin/env python3
"""Run end-to-end GPU smoke verification (Native AV-HuBERT load + train step + OLA inference)."""
from avtse_trainer.cli import main_verify

if __name__ == "__main__":
    main_verify()
