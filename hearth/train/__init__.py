"""Hearth trainer: datasets, LoRA training, exams and the adapter registry (WS7).

Heavy deps (torch, peft, trl, transformers, datasets) are imported lazily inside functions so every module here
imports on a CPU-only Mac.
"""
