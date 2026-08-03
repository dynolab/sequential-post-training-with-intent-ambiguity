# Task 03 — Baseline Sequential SFT Experiments

## Goal

Design the experimental protocol for measuring catastrophic forgetting in sequential fine-tuning of small LLMs on the ToolBench tool-calling datasets (A=Finance, B=Communication, C=Travel). This is a **spec task** — the deliverable is `spec.md`, not the implementation itself.

## Deliverable

- `spec.md` — comprehensive experimental specification covering:
  - All three sequential transitions (A→B, B→C, A→C)
  - Baselines (sequential SFT without ambiguity-aware objectives)
  - Evaluation metrics (BWT, FWT, tool accuracy, JSON validity, semantic error breakdown)
  - Model selection and training settings
  - Computational budget
  - Minimum viable output

## Context

- Addresses **RQ2** (syntax vs. semantics in continual learning) and partially **RQ1** (interplay of ambiguity and forgetting — the forgetting-measurement half)
- Builds on Task 02 (the three datasets are already prepared and validated)
- Implementation (the actual fine-tuning runs) will be a separate **exec task** following this spec

## Status

- [ ] spec.md
