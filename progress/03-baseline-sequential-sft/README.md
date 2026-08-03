# Task 03 — Baseline Sequential SFT Experiments

## Type

**Spec task** — the deliverable is `spec.md`, not the implementation itself.

## Goal

Design the experimental protocol for measuring catastrophic forgetting in sequential fine-tuning of small LLMs on the ToolBench tool-calling datasets (A=Finance, B=Communication, C=Travel).

## Deliverable

- `spec.md` — comprehensive experimental specification covering:
  - All three sequential transitions (A→B, B→C, A→C)
  - Baselines (single-dataset SFT, sequential SFT, joint training upper bound)
  - Evaluation metrics (BWT, FWT, tool accuracy, JSON validity, semantic error breakdown)
  - Model selection (Qwen2.5 0.5B/1.5B, Qwen3 0.6B/1.5B) and LoRA settings
  - Computational budget
  - Minimum viable output

## Context

- Addresses **RQ2** (syntax vs. semantics in continual learning) and partially **RQ1** (forgetting measurement)
- Builds on Task 02 (three datasets prepared and validated)
- Implementation will be a separate **exec task** following this spec
- Aligned with project spec from Task 01 (models, datasets, baselines, metrics all consistent)

## Status

- [x] spec.md
