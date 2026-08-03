## Milestone: M1 — Data preparation and baseline SFT

**T = 2026-03-01**

*Constitution roadmap reference: M1 — ToolBench datasets A, B, C with verified disjoint schemas; baseline sequential SFT pipeline; forgetting measured across all three transitions (A→B, B→C, A→C)*

### Task table

| ID | Task name | Status | Duration (weeks) | Spec ref | Notes |
|----|-----------|--------|------------------|----------|-------|
| 01 | Project insight | Done | 1 | `01-project-specification-insight.md` | |
| 02 | ToolBench datasets A, B, and C preparation | Done | 3 | `02-toolbench-datasets-data.md` | Finance, Communication, Travel categories extracted; train/val/test splits in OpenAI function-call format; pairwise disjoint schemas verified |
| 03 | Baseline sequential SFT experiments | Todo | 3 | `03-baseline-sequential-sft-empirical.md` | Implement SFT/LoRA pipeline; train on all three transitions (A→B, B→C, A→C) without ambiguity-aware objectives; measure catastrophic forgetting (BWT, tool accuracy, JSON validity, semantic error breakdown). RQ1, RQ2 |

---

### Backlog tasks

| Task name | Notes |
|-----------|-------|
| Ambiguity dataset construction | ≥500 examples, LLM-assisted + programmatic. RQ1, RQ3 |
| Ambiguity-aware SFT experiments | Concurrent training on ambiguity dataset + sequential fine-tuning. RQ1, RQ3 |
| RL fine-tuning experiments | Conditional on compute and SFT stability. RQ3 |
| Combined analysis of ambiguity and forgetting | Cross-transition analysis. |
| Ablations and robustness checks | Model size, task order, training mix. |
| Final deliverables | Plots, tables, report/paper draft, cleaned code. |
