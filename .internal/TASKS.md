# Tasks

| Task | Start date | End date | Status | Comment |
|------|------------|----------|--------|---------|
| 10. Final deliverables | | | planned | Plots, tables, report/paper draft, presentation, and cleaned code. |
| 09. Ablations and robustness checks | | | planned | Vary model size, task order, and training mix to validate the main conclusions. |
| 08. Combined analysis of ambiguity and forgetting | | | planned | Test whether ambiguity-aware training mitigates or worsens forgetting across all three transitions and model configurations. |
| 07. RL fine-tuning experiments | | | planned | If compute allows and SFT ambiguity training is stable, add an RL stage with rewards for correct tool use, retention, and clarification-seeking behaviour. RQ3. |
| 06. Ambiguity-aware SFT experiments | | | planned | Train models on the ambiguity dataset concurrently with sequential fine-tuning on B or C; evaluate clarification precision / recall. Compare against sequential SFT baselines. RQ1, RQ3. |
| 05. Baseline sequential SFT experiments | | | planned | Train on all three sequential transitions (A→B, B→C, A→C) without ambiguity-aware objectives and measure catastrophic forgetting (BWT, tool accuracy, JSON validity, semantic error breakdown). RQ1, RQ2. |
| 04. Training pipeline implementation | | | planned | Implement reusable code for SFT, LoRA fine-tuning, sequential finetuning, evaluation (tool accuracy, JSON validity, semantic errors, clarification precision/recall, BWT, FWT), and logging on RTX 3090 GPUs. |
| 03. Ambiguity dataset construction | | | planned | Generate ≥500 ambiguous examples using LLM-assisted generation and programmatic perturbations; annotate with clarification questions and labels; apply quality checks; create train/val/test splits (70/10/20). |
| 02. ToolBench datasets A, B, and C preparation | | | planned | Extract ToolBench Finance (A), Communication (B), and Travel (C) categories; verify pairwise disjointness of tool schemas; create train/val/test splits; format in OpenAI function-call format. |
| 01. Project specification creation | | | Done | Write a comprehensive project spec covering goals, hypotheses, selected models, three ToolBench datasets (A=Finance, B=Communication, C=Travel), three sequential transitions, ambiguity dataset construction, experimental setup, metrics, and hardware estimates. |
