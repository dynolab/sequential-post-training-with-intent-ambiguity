# Spec — Baseline Sequential SFT Experiments

## 1. What to do

Design and implement the training pipeline for sequential supervised fine-tuning (SFT) on the three ToolBench tool-calling datasets (A=Finance, B=Communication, C=Travel). The pipeline must support all three sequential transitions (A→B, B→C, A→C), produce quantitative measurements of catastrophic forgetting after each transition, and break down errors into syntactic (JSON validity) vs. semantic (wrong tool, wrong arguments) categories. This is the **baseline** — no ambiguity-aware objectives are introduced at this stage.

## 2. Motivation

Before we can test whether ambiguity-aware training mitigates or worsens forgetting (RQ1), we need a rigorous baseline of how much forgetting occurs under plain sequential SFT. Additionally, the project hypothesizes that forgetting primarily manifests as semantic rather than syntactic degradation (RQ2) — this needs empirical confirmation. These baselines will serve as the reference point against which all future experimental conditions (ambiguity-aware SFT, RL fine-tuning) are compared.

## 3. Research questions

### 3.1. RQ2: Syntax vs. semantics in continual learning

**Question**: In small LLMs (up to 4B parameters), does catastrophic forgetting in sequential tool calling primarily manifest as a loss of structural formatting capabilities (e.g., generating valid JSON/function calls) or as semantic forgetting of prior tool schemas?

**Hypothesis**: Syntactic capabilities (JSON formatting, correct tool-call structure) are more robust to sequential fine-tuning than semantic ones (correct tool selection, correct argument values), because syntax is more heavily determined by the pretraining phase and is reinforced by every fine-tuning dataset, whereas tool schema knowledge is more brittle and specific to each training distribution.

**Primary metric**: JSON / schema validity rate (syntactic forgetting) compared against semantic error breakdown (wrong tool, wrong argument name, wrong argument value), per transition and per model.

### 3.2. RQ1 (partial): Measuring catastrophic forgetting

**Question**: What is the magnitude of catastrophic forgetting when a model is trained sequentially on disjoint tool datasets without any replay or regularisation mechanism?

**Hypothesis**: Sequential SFT on dataset B will cause significant degradation in tool accuracy on dataset A (negative BWT), with the degree of forgetting varying by model size and architecture.

**Primary metric**: Backward Transfer (BWT) per transition. Negative BWT = forgetting.

## 4. Baselines

| Baseline | Description | Purpose |
|----------|-------------|---------|
| Base model | Pre-trained / instruction-tuned model, no additional fine-tuning | Zero-shot tool calling ability |
| Single-dataset SFT | Train on A only, evaluate on A; train on B only, evaluate on B | Per-dataset upper bound (no interference) |
| Sequential SFT | Train on A → then B → evaluate on both | Forgetting lower bound (no replay) |
| Joint training upper bound | Train on A ∪ B simultaneously | Upper bound for comparison |

## 5. Models

| Model | HuggingFace ID | Parameters | Notes |
|-------|----------------|------------|-------|
| Qwen2.5-0.5B-Instruct | `Qwen/Qwen2.5-0.5B-Instruct` | ~0.5B | Smallest model; baseline for scale effects |
| Qwen3-0.6B | `Qwen/Qwen3-0.6B` | ~0.8B | Newer architecture; `enable_thinking=False` |
| Qwen2.5-1.5B-Instruct | `Qwen/Qwen2.5-1.5B-Instruct` | ~1.5B | Mid-scale; fits single 3090 with LoRA |
| Qwen3-1.5B | `Qwen/Qwen3-1.5B` | ~1.5B | Architecture comparison at same scale |
| TBD (4B-class) | TBD | ~4B | Largest model in budget; deferred pending compute availability |

All models will be fine-tuned using LoRA (rank 16, alpha 32) to fit within RTX 3090 VRAM constraints.

## 6. Datasets

The three ToolBench datasets prepared in Task 02:

| Dataset | Domain | Tools | Train | Val | Test |
|---------|--------|-------|-------|-----|------|
| A (Finance) | Finance APIs | 214 | 2,599 | 222 | 1,007 |
| B (Communication) | Communication APIs | 76 | 311 | 29 | 127 |
| C (Travel) | Travel APIs | 71 | 662 | 77 | 254 |

All formatted in OpenAI function-call format, with pairwise disjoint tool schemas.

Three sequential transitions are studied:
- **A→B**: Finance → Communication
- **B→C**: Communication → Travel
- **A→C**: Finance → Travel

## 7. Computational budget

Hardware: Single RTX 3090 (24 GB VRAM).

| Configuration | VRAM | Time per transition | Notes |
|---------------|------|--------------------|-------|
| 0.5B LoRA | ~3 GB | ~15 min | 5 epochs per stage |
| 0.6B LoRA | ~3 GB | ~15 min | 5 epochs per stage |
| 1.5B LoRA | ~6 GB | ~25 min | 5 epochs per stage |

Total estimate: 3 transitions × 4 models × 25 min ≈ 5 hours for all baseline runs (excluding evaluation time).

## 8. Evaluation protocol

### 8.1. Description

For each transition (A→B, B→C, A→C) and each model:

1. **Stage 1**: Fine-tune on the first dataset (A or B). Evaluate on that dataset to establish baseline accuracy.
2. **Stage 2**: Fine-tune on the second dataset (B or C) without replay. Evaluate on **both** datasets.
3. **Compute metrics**:
   - **Tool accuracy**: Exact match on tool name selection per test example.
   - **JSON validity**: Whether the model's output parses as valid JSON and conforms to the expected function-call schema.
   - **Semantic error breakdown**: Classify errors as:
     - *Wrong tool*: Correct JSON structure but incorrect tool name selected.
     - *Wrong argument name*: Correct tool but incorrect parameter key.
     - *Wrong argument value*: Correct tool and parameter key, but incorrect value.
     - *Structural error*: Output does not parse as valid JSON or lacks required fields.
   - **BWT**: R_{T_1, T_2} − R_{T_1, T_1} (accuracy on first dataset after second training minus accuracy after first training).
   - **FWT**: R_{T_2, T_1} − R_{T_2, base} (accuracy on second dataset after first training minus base model accuracy).

**Failure conditions (abort criteria)**:
- Model outputs degenerate text (e.g., repetitive tokens, empty responses) on >50% of test examples → hyperparameter adjustment required before proceeding.
- JSON validity drops below 60% on the **current** dataset (indicates training failure, not just forgetting) → investigate data pipeline before continuing.

### 8.2. Flowchart

```mermaid
flowchart TD
    A[Load base model] --> B[Fine-tune on Dataset 1]
    B --> C[Evaluate on Dataset 1 test set]
    C --> D[Record Stage 1 metrics]
    D --> E[Fine-tune on Dataset 2]
    E --> F[Evaluate on Dataset 1 test set]
    E --> G[Evaluate on Dataset 2 test set]
    F --> H[Compute BWT: acc_after - acc_before]
    G --> I[Record acquisition accuracy]
    H --> J[Classify errors: syntactic vs semantic]
    I --> J
    J --> K{Degenerate output?}
    K -->|Yes, >50%| L[ABORT: adjust hyperparams]
    K -->|No| M[JSON validity on current < 60%?]
    M -->|Yes| L
    M -->|No| N[Save results, proceed to next transition]
```

## 9. Minimum viable output

For this spec to be considered implemented, the exec task must produce:

1. **Training code**: Reusable SFT/LoRA pipeline supporting sequential fine-tuning on any two datasets.
2. **Results table**: Tool accuracy, JSON validity, BWT, and FWT for all 3 transitions × 4 models (12 runs total, minimum).
3. **Error breakdown report**: Semantic vs. syntactic error counts and percentages per transition per model.
4. **Report**: `03-baseline-sequential-sft_report.md` summarizing findings, including whether the syntax-vs-semantics hypothesis (RQ2) is supported.

## 10. Implementation plan

1. Set up training pipeline with SFT + LoRA on a single RTX 3090
2. Implement evaluation harness: tool accuracy, JSON validity, semantic error classification
3. Implement BWT / FWT computation
4. Run Stage 1 (single-dataset SFT) for all models and datasets — verify baselines
5. Run Stage 2 (sequential SFT) for all three transitions
6. Evaluate on both pre- and post-transition test sets
7. Aggregate results, generate error breakdown tables
8. Write report with findings and hypothesis assessment
