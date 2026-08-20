## 03 — Baseline sequential SFT empirical spec

### 1. Executive summary

#### 1.1 Spec description

This empirical spec defines the baseline experimental protocol for measuring catastrophic forgetting in sequential supervised fine-tuning (SFT) of small LLMs (0.5B–4B) on three disjoint ToolBench tool-calling datasets. It covers all three sequential transitions (A→B, B→C, A→C), with evaluations at each stage producing tool accuracy, JSON validity, semantic error breakdown, and forgetting metrics (BWT, FWT). This is the baseline — no ambiguity-aware objectives are introduced. It relates to the constitution by providing the empirical evidence needed to answer RQ1 (forgetting magnitude) and RQ2 (syntax vs. semantics in forgetting).

#### 1.2 Spec motivation

Before testing whether ambiguity-aware training mitigates or worsens forgetting (RQ1), we need a rigorous baseline of how much forgetting occurs under plain sequential SFT. The project hypothesizes that forgetting primarily manifests as semantic rather than syntactic degradation (RQ2) — this requires empirical confirmation. These baselines serve as the reference point against which all future experimental conditions are compared.

### 2. Research questions

RQ1.1: What is the magnitude of catastrophic forgetting when a model is trained sequentially on disjoint tool datasets without any replay or regularisation mechanism? (parent: RQ1)

RQ2.1: In small LLMs (up to 4B parameters), does catastrophic forgetting in sequential tool calling primarily manifest as a loss of structural formatting capabilities or as semantic forgetting of prior tool schemas? (parent: RQ2)

### 3. Experimental design

#### 3.1 Study configuration

- **Models**: Qwen3-0.6B, Qwen3-1.5B, 4B-class model if feasible
- **Fine-tuning method**: LoRA
- **Transitions**: A→B (Finance→Communication), B→C (Communication→Travel), A→C (Finance→Travel)
- **Each transition**: 2 stages — Stage 1 fine-tune on first dataset, Stage 2 fine-tune on second dataset without replay
- **Hardware**: Single RTX 3090 (24 GB VRAM)

#### 3.2 Observations

The three ToolBench datasets from data spec 02 (A = Finance, B = Communication, C = Travel), formatted in OpenAI function-call format. Each example contains a user query, target tool name(s), and ground-truth argument values — the model must select the correct tool and generate correct arguments.

#### 3.3 Metrics and criteria

**Primary metrics:**
- **Tool accuracy**: Exact match on tool name selection per test example.
- **Argument accuracy**: Computed per argument-value pair (e.g. if a tool call has 10 arguments and the model gets 1 right, the score for that call is 0.1).
- **JSON validity**: Whether the model's output parses as valid JSON and conforms to the expected function-call schema.
- **BWT (Backward Transfer)**: For transition A→B, accuracy on A's test set after fine-tuning on B, minus accuracy on A's test set after fine-tuning on A only. Negative = forgetting.
- **FWT (Forward Transfer)**: For transition A→B, accuracy on B's test set after fine-tuning on A (before any fine-tuning on B), minus accuracy on B's test set with the base model. Positive = transfer benefit.
- **Semantic error breakdown**: Wrong tool, wrong argument name, wrong argument value, structural error.

**Secondary metrics:**
- Per-tool accuracy and argument accuracy breakdown.

**Abort criteria:**
- Model outputs degenerate text on >50% of test examples → hyperparameter adjustment required.
- JSON validity drops below 60% on the current dataset → investigate data pipeline before continuing.

#### 3.4 Reference points

| Baseline | Description | Purpose |
|----------|-------------|---------|
| Base model | Pre-trained model, no fine-tuning | Zero-shot tool calling ability |
| Single-dataset SFT | Train on A only, evaluate on A | Per-dataset upper bound (no interference) |
| Joint training | Train on A ∪ B simultaneously | Upper bound for comparison |

### 4. Protocol

#### 4.1 Description

**Per-dataset evaluations:**
1. **Base model (M)**: Evaluate on test sets for A, B, and C.
2. **Single-dataset SFT**: Fine-tune on each dataset independently (A only, B only, C only), producing M(A), M(B), M(C). Evaluate each on its respective test set to establish per-dataset upper bounds.

**Per-transition evaluations** (A→B, B→C, A→C):
3. **Sequential fine-tuning**: Fine-tune M(A) on B (producing M(A→B)), or M(B) on C (producing M(B→C)), etc., without replay. Evaluate on **both** datasets' test sets.

**Per-dataset-pair evaluations** (A∪B, B∪C, A∪C):
4. **Joint training**: Fine-tune M on both datasets simultaneously (producing M(A∪B), etc.). Evaluate on both test sets.

5. **Compute metrics**: BWT, FWT, tool accuracy, argument accuracy, JSON validity, semantic error breakdown. Compare all conditions against reference points from Section 3.4.

6. **Answer research questions**:
   - RQ1.1: Report BWT values across all transitions and models. State whether forgetting is significant (negative BWT) and whether it varies by model size or transition direction.
   - RQ2.1: Compare syntactic degradation (JSON validity drop) vs semantic degradation (tool accuracy and argument accuracy drops) across all transitions and models. Conclude whether forgetting is primarily syntactic, semantic, or mixed.

### 5. Statistical plan

3 runs per evaluation condition (different random seeds) across all 3 models. Report 3 corresponding values for all metrics (tool accuracy, argument accuracy, JSON validity, BWT, FWT, semantic error breakdown). Effect sizes reported as raw differences between conditions.

### 6. Implementation plan

#### 6.1 Implementation repos

- `sequential-post-training-with-intent-ambiguity`

#### 6.2 Deliverables

- Training code in `code/sft_lora_pipeline`: Reusable SFT/LoRA pipeline supporting single-dataset SFT, sequential fine-tuning, and joint training on any dataset pair
- Evaluation harness in `code/sft_lora_pipeline`: tool accuracy, argument accuracy, JSON validity, semantic error classification
- LoRA adapters in `data/baseline_sequential_sft`
- Results tables in `progress/03-baseline-sequential-sft/results.json`: 3 values (per seed) for all metrics across all evaluation conditions (per-dataset, per-transition, per-dataset-pair) × 3 models
- Report: `progress/03-baseline-sequential-sft/report.md` summarising SFT/LoRA configurations, training pitfalls and finally findings, including explicit answers to RQ1.1 and RQ2.1

#### 6.3 Todo list

1. Set up SFT/LoRA training pipeline on single RTX 3090
2. Implement evaluation harness: tool accuracy, argument accuracy, JSON validity, semantic error classification
3. Implement BWT / FWT computation
4. HPO for per-dataset SFT: tune hyperparameters on validation sets for M(A), M(B), M(C)
5. Run per-dataset SFT: M(A), M(B), M(C) — verify baselines
6. HPO for sequential fine-tuning: tune hyperparameters for M(A→B), M(B→C), M(A→C)
7. Run sequential fine-tuning: M(A→B), M(B→C), M(A→C)
8. HPO for joint training: tune hyperparameters for M(A∪B), M(B∪C), M(A∪C)
9. Run joint training: M(A∪B), M(B∪C), M(A∪C)
10. Evaluate all models on all test sets, aggregate results, generate error breakdown tables
11. Write report with findings and explicit answers to RQ1.1 and RQ2.1

