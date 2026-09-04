## Sequential post-training with intent ambiguity — constitution spec

### 1. Executive summary

#### 1.1 Research topic

Sequential fine-tuning of small language models for tool calling under intent ambiguity.

#### 1.2 Abstract

This project investigates sequential fine-tuning of small language models (up to 4B parameters) for tool calling, where a model is first trained on one set of tools (dataset A) and later on another (dataset B) without retaining access to A's training data — a common real-world constraint due to privacy, storage, or organisational silos. We study catastrophic forgetting in this setting and simultaneously train models to resolve ambiguous user intents by asking clarifying questions rather than guessing. The goal is to balance retaining prior tool knowledge while enabling safe, ambiguity-aware behaviour in realistic sequential update scenarios.

#### 1.3 Motivation

Sequential fine-tuning occurs routinely in organisational pipelines, on-device privacy regimes, and continuous learning systems, yet almost all tool-calling research assumes a single, static dataset. A model that forgets old tools and guesses on ambiguous queries will silently fail or take wrong actions. Teaching it to ask clarifying questions is a lightweight safety mechanism. These two problems — catastrophic forgetting in sequential tool calling and ambiguity-aware behaviour — have been studied separately, but their interaction has not: does training a model to seek clarification mitigate or exacerbate forgetting of previously learned tools?

### 2. Research object

#### 2.1 Object layer

Computer program

#### 2.2 Description

A small LLM (up to 4B parameters) fine-tuned for structured tool calling — generating valid function/JSON calls from user requests — with an added capability to detect underspecified user intents and produce clarifying questions instead of premature tool calls. The upper-layer object is the broader tool-calling AI agent system this program operates within. The lower-layer object is the transformer neural network (weights, attention mechanisms, token embeddings) that implements the program.

#### 2.3 Assumptions / Restrictions

- Models are limited to ≤4B parameters (fits single RTX 3090 with LoRA or gradient checkpointing).
- Tool schemas follow the OpenAI function-call format.
- Sequential fine-tuning occurs in two-stage transitions between disjoint tool datasets with no replay or rehearsal of prior training data.
- Ambiguity is operationalised as: (a) missing required arguments, (b) multiple plausible tools, or (c) no semantically close tool in the schema.
- The model has no access to external knowledge bases or retrieval — all tool knowledge must be encoded in weights.
- RL fine-tuning is conditional on compute availability and SFT stability.
- Multi-turn dialogue, persistent memory, and agentic planning are excluded.

### 3. Knowledge gap

Tool calling has been extensively studied in static settings — where a model is trained once on a fixed dataset of tools and evaluated on the same distribution. Continual learning and catastrophic forgetting are well-characterised for general NLP tasks. Ambiguity detection and clarification-seeking behaviour have also received attention in dialogue systems.

What is missing is the intersection of these three areas. No prior work has examined whether ambiguity-aware training affects catastrophic forgetting during sequential tool-calling fine-tuning. Existing continual learning research focuses on classification or generation tasks, not structured API/function-call outputs. Existing tool-calling research assumes static datasets. Existing ambiguity research does not study its interaction with sequential parameter updates.

The specific gaps are: (1) whether teaching a model to ask clarifying questions introduces interference or regularisation during sequential fine-tuning on disjoint tool schemas, (2) whether catastrophic forgetting in structured tool calling manifests primarily as syntactic degradation (invalid JSON/call format) or semantic degradation (wrong tool, wrong arguments), and (3) which training objectives — targeted SFT, SFT with auxiliary clarification loss, or RL — best balance retention of prior tool knowledge with safe handling of underspecified requests.

### 4. Research questions

RQ1: Does training a model to actively seek clarification for ambiguous intents mitigate or exacerbate catastrophic forgetting of previously learned tools during sequential fine-tuning?

RQ2: In small LLMs (up to 4B parameters), does catastrophic forgetting in sequential tool calling primarily manifest as a loss of structural formatting capabilities (e.g. generating valid JSON/function calls) or as semantic forgetting of prior tool schemas?

RQ3: Which training paradigms (targeted SFT, SFT with auxiliary clarification loss, or RL) best balance the retention of historical tool knowledge with the safe handling of underspecified user requests?

### 5. Research value

Sequential fine-tuning under privacy and storage constraints is an underexplored regime for tool-calling models, yet it is the most realistic deployment scenario. The interaction between ambiguity-aware training and catastrophic forgetting has never been studied — this project is the first to ask whether clarification-seeking behaviour regularises or interferes with tool schema retention.

The barriers are both empirical and computational. Empirically, constructing a high-quality ambiguity dataset that maps cleanly onto existing tool schemas requires careful annotation and validation. Computationally, studying forgetting across three transitions, multiple model sizes, and multiple training paradigms requires systematic experimentation that no prior work has attempted for structured tool outputs. The results will determine whether ambiguity-aware training is compatible with continual tool learning or fundamentally at odds with it — a question with direct implications for deploying safe, updateable tool-calling systems.

### 6. Study type

Representation — building fine-tuned LLM representations that preserve both tool-calling capabilities across sequential updates and ambiguity-aware clarification behaviour, with empirical characterization of their forgetting and clarification properties to validate that the representation preserves the intended object properties.

### 7. Resources & constraints

**Compute:** One RTX 3090 GPU (24 GB VRAM). All model configurations (0.5B–4B, LoRA and full fine-tune) fit on a single GPU.

**Software:** Python, Hugging Face Transformers, LoRA/PEFT, Hydra for configuration, DVC for data versioning.

### 8. Validation philosophy

Results are validated through controlled experimentation with statistically meaningful comparisons. A result is considered valid if: (1) forgetting/acquisition metrics are measured consistently across all three transitions (A→B, B→C, A→C) and multiple model scales, (2) ambiguity clarification precision and recall are evaluated on a held-out test set with both ambiguous and unambiguous examples, (3) differences between conditions (baseline vs ambiguity-aware) are reported with effect sizes and not single-run point estimates. Syntactic vs semantic error decomposition must be performed manually or with a verified parser, not relying on the model's own self-evaluation.

### 9. Roadmap

#### 9.1 Milestones

| ID | Name | Expected result | Time index | Strong scaling efficiency |
|----|------|-----------------|------------|---------------------------|
| M1 | Data preparation and baseline SFT | Semantically different tool datasets A, B, C with verified disjoint schemas; baseline sequential SFT pipeline; forgetting measured across all three transitions (A→B, B→C, A→C) | T+2 | 0.90 |
| M2 | Ambiguity dataset and ambiguity-aware SFT | ≥500-example ambiguity dataset with quality-checked labels; ambiguity-aware SFT experiments; clarification precision/recall and forgetting metrics compared against M1 baseline | T+4 | 0.85 |
| M3 | Combined analysis, RL exploration, and ablations | Joint analysis of ambiguity × forgetting across all transitions; RL experiments (if compute permits); ablations on model size, task order, and training mix; final report and cleaned code | T+8 | 0.80 |

#### 9.2 Long-term vision

This project is a preliminary step before diving into LLM continual learning where our goal is to characterize LLM stability and plasticity with respect to known continual learning methods (EWC, replay buffers, modular adapters) and then propose our own way towards continual learning. Tool-calling tasks are simple, verifiable but representative examples of user-LLM interactions so it looks reasonable to continue working with this kind of tasks. Perhaps, we can extend them to multi-step tool-calling chains if it does not hurt the clarity of our experiments. User request ambiguity is also an important factor which will be preserved in future experiments because it gives access to internal model ability to express uncertainty in its own knowledge or understanding. At first, this uncertainty will mostly come from user's ambiguity but later, down the fine-tuning procedure, it may come from model's ambiguity due to forgetting.

