## 01 — Project specification insight spec

### 1. Executive summary

#### 1.1 Spec description

This insight spec synthesises the project specification for sequential post-training of small LLMs under intent ambiguity. It maps the literature landscape across three intersecting areas — tool calling, catastrophic forgetting in sequential fine-tuning, and ambiguity-aware dialogue — and identifies how the constitution's research questions sit within existing knowledge. It relates to the constitution by providing the intellectual groundwork that justifies the knowledge gap (Section 3) and frames the RQs (Section 4) with evidence from prior work.

#### 1.2 Spec motivation

Tool calling, catastrophic forgetting, and ambiguity detection have each received attention independently, but their intersection is largely unmapped. Terminology varies across subfields (continual learning vs sequential fine-tuning, tool use vs function calling, ambiguity detection vs clarification-seeking), making it difficult to assess whether the claimed gap genuinely exists or has already been addressed under different names. This spec performs a structured mapping to establish the novelty of the project's research direction.

### 2. Research questions

RQ1.1: What does the literature say about catastrophic forgetting in sequential fine-tuning, specifically for structured outputs (tool calls, function formats)? (parent: RQ1)

RQ1.2: What work exists on ambiguity-aware or clarification-seeking behaviour in dialogue or tool-calling systems? (parent: RQ1)

RQ2.1: How is forgetting characterised in existing work — is it decomposed into syntactic vs semantic dimensions, or treated as a single accuracy metric? (parent: RQ2)

RQ3.1: Which training paradigms (SFT, SFT + auxiliary loss, RL, EWC, replay, adapters) have been studied for continual or sequential tool learning? (parent: RQ3)

### 3. Scope

**Included:**
- All LLM-related papers from 2023 onward (rapidly evolving field)
- Continual learning and catastrophic forgetting in neural networks (2020–present)
- Tool calling, function calling, and API-use in LLMs (2023–present)
- Ambiguity detection, clarification-seeking, and uncertainty-aware dialogue systems (2018–present)
- Sequential fine-tuning and parameter-efficient continual learning (LoRA, adapters, EWC)

**Excluded:**
- Pretraining-scale continual learning (this project focuses on post-training/SFT)
- Multi-agent tool use and planning (beyond the single-model scope)
- Non-LLM approaches to tool calling or ambiguity detection
- Papers without empirical results (pure opinion pieces, surveys without original data)

### 4. Search strategy

**Database:** arXiv (cs.CL, cs.LG, cs.AI).

**Keywords:** "catastrophic forgetting", "continual learning", "fine-tuning", "tool calling", "function calling", "tool use", "ambiguity", "clarification", "clarifying question", "sequential fine-tuning".

**Procedure:** Keyword search → relevance screening → backward/forward citation chasing on key papers → final inclusion/exclusion.

### 5. Analysis framework

**Extraction dimensions per paper:**
- Research area (tool calling, continual learning, ambiguity detection, other)
- Task type (structured output generation, classification, dialogue, retrieval)
- Model family and size
- Dataset used
- Training paradigm (SFT, RL, PEFT, EWC, replay, etc.)
- Forgetting metric (accuracy drop, BWT, FWT, other)
- Ambiguity/clarification metric (if applicable)
- Whether the paper addresses sequential tool learning
- Key findings relevant to our RQs
- Limitations acknowledged by authors

**Coding rules:** If a paper covers multiple areas, tag all applicable. If forgetting metrics are reported without BWT/FWT, note the available metric and classify as "partial". If results conflict with other papers, record both with full citations and note experimental differences.

**Format:** Structured table (spreadsheet or markdown) with one row per paper, columns matching the extraction dimensions.

### 6. Synthesis framework

**Organization:** Papers grouped by research area (tool calling, forgetting, ambiguity), then sub-grouped by whether they address sequential tool learning, ambiguity in tool contexts, or the intersection.

**Gap identification:** Count papers per intersection category. Flag categories with 0 papers (e.g. "ambiguity-aware sequential tool learning") as confirmed gaps. Flag categories with < 3 papers and no shared benchmark as underexplored.

**Contradiction resolution:** When papers disagree on the same claim (e.g. whether LoRA mitigates forgetting), record both with full citations, note hardware/dataset differences, and mark as "unresolved discrepancy".

**Narrative structure:** Current state by area → intersection analysis → confirmed gaps → how our project's RQs address these gaps.

### 7. Implementation plan

#### 7.1 Implementation repos

- `sequential-post-training-with-intent-ambiguity`

#### 7.2 Deliverables

- Extraction table mapping existing literature across tool calling, catastrophic forgetting, and ambiguity detection
- Annotated bibliography of key papers

#### 7.3 Todo list

1. Conduct literature review and create project specification
2. Write constitution spec document
3. Formalise this work as an insight spec
