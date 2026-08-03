## 02 — ToolBench datasets data spec

### 1. Executive summary

#### 1.1 Spec description

This data spec defines the three ToolBench-derived datasets (A = Finance, B = Communication, C = Travel) used as the sequential fine-tuning inputs for the project. Each dataset contains G1 (single-tool) queries extracted from ToolBench, formatted in OpenAI function-call format, with verified disjoint tool schemas across all three. It relates to the constitution by providing the foundational data required to study catastrophic forgetting in sequential tool-calling fine-tuning (RQ1, RQ2) and to train ambiguity-aware models (RQ3).

#### 1.2 Spec motivation

Existing tool-calling benchmarks either mix domains within a single dataset or do not provide clean domain boundaries suitable for studying sequential fine-tuning. ToolBench provides a large corpus of tool-use trajectories across distinct API collections, but the G1 queries needed to be extracted, cleaned, formatted, and verified for disjointness. This spec formalises the data preparation that was performed to create three non-overlapping datasets across Finance, Communication, and Travel domains.

### 2. Data specification

#### 2.1 Schema

Each example is stored as a JSON object in JSONL format, following the OpenAI function-call chat format:

```json
{
  "messages": [
    {"role": "user", "content": "<user_request>"},
    {"role": "assistant", "content": null, "tool_calls": [
      {
        "id": "call_abc123",
        "type": "function",
        "function": {
          "name": "<tool_name>",
          "arguments": "<json_string_of_args>"
        }
      }
    ]}
  ],
  "tools": [<list_of_tool_schemas>]
}
```

The `tools` field contains the full tool schema list available for that dataset. Arguments are serialized as JSON strings. Win=False traces (incomplete trajectories) should be saved separately as `rejected.jsonl` per dataset.

#### 2.2 Volume and scale

Target: ~500–5000 examples per dataset across three disjoint ToolBench categories (Finance, Communication, Travel). Expected tool count: ~50–200 per category. Split ratios: 70% train / 10% validation / 20% test, stratified by primary tool used.

#### 2.3 Sampling strategy

Data tier: G1 (single-tool queries) from ToolBench. G2 (intra-category multi-tool) and G3 (intra-collection multi-tool) excluded. Stratified splits by primary tool, ensuring each tool appears proportionally in all splits. Queries filtered by ToolBench collection name corresponding to Finance, Communication, and Travel domains.

### 3. Collection / generation protocol

ToolBench source data downloaded from [Google Drive](https://drive.google.com/drive/folders/1TysbSWYpP8EioFu9xPJtpbJZMLLmwAmL?usp=drive_link), specifically `instruction/G1_query.json` (queries) and `toolenv/tools/` (tool schemas). Queries filtered by ToolBench collection name matching Finance, Communication, and Travel domains. Each example transformed to OpenAI function-call chat format with full tool schema list included.

### 4. Quality criteria

- **Schema validity**: All tools have required fields (`name`, `description`, `parameters`)
- **JSON validity**: All `function.arguments` parse as valid JSON
- **Non-empty content**: All user messages and tool calls have content
- **Tool existence**: All called tools exist in the provided `tools` list
- **No data leakage**: No identical examples across train/val/test splits
- **Disjointness**: Pairwise tool schema intersections must be zero between all three datasets

### 5. Annotation / labeling plan (if applicable)

Not applicable. Labels (tool names, arguments, schemas) come directly from ToolBench source data. No manual annotation required.

### 6. Implementation plan

#### 6.1 Implementation repos

- `sequential-post-training-with-intent-ambiguity`

#### 6.2 Deliverables

- Three formatted datasets (A, B, C) with splits in `data/{A,B,C}/{train,val,test}.jsonl`
- Rejected traces saved as `data/{A,B,C}/rejected.jsonl`
- Dataset statistics and documentation in `data/README.md`

#### 6.3 Todo list

1. Download and extract ToolBench G1 data
2. Filter queries by collection (Finance, Communication, Travel)
3. Verify tool schema disjointness
4. Transform to OpenAI function-call format
5. Create stratified train/val/test splits
6. Run quality checks
7. Save datasets and documentation
