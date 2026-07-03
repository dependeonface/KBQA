# ARI-KBQA

**Generating then Refining for Reliable Knowledge Base Question Answering**

Code for the ACL 2026 paper: [Generating then Refining for Reliable Knowledge Base Question Answering](https://aclanthology.org/2026.acl-long.1479/)

ARI-KBQA (Action-Reflection-Integrated KBQA) is a generate-verify-refine framework for reliable logical form generation on knowledge base question answering.

## Overview

The pipeline has two stages:

1. **Prediction** — An action generator produces hop-by-hop logical forms; a reflection verifier corrects non-executable LFs via KB interaction.
2. **Evaluation** — Execute predicted LFs on Freebase, attach golden answers, and compute F1 / Hit@1.

```
Question → [Actor LLM] → LF candidates → [KB filter] → [Reflect LLM] → Final LF
                                                                              ↓
Golden answers ← [Evaluate] ← refined_answers ← [Process] ← searched_answers ← [Execute LF on Freebase]
```

## Repository Structure

```
ARI-KBQA/
├── configs/           # Prediction configs for CWQ and WQSP
├── predict/           # Logical form generation
├── evaluate/          # LF execution and answer evaluation
├── ari_kbqa/          # Core Python package
├── data/              # Test data and ontology files
├── models/            # Place model checkpoints here (not included)
├── lib/               # Place virtodbc.so here for Freebase ODBC
└── outputs/           # Generated results
```

## Prerequisites

### 1. Freebase (Virtuoso)

A local Freebase Virtuoso instance is required for KB interaction during prediction and evaluation.

- SPARQL endpoint: `http://localhost:8890/sparql`
- ODBC port: `13001` (configurable in `ari_kbqa/utils/config_.py`)
- Place the Virtuoso ODBC driver at `lib/virtodbc.so`

### 2. Model Checkpoints

Download and place models under `models/`:

| Model | Purpose | Suggested Path |
|-------|---------|----------------|
| Qwen2.5-7B-Instruct | Actor (base) | `models/Qwen2.5-7B-Instruct` |
| llama-2-7b-chat-hf | Reflect (base) | `models/llama-2-7b-chat-hf` |
| DPR question encoder | Relation retrieval | `models/dpr-question_encoder-single-nq-base` |
| CWQ actor LoRA | CWQ prediction | `models/checkpoints/CWQ/qwen_meta` |
| CWQ reflect LoRA | CWQ reflection | `models/checkpoints/CWQ/llama2-7b-epoch5` |
| WQSP actor LoRA | WQSP prediction | `models/checkpoints/WQSP/Qwen-meta` |
| WQSP reflect LoRA | WQSP reflection | `models/checkpoints/WQSP/llama2-7b-epoch100` |

Update paths in `configs/predict_cwq.yaml` and `configs/predict_wqsp.yaml` if your layout differs.

DPR encoder HuggingFace ID: `facebook/dpr-question_encoder-single-nq-base`

## Installation

```bash
cd ARI-KBQA
pip install -r requirements.txt
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

## Prediction

Generate logical forms on CWQ or WQSP test sets:

```bash
# CWQ
bash predict/run_cwq.sh

# WQSP
bash predict/run_wqsp.sh

# Or with custom config
python predict/predict.py --config configs/predict_cwq.yaml
```

Output: JSONL file under `outputs/generated_logical_form/`.

## Evaluation

Three-step pipeline to execute LFs and compute metrics:

```bash
# Full pipeline
bash evaluate/run_eval.sh cwq outputs/generated_logical_form/CWQ_meta_beam83_qwen_top40_reflect_prob.json
bash evaluate/run_eval.sh wqsp outputs/generated_logical_form/WQSP_meta_beam83_qwen_top40_reflect_prob.json

# Or step by step
python evaluate/execute_lf.py \
  --dataset cwq \
  --input outputs/generated_logical_form/CWQ_meta_beam83_qwen_top40_reflect_prob.json \
  --output outputs/searched_results/CWQ_meta_beam83_qwen_top40_reflect_prob.json

python evaluate/process_results.py \
  --dataset cwq \
  --input outputs/searched_results/CWQ_meta_beam83_qwen_top40_reflect_prob.json \
  --output outputs/evaluated_results/CWQ_meta_beam83_qwen_top40_reflect_prob.json

python evaluate/evaluate.py \
  --input outputs/evaluated_results/CWQ_meta_beam83_qwen_top40_reflect_prob.json
```

Metrics reported: macro Precision, Recall, F1, Hit@1, and non-executable rate.

## Data Files

Included test data (~20 MB):

- `data/CWQ/test_data_entries.json` — CWQ test prompts
- `data/CWQ/CWQ_test_extracted.json` — CWQ entity maps and gold answers
- `data/WQSP/test_data_entries.json` — WQSP test prompts
- `data/WQSP/WQSP_test_extracted.json` — WQSP entity maps and gold answers
- `data/shared/namedict.json` — Freebase entity ID to name mapping
- `data/ontology/` — Freebase ontology files for LF parsing

## Citation

```bibtex
@inproceedings{gao-etal-2026-generating,
  title     = {Generating then Refining for Reliable Knowledge Base Question Answering},
  author    = {Jianqi Gao and Hang Yu and Jian Cao and Ranran Bu and Jinghua Tang and Nengjun Zhu and Yonggang Zhang},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2026},
  pages     = {32070--32087},
  url       = {https://aclanthology.org/2026.acl-long.1479/}
}
```

## License

Please refer to the paper authors for licensing details.
