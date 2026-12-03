# Detecting Scientific Conflicts with Prompting (Assignment 1)

Engineering with Generative AI, WS 2026/27. This repo gives an LLM the abstracts of two papers that disagree,
asks it to identify the conflict, and compares its answer with my own gold labels.
The same repo and paper pairs will be reused for Assignment 2 (RAG) and Assignment 3 (agents).

## Paper pairs
| Pair | Paper A | Paper B | Gold conflict type |
|---|---|---|---|
| 1 Smartphone "brain drain" | Ward et al. 2017, [doi:10.1086/691462](https://doi.org/10.1086/691462) | Ruiz Pardo & Minda 2022, [doi:10.1016/j.actpsy.2022.103717](https://doi.org/10.1016/j.actpsy.2022.103717) | replication_failure |
| 2 Emergent abilities of LLMs | Wei et al. 2022, [arXiv:2206.07682](https://arxiv.org/abs/2206.07682) | Schaeffer et al. 2023, [arXiv:2304.15004](https://arxiv.org/abs/2304.15004) | methodological_disagreement |
| 3 AI explanations in decisions | Lai & Tan 2019, [arXiv:1811.07901](https://arxiv.org/abs/1811.07901) | Bansal et al. 2021, [arXiv:2006.14779](https://arxiv.org/abs/2006.14779) | definition_scope_mismatch |

## Structure
```
data/          model input: title, year and abstract of Paper A and Paper B for each pair
gold_labels/   my reference answers (one JSON per pair, written before running any model)
prompts/       zero_shot.txt and few_shot.txt (prompt templates)
src/llm.py     calls the LLM (Gemini by default; OpenAI/Anthropic/Ollama also supported)
src/run.py     runs every strategy on every pair -> outputs/<pair>__<strategy>.json
src/evaluate.py compares outputs with gold labels -> results/
outputs/       model outputs (JSON)
results/       results.csv, results_table.md, manual_scores.csv
papers/        full-text PDFs (needed for Assignment 2)
```

## Prompting strategies
1. **zero_shot**: task description, the two abstracts clearly marked as Paper A / Paper B, and the required JSON keys.
2. **few_shot**: adds a role, definitions of every conflict type, two worked examples taken from my own paper pairs, and a short checklist (same population? direct replication? direction vs. size vs. method?). The examples are chosen **leave-one-out**: when the model analyses pair 1, the examples are pairs 2 and 3 (with their gold labels), and so on. This way the model never sees the answer to the pair it is tested on. The exact prompt sent for every run is saved in `outputs/prompts_used/`.

The paper texts are identical across strategies, so only the prompt changes. Temperature is 0 and the API is asked for JSON output.

## How to run
```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export GEMINI_API_KEY="your-key"     # Windows PowerShell: $env:GEMINI_API_KEY="your-key"
python src/run.py                    # writes 6 files to outputs/
python src/evaluate.py               # creates results/manual_scores.csv and the results table
```
Then open `results/manual_scores.csv`, fill in `claim_correct` (yes / partly / no) and `explanation_score` (1-5) for each row,
and run `python src/evaluate.py` again to get the final table in `results/results_table.md`.

Optional settings: `LLM_MODEL` (default `gemini-3.5-flash-lite`), `LLM_PROVIDER` (`gemini`, `openai`, `anthropic`, `ollama`, or `mock` for an offline test).

## AI tool use
Claude (Anthropic) was used to help select paper pairs, draft the gold labels (which I checked against the papers), and write the code.
