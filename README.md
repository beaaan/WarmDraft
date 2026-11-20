# WarmDraft-VN

CS114 Machine Learning final project (UIT), Hướng 1. Does an LLM-written starting point for a small bag-of-words classifier save labels? The plan is in [PLAN.md](PLAN.md); progress and current findings are in [docs/PROGRESS.md](docs/PROGRESS.md).

## Setup

```bash
uv sync                      # Python 3.12 venv with CUDA PyTorch (cu130), scikit-learn, ...
```

Grids run in worker processes. Each worker imports CUDA PyTorch, which reserves 1–2 GB of memory on Windows, so the default is 4 workers. Change it with `WARMDRAFT_WORKERS=2`. Run one heavy script at a time.

## Pipeline

| Step | Command | Output |
|---|---|---|
| Frozen splits (run once; committed) | `uv run python scripts/make_splits.py` | `data/splits/` |
| Data cards + VI SMS audit | `uv run python scripts/data_cards.py` | `reports/data_cards/` |
| Tune on English SMS Spam only (committed) | `uv run python scripts/tune.py` | `configs/frozen.json`, `reports/tuning/` |
| Classic baselines | `uv run python scripts/baselines.py` | `results/baselines.csv`, `reports/baselines.md` |
| Writer prompts | `uv run python scripts/render_prompts.py` | `writes/<dataset>/prompt.md` |
| Collect LLM writes (inside the omp session) | `bash scripts/collect_writes.sh WriteViSmsOpus1 ...` | `writes/<dataset>/<llm>_<k>.json` |
| Starting-point grid | `uv run python scripts/experiment.py --tag main` | `results/main.csv` |
| Longer training | `uv run python scripts/experiment.py --tag longtrain_x4 --train-mult 4 --arms random written --budgets 16 64 256 512 all --seeds 0 1 2 3 4` | `results/longtrain_x4.csv` |
| Summaries | `uv run python scripts/summarize.py <tag>` | `reports/<tag>.md` |
| Figure + analysis tables | `uv run python scripts/figures.py` | `reports/figures/learning_curves.png`, `reports/analysis.md` |

Raw dataset files download to `data/raw/` (git-ignored) at pinned Hugging Face revisions. Split files store IDs only, never text.

## Layout

- `src/warmdraft/`: text normalisation, data registry, vocabulary and features, label budgets, model and training loop, metrics, near-duplicate detection, and the writer (prompt, schema, parser, control arms).
- `scripts/`: one script per pipeline step.
- `writes/`: every LLM write, including rejected ones with the reason, plus the agent id of its transcript.
- `docs/annotation_guideline.md`: how to collect and label the fresh SMS set.
