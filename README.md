# WarmDraft: Weight-Space Programming as Initialization for Supervised Text Classification

CS114 Machine Learning final project (UIT), Hướng 1. An LLM drafts the classifier: it writes the first-layer weights of a small bag-of-words network and labels a first pool of texts, and normal supervised training does the rest. We measure how many human labels and how much money that saves, and how it changes training. The plan is in [PLAN.md](PLAN.md); progress and current findings are in [docs/PROGRESS.md](docs/PROGRESS.md). Every rule is pre-registered in [docs/PREREG.md](docs/PREREG.md), and the independent pre-report audit is in [docs/REVIEW.md](docs/REVIEW.md).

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
| Co-primary PR-AUC & VI SMS recall@5%FPR | `uv run python scripts/secondary_metrics.py` | `reports/secondary_metrics.md` |
| LLM pool labels + direct batches (inside the omp session) | `uv run python scripts/llm_batches.py make [dataset ...]`, then `bash scripts/collect_llm_batches.sh LabelViOcd1OpusS ...` | `llm/<dataset>/` |
| LLM token costs from the session logs | `uv run python scripts/llm_costs.py <session dir>` | `results/llm_costs.csv` |
| Dense cost grid (strategies A/B/C/B+C/S) | `uv run python scripts/experiment.py --tag dense_ext --datasets vsfc_topic ... --arms random written pseudo written_pseudo select --budgets 0 8 12 18 27 40 60 90 135 200 300 450 675 1024 all` | `results/dense*.csv` |
| Cost comparison + headline | `uv run python scripts/economics.py [--no-figs]` | `reports/economics.md`, `reports/figures/{cost_curves,headline_cost}.png` |
| Training dynamics (loss + checkpointed F1) | `uv run python scripts/experiment.py --tag dynamics --arms random written --budgets 16 64 256 all --trace`, then `uv run python scripts/dynamics.py` | `results/dynamics*.csv`, `reports/dynamics.md` |
| Five harder datasets: P1/P2 + curves | `uv run python scripts/experiment.py --tag main_ext --datasets vsfc_topic vsmec vihsd banking77 dbpedia14`, then `uv run python scripts/extension.py` | `results/main_ext.csv`, `reports/extension.md` |
| 4× robustness check (new datasets) | `uv run python scripts/longtrain_ext.py` | `reports/longtrain_ext.md` |
| Part 3: prospective tests T1–T8 from outside reviewers | `bash scripts/p3_queue.sh`, `uv run python scripts/keyword_probe.py`, then `uv run python scripts/prospective.py [--skip-proba]` | `results/p3_*.csv`, `reports/prospective.md` |
| Few-shot encoders (T9; GPU, one job) | `uv run python scripts/encoders.py`, then `uv run python scripts/prospective.py` | `results/encoders.csv`, `reports/prospective.md` |
| Written model + encoder hybrids (T10; GPU, one job) | `uv run python scripts/hybrid.py`, then `uv run python scripts/prospective.py` | `results/hybrid.csv`, `reports/prospective.md` |
| BERT distilled from the written model (T11; GPU, one job, after `hybrid.py`) | `uv run python scripts/distill.py`, then `uv run python scripts/prospective.py` | `results/distill.csv`, `reports/prospective.md` |
| Shuffled-teacher control (T12; GPU, one job) | `uv run python scripts/distill.py --shuffled`, then `uv run python scripts/prospective.py` | `results/distill_shuffled.csv` |
| LLM-written keyword rules (T13) | `uv run python scripts/keyword_rules.py render`; agents reply; `bash scripts/collect_keywords.sh Kw…`; `uv run python scripts/keyword_rules.py score` | `keywords/`, `results/keyword_rules.csv` |
| Error analysis (descriptive; needs git-ignored `runs/proba/`) | `cd scripts && uv run python error_analysis.py` | `reports/error_analysis.md` |
| Part 4 CPU bundle (T5c, T13-diag, T14, T15-BoW, T16, Rule S2) | `uv run python scripts/p4_cpu_bundle.py` | `results/p4_{t13_diag,vihsd_clean,tfidf_reg,prior_reg,rule_s2,vi_robust_bow}.csv` |
| Part 4 GPU follow-ups (one job at a time: T11-B77, T12b MLM, T10b-R0, T11-ext + VI robust/seg) | `uv run python scripts/p4_b77_fix.py`, `p4_mlm.py`, `p4_residual_r0.py`, `p4_t11_ext.py` | `results/p4_{b77_fix,mlm,residual_r0,t11_ext,vi_robust_gpu,phobert_seg}.csv` |
| Part 4 report + figures | `uv run python scripts/p4_report.py` | `reports/part4.md`, `reports/figures/p4_*.png` |
| Part 5 Gemini 4 Neon writes (27 drafts across 9 tasks) | `uv run python scripts/collect_p5_writes.py` | `writes_p5/<dataset>/neon_{1..3}.json` |
| Part 5 CPU evaluation (81 drafts + linear collapse + VI bigram aliasing) | `uv run python scripts/p5_cpu_eval.py` | `results/p5_cpu_eval.csv` |
| Part 5 zero-shot `multilingual-e5-base` baseline | `uv run python scripts/p5_zeroshot_embed.py` | `results/p5_zeroshot_embed.csv` |
| Part 5 single-GPU distillation (3-family, 9-set Neon A100, leak-free VI SMS T4) | `uv run python scripts/p5_distill_3fam.py`, `scripts/run_colab_t22_t23.py`, `scripts/p5_vi_sms_leakfree_distill.py` | `results/p5_distill_{3fam,neon_9set}.csv`, `results/p5_vi_sms_leakfree_distill.csv` |
| Paper & slide figures (all 18 PDF/SVG plots) | `uv run python report/make_figures.py` | `report/figures/*.pdf`, `report/figures/*.svg` |
| Demo | `uv run python app/demo.py` (Gradio, http://127.0.0.1:7860) | – |

Raw dataset files download to `data/raw/` (git-ignored) at pinned Hugging Face revisions. Split files store IDs only, never text. Heavy caches (`runs/proba/`, `runs/cache/`) remain git-ignored while sanitized execution/billing logs and provenance notes are tracked in `runs/` (see `runs/PROVENANCE.md`). On a fresh clone, run `uv run python scripts/prospective.py --skip-proba` to reproduce T1–T7 and T9–T13 from the committed CSVs alone.

## Layout

- `src/warmdraft/`: text normalisation, data registry, vocabulary and features, label budgets, model and training loop, metrics, near-duplicate detection, and the writer (prompt, schema, parser, control arms).
- `scripts/`: one script per pipeline step (Parts 1–5).
- `writes/`, `writes_p5/`: all 81 accepted LLM drafts (plus 4 rejected drafts with reasons).
- `results/`: experiment CSVs for Parts 1–5.
- `runs/`: sanitized execution logs, OMP billing logs (`runs/omp_billing/`), Neon replies (`runs/replies/`), and `runs/PROVENANCE.md`.
- `report/`: IEEE paper (`main.tex`/`main.pdf`), Beamer deck (`slides.tex`/`slides.pdf`), CSV-driven figure generator (`make_figures.py`), and Overleaf bundles.
- `app/demo.py`: offline Gradio auditing and weight-editing demo.
- `docs/annotation_guideline.md`: how to collect and label the fresh SMS set.
