# Handoff: review of WarmDraft-VN (CS114 final project)

You are taking over a **review** of a finished research project. Your job is to find what is wrong, overstated or unreproducible before the team writes the report (deadline **3 Dec 2026**). Do not rerun expensive grids unless a check needs it. Do not edit results or the pre-registration to make things look better.

## 1. What the project is

**WarmDraft** tests whether weights written by an LLM make a better starting point for supervised text classification than random weights.

- **Pipeline:**
  - The LLM (Claude Opus 5.5 or GPT-6.2-Astra) gets the task description, the class names and a 2,000-term vocabulary. It writes the first layer (and output layer) of a small bag-of-words MLP as JSON. It never sees labelled examples.
  - The MLP is then trained normally (Adam, cross-entropy) on 0–all labels.
  - The result is compared with a random start, TF-IDF + LR/NB, the LLM labelling or classifying directly, fine-tuned DistilBERT/PhoBERT, and LLM-written keyword rules.
- **Original brief:** `C:/Users/bean/Downloads/English.md`. It sets four research questions: RQ1 accuracy, RQ2 label savings, RQ3 cause (the shuffled control), RQ4 memorisation. The brief only covers English. The project grew to 9 evaluation datasets:
  - Vietnamese: VI SMS (3 splits: official / dedup_grouped / heldout_batch), UIT-ViOCD, UIT-VSFC topic, UIT-VSMEC, UIT-ViHSD.
  - English: SST-2, AG News, Banking77, DBpedia-14.
  - English SMS is used for tuning only.
- **Course setup:** CS114 Machine Learning, UIT, Hướng 1 (own model plus an application), group of 3.

## 2. Current story and verdicts

The best summaries are `docs/PROGRESS.md` (results, with caveats) and `reports/prospective.md` (every part-3 verdict with CIs).

The story we plan to report:

1. **Labels:** the written start saves labels when they are scarce.
   - At 8 labels it beats random on all 11 panels: +0.08 (VI SMS) to +0.73 (DBpedia).
   - The gain grows with the number of classes (ρ = 0.91).
2. **Cause:** the gain is word knowledge.
   - The shuffled-words control loses the gain, and the signs-only start keeps it.
   - It beats a class-name start (T2) and LLM keyword rules (T13).
   - At zero labels, though, it behaves like a weighted keyword list (T6 failed).
3. **Against BERT:** pretrained encoders win from about 64 labels (T9 failed). Combining outputs does not beat both (T10 failed). Distilling the written model into BERT does (T11 passed), and the gain needs the written knowledge (T12 passed).

The verdicts by phase:

| Phase | Where registered | Verdicts |
|---|---|---|
| Cost-matched comparison (strategies A/B/C/B+C/S/D) | `docs/PREREG.md` part 1 | see `reports/economics.md` |
| Extension predictions P1a, P1b, P2, P3, P4 | PREREG "Extension" | P1a ✅, P1b ✅, P2 ✅, P3 ⚠️ 4 of 11, P4 ❌ 3 of 5 |
| Part 3: T1–T8 (proposed by two outside LLM reviewers) | PREREG "Part 3" | T1 ✅, T2 ✅, T3 ✅ (5 of 8, minimum), T4 ✅, T4b ✅, T5 ✅, T5b ✅, T6 ❌, T7 ✅, T8 ❌ |
| T9–T13 (team) | PREREG T9…T13 sections | T9 ❌, T10a/b/c ❌, T11a/b/c ✅ (T11b at 64 and T11c exactly at threshold), T12 ✅, T13 ✅ |

Part 3 in total: 19 verdicts, 13 passed and 6 failed.

## 3. Repository map (`E:/CS114_Proj`)

| Path | What it is |
|---|---|
| `src/warmdraft/data.py` | Dataset specs (pinned Hugging Face revisions, class descriptions given to the LLM), loaders, `EVAL_DATASETS` |
| `src/warmdraft/text.py`, `features.py` | Normalisation (placeholders `<url>`, `<num>`, …), tokens, uni+bigram vocabulary (2,000 terms, fitted on unlabelled train text), binary BoW |
| `src/warmdraft/model.py` | `BowMLP`, `train` (full batch when n ≤ 256), `TrainConfig`, `predict_proba` |
| `src/warmdraft/runner.py` | `prepare` (cached features), `labelled` (nested label samples per seed), classic baselines, `frozen()` config |
| `src/warmdraft/writer/` | Prompt templates, JSON schemas, `parse`, `build_model`, the control arms (`shuffled`, `sign_only`, `name_init`) |
| `src/warmdraft/keywords.py` | T13 keyword-rule prompt, parser and classifier |
| `src/warmdraft/metrics.py`, `dedup.py`, `budgets.py` | Metrics; near-duplicate detection; label budgets |
| `configs/frozen.json` | Hyperparameters tuned once on English SMS, then frozen |
| `data/splits/` | Split files (IDs only). `data/raw/` is git-ignored |
| `writes/<dataset>/` | `prompt.md` plus every LLM weight write, accepted and rejected (`status`, `reason`, agent id) |
| `keywords/<dataset>/` | T13 keyword prompts and replies, in the same format |
| `llm/<dataset>/` | LLM labelling-pool and direct-classification replies (cost-matched comparison) |
| `scripts/experiment.py` | Main BoW grid runner. Arms: random, written, shuffled, sign_only, frozen_head, pseudo, written_pseudo, select, name_init, support_only |
| `scripts/baselines.py`, `tune.py` | Classic baselines; the one-off tuning |
| `scripts/encoders.py` | T9: DistilBERT (EN) / PhoBERT-base-v2 (VI, `pyvi` segmentation), fixed recipe; holds the shared `finetune` |
| `scripts/hybrid.py` | T10: W, E, fusion F, residual R |
| `scripts/distill.py` | T11 distillation; `--shuffled` gives the T12 control |
| `scripts/keyword_rules.py`, `collect_keywords.sh` | T13 |
| `scripts/prospective.py` | Scores T1–T13 exactly as registered → `reports/prospective.md` (seconds, CPU) |
| `scripts/summarize.py`, `extension.py`, `economics.py`, `dynamics.py`, `figures.py`, `keyword_probe.py` | Earlier reports and figures |
| `scripts/error_analysis.py` | Descriptive error analysis → `reports/error_analysis.md` |
| `app/demo.py` | Gradio demo (prediction plus the written units that fired) |
| `results/*.csv` | Every run, one row each. Committed |
| `runs/` | Logs and saved test probabilities (`runs/proba/{hybrid,distill,distill_shuffled,p3_ens*}`). **Git-ignored** |
| `docs/PREREG.md` | All pre-registrations plus change logs (what was decided when, and every deviation) |
| `docs/PROGRESS.md` | Results narrative, caveats, open items |
| `docs/email_lecturer.md` | Unsent draft to the lecturer |
| `README.md` | Pipeline table: the command for every step and its output |

## 4. Environment and constraints

- **Hardware:** Windows, RTX 3060 Laptop (6 GB, about 2.3 GB taken by other processes).
  - Use Python 3.12 via `uv`: `uv run python …`.
  - Run **one heavy job at a time**, and at most 4 CPU workers (`WARMDRAFT_WORKERS`). More causes `WinError 1455` (paging file).
- **GPU grid times:**

  | Grid | Time |
  |---|---|
  | encoders (T9) | 1.1 h |
  | hybrid (T10) | 2.7 h |
  | distill (T11) | 4.6 h |
  | distill `--shuffled` (T12) | 1.6 h |

- **Cheap checks:**
  - `uv run python scripts/prospective.py` regenerates every part-3 verdict from the CSVs in about 20 s.
  - `scripts/error_analysis.py` runs in about 20 s. It needs `runs/proba/`, which exists only on this machine.
- **Commits:** commits so far are `49aae5a` … `7477674` on `master`. Commit only your own changes.

## 5. What to review (priority order)

1. **Pre-registration integrity.** The rules in `docs/PREREG.md` were written before each run inside the working session, but they were **committed together with the results**. Git history therefore does not prove the order; only the session transcripts do. Also check:
   - Does `scripts/prospective.py` implement each registered rule exactly? Thresholds, budgets, seeds, pairing, CI type.
   - Are the post-hoc items labelled as such? Known ones:
     - the T90 target rule;
     - the T1 cost ratios in `economics.md`;
     - the fusion-gap correlation and fusion-average numbers in PROGRESS;
     - the whole error analysis.
   - The main RQ1/RQ3 grid (`results/main.csv`) predates the PREREG file; its plan was `PLAN.md`. Say whether the report should present RQ1/RQ3 as confirmatory.
   - T10–T13 were designed by the same team after seeing T9. Are any thresholds suspiciously convenient?
2. **Statistics.**
   - CIs are percentile bootstraps over 5–10 seeds (`summarize.boot_ci`, 5,000 resamples). With so few seeds they may be too narrow.
   - There is no multiple-comparison correction except T4b's R1 rule.
   - Seeds resample label samples, not test sets, so test-set sampling error is ignored.
   - Several verdicts pass exactly at threshold: T3, T11b at 64, T11c.
3. **Leakage and fairness.**
   - The vocabulary is fitted on unlabelled train text and shown to the LLM. Confirm no test text or labels reach the prompt (`writer.render_prompt`, `data.vocab_pool`).
   - VI SMS official has train/test duplicates (7.9% verbatim). ViOCD has 7.7%.
   - The LLMs may know the famous benchmarks (RQ4).
   - The baselines were tuned only on English SMS; check that the "favours the baseline" claim holds.
   - Encoders use one untuned recipe, with a 200-step floor added to favour them. Banking77 BERT at 0.03–0.33 looks under-trained.
4. **Code correctness hot spots.**
   - `runner.labelled` / nested sampling: is the same sample shared across arms and models?
   - Row alignment between `split.train/test` texts and `prep.X_*` / `y_*` in `encoders.py`, `hybrid.py`, `distill.py`, `keyword_rules.py`.
   - `writer.shuffled`: the frequency-binned permutation.
   - `hybrid.py` R: the zero-initialised head (`classifier` for DistilBERT, `classifier.out_proj` for RoBERTa/PhoBERT).
   - `encoders.finetune` with soft targets (float `y`) for distillation.
   - T13 pairing by LLM and rank (`prospective.t13`).
   - `error_analysis.wrong_sign` uses a linearisation that ignores ReLU.
   - Reproducibility checks already done: rerun E matches `encoders.csv` within 0.006; W in `hybrid.csv` matches `main` within 0.0011.
5. **Claims versus evidence.** Check every number in `docs/PROGRESS.md` against `reports/*.md` and `results/*.csv`. Earlier corrections are in the history: P3 is 8 of 11 "faster", not 9; jitter ranges were fixed. Flag any sentence that states an untested cause without "[likely / not tested]".
6. **Process records.**
   - Every write and keyword reply should have a transcript check: one read of its own prompt and no other tool use.
   - Rejected replies are kept with reasons:
     - weights: 2 SST-2 + 2 extension;
     - keywords: 3 Banking77 Astra.
   - The first 26 labelling agents were discarded for class-ordered batches.
   - Verify these against PREREG change logs.

## 6. Known weaknesses (already admitted; check they are stated, not hidden)

- **Short frozen schedule:** it flatters the low-label gap. The 4× and 16× checks reduce but do not remove this.
- **VI SMS wrong priors:** the written start hurts with many labels, by up to −0.06 on held-out batches.
- **Distillation on Banking77:** it fails (student 0.17 vs teacher 0.60 at zero labels).
- **Thin seeds and thresholds:** few seeds; several tests pass exactly at threshold.
- **`pyvi` vs VnCoreNLP:** PhoBERT got `pyvi` segmentation instead of VnCoreNLP, because Java is missing.
- **Cost figures:** they use real agent dollars. The label price is assumed (1,000 VND = $0.04).

## 7. Open items (team, not compute)

- A fresh post-registration news set, and a prospective SMS collection with 2 annotators and κ (`docs/annotation_guideline.md`).
- Optional: prior-regularisation and tokenisation ablations.
- Sending the lecturer email.
- Writing the report and slides. The proposed outline is: datasets (20%), method, RQ1–RQ4, versus BERT (T9→T12), cost, negative results, demo.

## 8. Deliverable from you

A review in `docs/REVIEW.md`:

- **Severity-ranked findings.** For each: claim or file, what is wrong, evidence (command or row), and the fix or wording change.
- **Reproduction log.** List each check you ran and what it printed.
- **Verdict table.** For each headline claim in §2: supported / overstated / unsupported.

Do not change `results/`, `writes/`, `keywords/` or PREREG rule text. Add any correction you think necessary as a dated entry in the relevant PREREG change log, and say so in the review.
