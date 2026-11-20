# WarmDraft-VN: LLM-written priors for low-label text classification in Vietnamese and English

CS114 Machine Learning · **Hướng 1** (own model + application) · **group of 3** · **deadline 3 Dec 2026** (read "3/12" as day/month; if it means 12 March, spread the schedule out but keep the gates) · consolidated 2026-11-20 from Fable's draft plus a two-round review by GPT-6.2-Astra and Claude Fable 5.2.

## Pitch

New scam templates appear before anyone has labelled them. Can a few hundred words of prior knowledge, written by an LLM straight into the first layer of a small classifier, replace hundreds of labels? We train every model with ordinary supervised learning; the LLM only drafts the classifier: it sets where training starts and, in the full recipe, also labels a first pool of texts. We test this on nine tasks in two languages, from 2 to 77 classes. The answer therefore says *when* written priors help, not only *whether*, and what they cost compared with paying people to label.

**Framing (important for the lecturer):** present this as *knowledge-based initialization* or *labelled features*, a peer-reviewed line of work: KBANN (Towell & Shavlik, 1994) and generalized expectation on labelled features (Druck, Mann & McCallum, SIGIR 2008). Weight-space programming (Takehi et al., Nov 2026 blog post) is the 2026 source of that knowledge and is cited as **unreviewed**. Drop the legal-citation anecdote, and quote WP-Spam with its caveats (leave-one-source-out; frozen written features with a trained head; in-distribution, 512 labels beat the zero-label draft).

**Why Hướng 1:** the idea comes from a blog post and preprints, not a big-conference paper, so Hướng 2 does not apply. Email the lecturer this week to confirm the topic, the direction and the deadline.

## Research questions

1. With the same number of labels, does a written start beat a random start? At what budget does the advantage vanish?
2. Is the gain from *knowledge* (word choice, polarity, magnitude) or only from scale and sparsity?
3. Is a written start a better use of the LLM budget than the obvious alternative, having the LLM pseudo-label unlabelled texts?
4. Does the gain survive leakage-controlled and out-of-distribution tests (held-out collection batches, a fresh post-August SMS set)?
5. Does the gain depend on the task and the language? Keyword-driven tasks (scam, news topic) against compositional ones (sentiment, complaints), and Vietnamese against English.
6. Does the gain grow on harder, many-class tasks (emotion, hate speech, feedback topic, 14-way and 77-way topic/intent)? Pre-registered as P1–P2.
7. Does a written start reach a given score in fewer optimisation steps, and with less run-to-run spread? Pre-registered as P3 with metrics D1–D4.
8. Per dollar, does the full recipe (written start + LLM-labelled pool, "B+C") reach a usable classifier more cheaply than human labels alone? Exploratory on the first six panels, pre-registered as P4 on the five new datasets.

## Datasets (20%): make the data work a contribution

| Dataset | Language | Task | Classes | Role | Depth |
|---|---|---|---|---|---|
| [Vietnamese SMS spam/scam](https://huggingface.co/datasets/trannguyenthaituan/vietnamese_sms_dataset) | VI | Scam detection, keyword-driven | 2 | **Primary**, demo | Full audit, three splits, fresh set |
| [UIT-ViOCD](https://huggingface.co/datasets/tarudesu/ViOCD) | VI | Complaint detection, subtle | 2 | Evaluation | Data card, duplicate check, official splits |
| [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) | EN | Sentiment, compositional | 2 | Evaluation | Data card, duplicate check |
| [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) | EN | News topic, keyword-driven | 4 | Evaluation | Data card, duplicate check |
| [UCI SMS Spam](https://huggingface.co/datasets/ucirvine/sms_spam) | EN | Spam detection | 2 | **Tuning only, never reported as a result** | Fixed train/dev split |

The design is 2 × 2: each language has one keyword-driven task and one subtler task.

**Extension (Nov 21, pre-registered in `docs/PREREG.md` before any run):** five harder sets, all on official splits: [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) topic (VI, 4 classes), [UIT-VSMEC](https://huggingface.co/datasets/ura-hcmut/UIT-VSMEC) emotion (VI, 7), [UIT-ViHSD](https://huggingface.co/datasets/ura-hcmut/UIT-ViHSD) hate speech (VI, 3), [Banking77](https://huggingface.co/datasets/PolyAI/banking77) intent (EN, 77) and [DBpedia-14](https://huggingface.co/datasets/fancyzhx/dbpedia_14) (EN, 14, capped at 8k/class train). The pinned revisions are in `src/warmdraft/data.py` and the data cards in `reports/data_cards/`. VSMEC and ViHSD are CC BY-NC-SA mirrors; UIT asks users to request permission.

### Primary: Vietnamese SMS spam/scam

CC BY 4.0, repository created 2026-08-03, 2,991 messages (2,193 ham / 798 spam-or-scam). It has an undocumented `date` column with 21 distinct values from 2026-05-28 to 2026-08-03; 15 rows are blank or don't parse.

Facts we already checked:
- **Train/test leakage in the official split:** 47 of 597 test rows appear verbatim in train.csv, and 48 after case-folding and whitespace normalisation. Astra counts 27 distinct messages.
- The card's baselines (94–96%) are 5-fold CV after Jaccard ≥ 0.85 deduplication, **not** scores on the released split.
- The IEEE Access citation on the card is unverified.
- **`date` is a collection-batch date, not a send date, and the batches are close to label-pure.** 2026-08-03, the day the repo was created, holds 627 ham and 0 spam. 2026-07-22 and 2026-07-24 hold 528 spam and 1 ham. 39 of the 627 Aug-3 messages duplicate earlier ones. A "newest messages as test" split would therefore be all ham, so we **do not** use a temporal split.

Dataset deliverables:
- **Data card:** class balance, message lengths, teencode and missing-diacritics rate, URL and phone-number patterns, PII masking check, vocabulary coverage.
- **Leakage audit:** exact and near-duplicate matches (MinHash or Jaccard) across splits, plus a template clustering of the scam messages.
- **Batch-confound probe, run within one class:** batches are close to label-pure, so predicting the batch from all messages would only re-learn ham vs spam. Run it on ham only (Aug-3 against the other ham batches) and on spam only (Jul 22/24 against the other spam). Only above-chance accuracy there shows that source or style leaks into the labels.
- **Three evaluation splits:**
  1. the official split, for comparability;
  2. a deduplicated, template-grouped split, stratified by label;
  3. a **held-out collection batch** split. Test on whole mixed-label batches such as 2026-07-05 and 2026-07-18 (655 ham / 86 spam together), and train on the rest. Fix the exact choice from the crosstab before the pilot and never change it afterwards.
- Report every headline metric on all three. A gap between them is a finding in itself.
- **Fresh set (tier ≥ 2):** at least 100 consented, locally PII-masked SMS received after Aug 2026, labelled with a written guideline. Two members annotate every message, and Cohen's κ is reported. This is the only real out-of-time test, so present it as a small stress test, not a benchmark.

### The other three evaluation datasets

- **UIT-ViOCD:** complaint detection on 5,485 e-commerce reviews with official splits and a research-only licence. It comes from UIT's own NLP group (SoMeT 2021, 92.16 F1 baseline), so the lecturer will know it. It also tests whether the method transfers from keyword-friendly scams to subtler complaints ("Máy tốt nhưng giao thiếu sạc").
- **SST-2:** 67,349 training sentences. Test labels are not public on Hugging Face, so we **report on the 872-sentence validation split** and carve any development data out of train. Negation and sarcasm make it hard for bag-of-words, so we expect the smallest gain here.
- **AG News:** 120,000 train and 7,600 test, 4 balanced classes. It is the only multi-class task and gives the longest learning curves.
- For all three: a short data card (classes, lengths, vocabulary coverage), exact and near-duplicate checks between train and test, and official splits.

### Rules for every dataset

- Release split IDs and scripts, never repackaged text.
- Fit the vocabulary on training text only.
- **Famous-benchmark caveat:** SST-2 and AG News are classic benchmarks, very likely seen during LLM training. An English-over-Vietnamese gain is consistent with memorisation **but confounded with language**, because LLMs are stronger in English. The clean memorisation checks stay the held-out-batch split and the fresh SMS set.

### Hyperparameter source

English UCI SMS Spam, with a fixed train/dev split. Hyperparameters are tuned there once, with the random start, then frozen for every dataset and every arm. We never tune on an evaluation dataset, and any development labels used on an evaluation dataset count toward the label budget. Spam is the closest task to the primary dataset, so the frozen settings may suit the two keyword-driven tasks best; report this as a limitation.

## Methodology (25%)

**Model:**
- TF-IDF or binary bag-of-words over ~2,000 features from train text: syllables and bigrams for Vietnamese, words and bigrams for English.
- Then 16 named hidden units, then 2 or 4 classes.
- About 32k weights. It trains on CPU in seconds, and every first-layer weight belongs to one word.

**Writer protocol:**
- **Writers:** Claude Opus 5.5 and GPT-6.2-Astra, each run as an isolated agent from the omp session. Each write starts a **fresh agent** whose only input is the writer prompt: class definitions, the vocabulary and the tensor layout. It never receives a dataset name, a labelled example or any test text.
- **Agents have tools, so check each one for leaks:** the prompt forbids tool use, and we check each write's transcript (`history://<id>`). A write that searched the web, read a file or fetched data is discarded and redone, and the discard is logged.
- Each agent returns sparse JSON: each hidden unit gets a name ("giả danh ngân hàng", "link lạ", "trúng thưởng") plus bounded signed word weights, and output weights.
- Every write is schema-validated and cached with its full transcript, token count and the $ cost the session reports. The cost feeds the cost table.
- **3 writes per dataset per LLM = 24 writes.** The two LLMs give the "different writer" comparison at no extra setup.

**Starting points (arms):**

| Arm | Tests | Tier |
|---|---|---|
| Random (Kaiming) | Baseline | 1 |
| Written, then full training | The proposal | 1 |
| Written, rows shuffled **within frequency bins** | Scale and sparsity versus knowledge | 1 |
| Written, no training | Zero-label starting point | 1 |
| Written layer frozen, head trained (WP-Spam style) | Features versus warm start | 1 |
| Written, **sign-only** (equal magnitudes) | Polarity versus magnitudes | 2 |
| Same init, loss + λ‖w − w_LLM‖² against λ‖w‖² | Persistent prior. Changes the objective, so it is reported as a separate experiment, not an init result | 3 |

**Reference models:**
- TF-IDF + logistic regression and Multinomial NB (tier 1).
- **Pseudo-labelling at equal API cost**: the same two LLMs label an unlabelled train pool capped at 500 texts per dataset, then LR is trained on those labels.
- The LLM classifying directly, on a 200-text test sample per dataset, reported as a reference and **not** as a ceiling.
- Few-shot pretrained encoders at selected budgets: PhoBERT-base for Vietnamese, DistilBERT for English.

**Tokenisation ablation (tier 3, Vietnamese only):** syllables against word segmentation (pyvi or underthesea), and robustness to stripped diacritics and obfuscated spellings ("v1etc0mbank").

**Compute: everything runs locally, no GPU rental.**
- The bag-of-words grid runs on the laptop CPU (20 threads): ≈5,000 small runs, hours in total [INFERENCE].
- The encoders run on the RTX 3060 Laptop GPU (6 GB): fp16, max length 128, batch 16. PhoBERT-base (135M parameters) and DistilBERT (66M) fit in that memory [INFERENCE].
- Run the encoders at ≤512 labels × 5 seeds, plus **one** seed with all labels. Full AG News is the long job, roughly an hour per epoch on this GPU [INFERENCE]: run it overnight, plugged in.
- Environment: the machine has Python 3.15, which PyTorch wheels may not support yet [INFERENCE]. Use `uv` (already installed) to make a pinned Python 3.12 venv with CUDA PyTorch, scikit-learn, transformers, datasets and gradio. Commit the lockfile.

## Evaluation (25%)

- **Label budgets:** 0 / 8 / 16 / 32 / 64 / 128 / 256 / 512 / all. Samples are **nested and stratified**, with **paired seeds**: 5 seeds at tier 1, 10 from tier 2.
- **Metrics:**
  - macro-F1 and PR-AUC (one-vs-rest macro for AG News) as the main metrics;
  - scam recall at 5% false-positive rate on Vietnamese SMS, always with its bootstrap CI and as a secondary metric only. At 1% FPR the threshold rests on about 4 ham messages;
  - complaint recall on ViOCD.
- **Statistics:** per-seed paired differences with bootstrap 95% CIs, and area under the learning curve per arm.
- **Label savings:** from a predeclared F1 target per dataset, report the *first observed crossing* or "not reached". Never extrapolate.
- **Longer training:** train past convergence to separate faster optimisation from lasting generalisation.
- **Cost table:** API dollars per write against the cost of labelling the same number of texts.
- **Error analysis:** negation (SST-2, ViOCD), implicit scams, teencode, topic overlap (AG News Business against Sci/Tech). Track which written weights training keeps and which it overturns.

**Main figure:** a 2 × 2 grid of learning curves (language × task type), one line per arm, plus the three Vietnamese SMS splits as a separate panel row.

**Main tables:**
- labels needed to reach the target, per dataset;
- the written-minus-random learning-curve-area gain per dataset, which answers RQ5.

A negative result counts as a result. If the shuffled arm or pseudo-labelling wins, the conclusion is a ranking of ways to inject prior knowledge, broken down by task type.

## Conclusion (10%)

Write one sentence per dataset of the form "written start + 16 labels ≈ random start + N labels; advantage gone by M labels; cost $X against Y labelled texts". Then one sentence on the pattern across the 2 × 2 grid.

Limits:
- a small model;
- unreviewed sources;
- hyperparameters tuned on a spam task;
- English benchmarks the LLM has likely seen, with language and fame confounded.

Future work: transfer to a new scam campaign, and a write → train → LLM-revise loop.

## Application and demo

A Gradio app with **no live API calls**; all writes are cached. Vietnamese SMS is the main tab, with a dropdown for the other three datasets.
- The user pastes a text and gets a prediction, with the named neurons the LLM wrote lighting up.
- A **slider moves labels 0 → 16 → 64 → 512** and shows which written weights training kept or overturned.
- Random, written and shuffled models are shown side by side.
- Removing a phrase ("link lạ") shows the prediction flip.
- The demo shows one fixed mistake and one remaining failure.
- Keep a recorded backup video.

## Scope by group size (cumulative)

All tiers use the same four evaluation datasets plus English SMS Spam for tuning. Only the Vietnamese SMS set gets the deep audit. **We are 3, so tiers 1–3 are in scope. Tier 4 goes under Future work.**

| Members | Adds |
|---|---|
| 1 | Four datasets (VI SMS with all three splits, short cards for the rest), tier-1 arms, LR and NB, 5 seeds, 3 writes per dataset, demo |
| 2 | Sign-only ablation, pseudo-label baseline, LLM direct reference, 10 seeds, fresh SMS set with κ, error analysis |
| 3 | Second LLM writer, prior-regularisation experiment, PhoBERT and DistilBERT few-shot, tokenisation and robustness ablations |
| 4 | Three SMS classes (ham / ads / scam) re-annotated with a written guideline and Cohen's κ, the write → train → revise loop, a weight-survival analysis |

## Time managing (10%)

There are 13 days, Fri Nov 20 to Thu Dec 3. Every gate checks feasibility, not whether the results are positive. Results freeze 3 days before the deadline.

| Window | Work | Gate |
|---|---|---|
| Fri Nov 20 – Sun Nov 22 | uv env, loaders for all five datasets, VI SMS audit (leakage, within-class batch probe) and three splits, hyperparameter tuning on English SMS Spam, LR/NB baselines on all four datasets, writer prompt and JSON schema. **Start collecting the fresh SMS set and write the annotation guideline on day 1** | **Sun 22:** baselines run on all four datasets, and the splits and hyperparameters are frozen |
| Mon Nov 23 – Tue Nov 24 | **Pilot on VI SMS:** 1 Opus write, random vs written vs shuffled at 16/64/256 labels, 5 seeds. Short data cards for ViOCD / SST-2 / AG News | **Tue 24:** pipeline runs end to end and the protocol is written down. If the written start shows no sign of a gain, keep it as one arm and centre the story on the ranking of strategies |
| Wed Nov 25 – Fri Nov 27 | 24 writes (Opus + Astra), full grid of all arms × 4 datasets × 10 seeds, pseudo-label and direct-LLM references, encoders on the GPU overnight, double annotation of the fresh set and κ | **Fri 27:** all primary runs done |
| Sat Nov 28 – Mon Nov 30 | Prior-regularisation, tokenisation and robustness ablations, cross-dataset analysis, error analysis, demo | **Mon 30: results frozen.** No new runs after this |
| Tue Dec 1 – Wed Dec 2 | Report, slides, **two timed rehearsals** (Dec 1 evening, Dec 2), backup demo video | Slides and report final |
| Thu Dec 3 | Submit and present | |

**Roles (each owner is accountable; everyone helps with error analysis and rehearsals):**

| Member | Owns | Rubric sections they present |
|---|---|---|
| A — Data | Loaders, VI SMS audit, batch probe, three splits, data cards, fresh SMS set, annotation guideline, κ | Introduction, Dataset |
| B — Modelling | BoW model, training harness, all arms, LR/NB, tuning, full grid, encoders on the GPU, statistics and figures | Methodology, Evaluation |
| C — LLM, app and process | Writer prompt, schema and parser, the 24 writes and transcript checks, pseudo-label and direct-LLM runs, Gradio demo, project board, Gantt | Demo, Conclusion, Time managing |

**Cut order if a gate slips** (first to cut at the top):
1. tokenisation and robustness ablations;
2. the prior-regularisation experiment;
3. full-data encoder runs, keeping the ≤512-label runs;
4. seeds from 10 back to 5;
5. a fresh SMS set smaller than 100, reported as such.

Never cut: the four datasets' main grid, the shuffled control, paired seeds, the results freeze or the rehearsals.

**Evidence to show on the slides:**
- a GitHub project board with owners;
- daily 10-minute stand-up notes (who did what, what's blocked);
- a **planned-vs-actual Gantt**;
- a contribution table;
- talk time split in proportion to rubric weight, about Intro 10 / Data 20 / Method 25 / Eval 25 / Conclusion 10 / Process 10.

## Top risks

| Risk | Mitigation |
|---|---|
| No gain, or pseudo-labelling wins | The Nov 24 pilot. The ranking of strategies across four tasks is the result, and the dataset audit and app stand on their own |
| Lecturer sees "the LLM did the work" or a blog-post premise | Use the KBANN / Druck lineage, label WSP as unreviewed, write all training and eval code ourselves, get topic approval by email now |
| Leakage, batch artefacts or memorisation inflate scores | Dedup and held-out-batch splits, the batch-confound probe, the fresh set, dataset names hidden from the writer, shuffle and sign-only controls. English-vs-Vietnamese gaps are reported as confounded |
| Hyperparameters tuned on spam favour the keyword tasks | Freeze them before any evaluation run and report this limitation. Check whether the random-start baselines reach published-range scores on SST-2 and AG News |
| API cost, nondeterminism or writer leakage | Cost cap, cached validated writes, three writes per LLM with transcripts, pseudo-label pool capped at 500. Each writer agent's transcript is checked for tool use, and contaminated writes are discarded |
| Scope creep from four datasets | Short cards for three of them. Follow the cut order above |
| 13-day deadline | Results frozen Nov 30, so two days are left for writing and rehearsal. Gates every 2–3 days, and owners per stream so work runs in parallel |
| One laptop GPU for everything (heat, 6 GB memory, one machine) | Only the encoders need the GPU, so they run overnight. The BoW grid runs on CPU in parallel. Keep checkpoints, and resume runs instead of restarting them |

## Open decisions

- [x] Group size: 3, so tiers 1–3
- [x] Deadline: 3 Dec 2026, assuming day/month
- [x] LLMs: Claude Opus 5.5 and GPT-6.2-Astra, run as agents from this session; compute local on the RTX 3060 Laptop
- [ ] Lecturer's confirmation of Hướng 1 and the topic

## Progress

As of Nov 21:
- Setup, the pilot, all 24 writes, the main grid (13,140 runs) and the longer-training check are done.
- The cost-matched comparison is done (pre-registration in `docs/PREREG.md`; 26 LLM labelling/direct runs; dense grid of 17,460 runs; `reports/economics.md`).
- Extension done: five harder datasets (30 more writes, 30 labelling/direct runs), a training-dynamics trace on all nine datasets, and a 4× training robustness check. Reports: `reports/extension.md`, `reports/dynamics.md`, `reports/longtrain_ext.md`.
- Findings, numbers and open items are in [docs/PROGRESS.md](docs/PROGRESS.md). Figures: `reports/figures/learning_curves{,_ext}.png`, `cost_curves.png`, `headline_cost.png`, `dynamics_{64,all}.png`.

Deviations from the plan, all logged in PROGRESS.md:
- LR baseline uses `class_weight="balanced"`; tuning grids were widened once.
- The batch probe uses a custom permutation null; sklearn's grouped permutation is degenerate here.
- The label-savings target (90% of random-start full-data F1) was fixed after the main grid ran.
- The economic redesign (strategies A/B/C/B+C/S/D, cost to target) was added on Nov 21 and pre-registered before its runs. Two post-hoc items are logged in PREREG.
