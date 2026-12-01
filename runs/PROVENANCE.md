# WarmDraft Execution & Log Provenance Index

Maps every table, figure, and experimental claim in `report/main.tex` and `report/slides.tex` to its exact code, result CSV/JSON, and archived execution log.

## 1. Datasets, Splits, and VI SMS Forensic Audit (Section III, Table I, Fig. 1)
- **Code:** `scripts/make_splits.py`, `scripts/data_cards.py`, `src/warmdraft/data.py`, `src/warmdraft/dedup.py`
- **Outputs:** `data/splits/`, `reports/data_cards/*.md`, `reports/data_cards/vi_sms_audit.md`
- **Log:** `runs/data_cards.log`

## 2. Offline LLM Drafting & API Billing (Section IV, V.D, Fig. 2, Fig. A3b)
- **Opus 5.5 + GPT-6.2-Astra (58 attempts / 54 accepted):**
  - **Code:** `scripts/render_prompts.py`, `scripts/collect_writes.sh`, `scripts/save_write.py`, `scripts/llm_costs.py`, `scripts/economics.py`
  - **Drafts & Replies:** `writes/<dataset>/*.json`, `runs/replies/<dataset>_{opus,astra}_*.txt`
  - **Billing Logs:** `runs/omp_billing/*.jsonl` (114 sanitized OMP session usage logs; running `uv run python scripts/llm_costs.py runs/omp_billing` reproduces `results/llm_costs.csv` with `0.00e+00` max USD diff)
  - **Outputs:** `results/llm_costs.csv`, `reports/economics.md`
- **Gemini 4 Neon (27 standard + 15 compositional accepted drafts):**
  - **Code:** `scripts/collect_p5_writes.py`, `scripts/p5_save_write.py`
  - **Drafts & Replies:** `writes_p5/<dataset>/neon_*.json`, `writes_p5_comp/<dataset>/neon_comp_*.json`, `runs/replies/<dataset>_neon_*.txt`
  - **Token & Cost Log:** `results/p5_neon_costs.csv` (27 standard `gemini-4-neon-xhigh` drafts extracted from Antigravity session transcripts: 288,085 input + 2,492,703 output/thinking tokens = $38.25 total, $1.42 mean, $1.08–$2.26 at standard $3/$15 per 1M API pricing; 97.7% output/thinking)

## 3. CPU Priors, Ablations, Scaling, and Secondary Controls (Section V.A, Table II, Table A1, Fig. 3, Fig. A1)
- **Main & Extension BoW Grids (11 panels, 10 seeds):**
  - **Code:** `scripts/experiment.py`, `scripts/extension.py`, `scripts/longtrain_ext.py`, `scripts/baselines.py`, `scripts/prospective.py`
  - **Outputs:** `results/main.csv`, `results/main_ext.csv`, `results/baselines.csv`, `results/p3_*.csv`, `results/keyword_rules.csv`
  - **Logs:** `runs/main.log`, `runs/baselines.log`, `runs/longtrain.log`, `runs/p3_queue.log`
- **Neon CPU Grid, Ensembles & Bigram Diacritic Aliasing (`T17a/b`, `T18`, `T20a`):**
  - **Code:** `scripts/p5_cpu_eval.py`
  - **Outputs:** `results/p5_neon_main.csv`, `results/p5_ensemble.csv`, `results/p5_comp.csv`, `results/p5_comp_t6.csv`, `results/p5_vi_diac_cpu.csv`
  - **Log:** `runs/p5_cpu_eval.log`
- **1-Layer Linear Collapse (`A1`):**
  - **Code:** `scripts/p4_linear_warm.py`
  - **Outputs:** `results/p4_linear_warm.csv`
  - **Log:** `runs/p4_linear_warm.log`
- **Part 4 CPU Credibility Bundle (`T5c` TF-IDF reg, `T14` Clean ViHSD $n=5{,}845$, `T16-url` Direct $\mathbf{W}_1$ `<url>` edit, `Rule S2`, `T15-BoW`, `T13-diag`):**
  - **Code:** `scripts/p4_cpu_bundle.py`, `scripts/p4_report.py`
  - **Outputs:** `results/p4_vihsd_clean.csv`, `results/p4_vihsd_clean_meta.json`, `results/p4_prior_reg.csv`, `results/p4_tfidf_reg.csv`, `results/p4_rule_s2.csv`, `results/p4_vi_robust_bow.csv`, `results/p4_t13_diag.csv`, `reports/part4.md`
  - **Log:** `runs/p4_cpu_bundle.log`, `runs/p4_prereg_lock.txt`

## 4. Dense Encoder Baseline (`intfloat/multilingual-e5-base`, 278M) (Section V.A–B, Table III, Fig. 3b)
- **Code:** `scripts/p5_zeroshot_embed.py`
- **Outputs:** `results/p5_zeroshot_embed.csv`
- **Log:** `runs/p5_zeroshot_embed.log`

## 5. Single-GPU Transformer Distillation & Controls (Section V.B–C, Table III, Table IV, Table A2, Fig. 4, Fig. A2b)
- **Core Encoders, Hybrids, Opus+Astra Distillation & Shuffled Teacher (RTX 3060 Laptop):**
  - **Code:** `scripts/encoders.py`, `scripts/hybrid.py`, `scripts/distill.py`
  - **Outputs:** `results/encoders.csv`, `results/hybrid.csv`, `results/distill.csv`, `results/distill_shuffled.csv`, `runs/proba/{hybrid,distill,distill_shuffled}/`
  - **Logs:** `runs/encoders.log`, `runs/hybrid.log`, `runs/distill.log`, `runs/distill_shuffled.log`
- **Part 4 GPU Controls (`p4_mlm`, `p4_b77_fix`, `p4_t11_ext`, `p4_phobert_seg`, `p4_residual_r0`, `p4_vi_robust_gpu`, `p4_b77_headlr`; RTX 3060 Laptop):**
  - **Code:** `scripts/p4_mlm.py`, `scripts/p4_b77_fix.py`, `scripts/p4_b77_headlr.py`, `scripts/p4_t11_ext.py`, `scripts/p4_residual_r0.py`
  - **Outputs:** `results/p4_mlm.csv`, `results/p4_b77_fix.csv`, `results/p4_b77_headlr.csv`, `results/p4_t11_ext.csv`, `results/p4_phobert_seg.csv`, `results/p4_residual_r0.csv`, `results/p4_vi_robust_gpu.csv`, `runs/proba/{p4_mlm,p4_b77_fix,p4_t11_ext,p4_r0}/`
  - **Logs:** `runs/p4_gpu_rtx3060.log`, `runs/p4_b77_headlr.log`
- **Part 5 3-Family Distillation & GPU `DiacUDA` (`T19-R`, `T20b`; RTX 3060 Laptop):**
  - **Code:** `scripts/p5_distill_3fam.py`
  - **Outputs:** `results/p5_distill_3fam.csv`, `results/p5_vi_diac_gpu.csv`, `runs/proba/p5_distill_3fam/`
  - **Log:** `runs/p5_distill_3fam_rtx3060.log`
- **Part 5 Leak-Free VI SMS Distillation (`T22`; Colab Tesla T4):**
  - **Code:** `scripts/p5_vi_sms_leakfree_distill.py`, `scripts/run_colab_t22_t23.py`
  - **Outputs:** `results/p5_vi_sms_leakfree_distill.csv`
  - **Log:** `runs/p5_vi_sms_leakfree_colab_t4.log`
- **Part 5 Single-Neon Distillation across 9 Benchmarks (`T23`; Colab A100):**
  - **Code:** `scripts/p5_distill_3fam.py --arms neon`, `scripts/run_colab_t23.py`
  - **Outputs:** `results/p5_distill_3fam.csv` (`D_neon` / `W_neon` rows)
  - **Log:** `runs/p5_distill_neon_colab_a100.log`

## 6. Figures & Interactive Demo
- **Figures:** `report/make_figures.py` (reads exclusively from datasets, `writes/`, `llm/`, and `results/*.csv` — zero hardcoded values or Markdown scraping)
- **Demo:** `app/demo.py` (all 9 benchmarks offline on CPU, including verified zero-label VI SMS carrier presets)
