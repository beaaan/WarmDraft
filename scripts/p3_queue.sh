# PREREG part 3 (T1-T8): every grid, in order, one heavy job at a time. Run from the repo root.
# Then: uv run python scripts/keyword_probe.py && uv run python scripts/prospective.py
set -e
E="uv run python scripts/experiment.py"
E5="banking77 dbpedia14 vihsd vsfc_topic vsmec"
S20=$(seq -s ' ' 20 39)
# T1
$E --tag p3_crossing_x4 --datasets vsfc_topic vsmec --arms random --budgets 1536 2048 3072 4096 --train-mult 4 --seeds 0 1 2 3 4
$E --tag p3_crossing_x1 --datasets ag_news sst2 --arms random --budgets 1536 2048 4096 8192 16384
# T2
$E --tag p3_name --datasets ag_news dbpedia14 banking77 --arms name_init --budgets 0 8 64 512
# T3
$E --tag p3_gentle --arms written --budgets 16 64 256 --train-mult 4 --lr-mult 0.1
$E --tag p3_headonly_x4 --arms frozen_head --budgets 16 64 256 --train-mult 4
# T4
for lr in 0.333333 1 3.333333; do for tm in 1 4 16; do for cw in off on; do
  extra=""; [ "$cw" = on ] && extra="--class-weight"
  $E --tag p3_fair_lr${lr}_x${tm}_cw${cw} --datasets $E5 --arms random --budgets 16 64 256 1024 --lr-mult $lr --train-mult $tm $extra
done; done; done
# T4b
$E --tag p3_t4b_written --datasets $E5 --arms written --budgets 64 256 --seeds $S20
for tm in 1 4 16; do $E --tag p3_t4b_random_x$tm --datasets $E5 --arms random --budgets 64 256 --seeds $S20 --train-mult $tm; done
# T7
$E --tag p3_support --datasets ag_news banking77 vsfc_topic --arms written support_only --budgets 512 --train-mult 4 --seeds $S20
# T8
$E --tag p3_ens_random --schemes official --arms random --budgets all --seeds $(seq -s ' ' 0 11) --save-proba runs/proba/p3_ens
$E --tag p3_ens_written --schemes official --arms written --budgets all --seeds 0 --save-proba runs/proba/p3_ens
$E --tag p3_ens_64 --schemes official --arms written --budgets 64 --save-proba runs/proba/p3_ens64
# T5 / T5b
B="uv run python scripts/baselines.py --models tfidf_lr tfidf_nb --datasets $E5"
$B --tag p3_t5b_classic --budgets 256 --seeds $S20
$B --tag p3_baselines_ext --budgets 8 16 32 64 128 256 512 all
echo QUEUE_DONE
