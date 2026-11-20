#!/usr/bin/env bash
# Collect finished writer agents into writes/<dataset>/<llm>_<k>.json.
# Usage (from the omp session, where agent:// and history:// resolve):
#   bash scripts/collect_writes.sh WriteViSmsOpus2 WriteSst2Astra1 ...
# A write is rejected when its transcript shows any tool call other than reads of its own prompt
# (a long prompt may need several paginated reads of that same file).
set -u
cd "$(dirname "$0")/.."
mkdir -p runs/replies
for name in "$@"; do
  case "$name" in
    WriteViSms*) ds=vi_sms ;; WriteViOcd*) ds=vi_ocd ;; WriteSst2*) ds=sst2 ;; WriteAgNews*) ds=ag_news ;;
    WriteVsfcTopic*) ds=vsfc_topic ;; WriteVsmec*) ds=vsmec ;; WriteVihsd*) ds=vihsd ;;
    WriteBanking77*) ds=banking77 ;; WriteDbpedia14*) ds=dbpedia14 ;;
    *) echo "skip $name"; continue ;;
  esac
  case "$name" in *Opus*) llm=opus ;; *Astra*) llm=astra ;; esac
  k="${name: -1}"
  hist="$(cat "history://$name")"
  calls="$(grep -c '^→ ' <<<"$hist")"
  reads_prompt="$(grep -c "^→ read(E:/CS114_Proj/writes/$ds/prompt.md" <<<"$hist")"
  reply="runs/replies/${ds}_${llm}_${k}.txt"
  cp "agent://$name" "$reply"
  extra=()
  if [[ "$calls" -lt 1 || "$calls" != "$reads_prompt" ]]; then
    extra=(--reject "transcript: $calls tool calls, $reads_prompt reads of own prompt")
  fi
  uv run python scripts/save_write.py "$ds" "$llm" "$k" "$reply" --agent "$name" \
    --note "transcript: $calls tool call(s)" "${extra[@]}" 2>&1 | grep -v Warning
done
