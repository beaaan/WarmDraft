#!/usr/bin/env bash
# Collect finished keyword-rule agents (T13) into keywords/<dataset>/<llm>_<k>.json.
# Usage (from the omp session, where agent:// and history:// resolve):
#   bash scripts/collect_keywords.sh KwViSmsOpus1 KwSst2Astra2 ...
# A reply is rejected when its transcript shows any tool call other than reads of its own prompt.
set -u
cd "$(dirname "$0")/.."
mkdir -p runs/replies
for name in "$@"; do
  case "$name" in
    KwViSms*) ds=vi_sms ;; KwViOcd*) ds=vi_ocd ;; KwSst2*) ds=sst2 ;; KwAgNews*) ds=ag_news ;;
    KwVsfcTopic*) ds=vsfc_topic ;; KwVsmec*) ds=vsmec ;; KwVihsd*) ds=vihsd ;;
    KwBanking77*) ds=banking77 ;; KwDbpedia14*) ds=dbpedia14 ;;
    *) echo "skip $name"; continue ;;
  esac
  case "$name" in *Opus*) llm=opus ;; *Astra*) llm=astra ;; esac
  k="${name: -1}"
  hist="$(cat "history://$name")"
  calls="$(grep -c '^→ ' <<<"$hist")"
  reads_prompt="$(grep -c "^→ read(E:/CS114_Proj/keywords/$ds/prompt.md" <<<"$hist")"
  reply="runs/replies/kw_${ds}_${llm}_${k}.txt"
  cp "agent://$name" "$reply"
  extra=()
  if [[ "$calls" -lt 1 || "$calls" != "$reads_prompt" ]]; then
    extra=(--reject "transcript: $calls tool calls, $reads_prompt reads of own prompt")
  fi
  uv run python scripts/keyword_rules.py save "$ds" "$llm" "$k" "$reply" --agent "$name" \
    --note "transcript: $calls tool call(s)" "${extra[@]}" 2>&1 | grep -v Warning
done
