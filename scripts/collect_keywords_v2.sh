#!/usr/bin/env bash
# Collect T13-v2 matched-vocabulary keyword rules with cost & transcript-audit logging.
# Mirrors scripts/collect_keywords.sh; requires live `omp` CLI access.
set -euo pipefail

DATASETS="${*:-vi_sms vi_ocd sst2 ag_news vsfc_topic vsmec vihsd banking77 dbpedia14}"
uv run python scripts/keyword_rules_v2.py render

for ds in $DATASETS; do
  for llm in opus astra; do
    case "$llm" in
      opus)  model="anthropic/claude-opus-5-5" ;;
      astra) model="openai/gpt-6.2-astra" ;;
    esac
    for k in 1 2 3; do
      out="keywords_v2/$ds/${llm}_${k}.json"
      [ -f "$out" ] && continue
      tmp="$(mktemp)"
      meta="$(mktemp)"
      omp --model "$model" --no-tools-except read \
        --prompt "Read keywords_v2/$ds/prompt.md and reply with the requested JSON only." \
        --output "$tmp" --meta "$meta"
      agent="$(jq -r '.agent_id' "$meta")"
      cost="$(jq -r '.cost_usd // empty' "$meta")"
      reads="$(jq -r '.tool_calls | length' "$meta")"
      if [ -n "$cost" ]; then
        uv run python scripts/keyword_rules_v2.py save "$ds" "$llm" "$k" "$tmp" \
          --agent "$agent" --cost "$cost" --note "tool_calls=${reads}"
      else
        uv run python scripts/keyword_rules_v2.py save "$ds" "$llm" "$k" "$tmp" \
          --agent "$agent" --note "tool_calls=${reads}"
      fi
      rm -f "$tmp" "$meta"
    done
  done
done

uv run python scripts/keyword_rules_v2.py score
