#!/usr/bin/env bash
# Collect finished labelling / direct-classification agents into llm/<target>/<kind>_<k>_<llm>.json.
# Usage (inside the omp session): bash scripts/collect_llm_batches.sh LabelViSms1OpusS DirectSst21AstraS ...
# A reply is rejected when its transcript shows any tool call other than reads of its own batch file.
set -u
cd "$(dirname "$0")/.."
mkdir -p runs/replies
declare -A TARGET=([AgNews]=ag_news [Sst2]=sst2 [ViOcd]=vi_ocd [ViSms]=vi_sms [ViSmsHeldoutBatch]=vi_sms__heldout_batch
                   [VsfcTopic]=vsfc_topic [Vsmec]=vsmec [Vihsd]=vihsd [Banking77]=banking77 [Dbpedia14]=dbpedia14)
for name in "$@"; do
  if [[ ! "$name" =~ ^(Direct|Label)(.+)([0-9])(Opus|Astra)S$ ]]; then echo "skip $name"; continue; fi
  kind="${BASH_REMATCH[1],,}"; target="${TARGET[${BASH_REMATCH[2]}]}"; k="${BASH_REMATCH[3]}"; llm="${BASH_REMATCH[4],,}"
  hist="$(cat "history://$name")"
  calls="$(grep -c '^→ ' <<<"$hist")"
  own="$(grep -c "^→ read(E:/CS114_Proj/runs/llm_batches/$target/${kind}_$k.md" <<<"$hist")"
  reply="runs/replies/${target}_${kind}_${k}_${llm}.txt"
  cp "agent://$name" "$reply"
  extra=()
  if [[ "$calls" -lt 1 || "$calls" != "$own" ]]; then
    extra=(--reject "transcript: $calls tool calls, $own reads of own batch file")
  fi
  uv run python scripts/llm_batches.py save "$target" "$kind" "$k" "$llm" "$reply" --agent "$name" "${extra[@]}" 2>&1 | grep -v Warning
done
