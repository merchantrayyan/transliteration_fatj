#!/usr/bin/env bash
# Write Farsi speech in Cyrillic, using a script direction learned from Serbian.
# Follows the cyrillization half of transliteration.sh.
#
# Usage: bash experiments/farsi_cyrillization.sh [vector|sigma|test|pseudo|all]
# Settings are environment variables, listed below with their defaults.
# Finished steps are skipped, so rerunning continues where it stopped.
set -euo pipefail

STAGE="${1:-all}"
MODEL="${MODEL:-large-v2}"           # any Whisper size: tiny ... large-v3, turbo
VAL_CLIPS="${VAL_CLIPS:-all}"        # Farsi clips for choosing sigma (all = 369)
TEST_CLIPS="${TEST_CLIPS:-all}"      # Farsi clips for the final score (all = 871)
TRAIN_PAIRS="${TRAIN_PAIRS:-10}"     # accepted clips per vector; the paper uses 10
MAX_ATTEMPTS="${MAX_ATTEMPTS:-200}"  # give up looking for pairs after this many clips
SELECTION="${SELECTION:-max}"        # paper: max for transliteration
TUNE_WITH_PROMPT="${TUNE_WITH_PROMPT:-1}"  # 1 = same as transliteration.sh
PROMPT="${PROMPT:-ин як ҷумлаи форсӣ аст}"  # "this is a Persian sentence"
PROMPT_2="${PROMPT_2:-ин йек джомлейе фарси аст}"  # same sentence, sounds in Russian letters
OUT="${OUT:-artifacts/farsi}"
CACHE_DIR="${CACHE_DIR:-}"

# Changing any setting starts a new run folder, so old results are never mixed in.
KEY=$(printf '%s|' "answer_key=ct2_fatg" "$MODEL" "$VAL_CLIPS" "$TEST_CLIPS" "$TRAIN_PAIRS" "$MAX_ATTEMPTS" \
  "$SELECTION" "$TUNE_WITH_PROMPT" "$PROMPT" "$PROMPT_2" | cksum | cut -d' ' -f1)
RUN="$OUT/${MODEL}_${KEY}"
SR="$RUN/sr_cyrl_latn.npz"
BASE="$RUN/reverse_sr_cyrl_latn.npz"          # Latin -> Cyrillic
PSEUDO="$RUN/fa_ir_ft_reverse_sr_cyrl_latn.npz"
mkdir -p "$RUN"
printf '%s\n' "$RUN" > "$OUT/latest_run.txt"
printf '%s\n' "model=$MODEL" "val_clips=$VAL_CLIPS" "test_clips=$TEST_CLIPS" \
  "train_pairs=$TRAIN_PAIRS" "max_attempts=$MAX_ATTEMPTS" "selection=$SELECTION" \
  "tune_with_prompt=$TUNE_WITH_PROMPT" "answer_key=ct2_fatg" "prompt=$PROMPT" "prompt_2=$PROMPT_2" > "$RUN/settings.txt"

VAL_LIMIT=""; TEST_LIMIT=""
if [ "$VAL_CLIPS" != all ]; then VAL_LIMIT="--max-eval-files $VAL_CLIPS"; fi
if [ "$TEST_CLIPS" != all ]; then TEST_LIMIT="--max-eval-files $TEST_CLIPS"; fi
if [ "$TUNE_WITH_PROMPT" = 1 ]; then TUNE_PROMPT="$PROMPT"; else TUNE_PROMPT=""; fi

steer() {  # steer COMMAND LANG [options]
  local command="$1" lang="$2"; shift 2
  whisper-steer "$command" --model "$MODEL" --src-lang "$lang" --tgt-lang "$lang" \
    -p mean -b whisper ${CACHE_DIR:+--cache-dir "$CACHE_DIR"} "$@"
}

search_sigma() {  # search_sigma VECTOR CSV
  if [ -f "$2" ]; then echo "[skip] $2"; return; fi
  steer search-sigma fa_ir --src-prompt "" --trg-prompt "$TUNE_PROMPT" \
    --sigmas 0.1 0.2 0.3 0.4 0.5 --selection "$SELECTION" \
    -v "$1" -s bias-sigma-0.0 $VAL_LIMIT -o "$2"
}

best_sigma() {  # best_sigma CSV
  python3 - "$1" "$SELECTION" <<'PY'
import sys
import pandas as pd
cols = [f"cyrl_{i}_acc" for i in range(1, 6)]
scores = getattr(pd.read_csv(sys.argv[1], escapechar="\\")[cols], sys.argv[2])()
print(f"0.{cols.index(scores.idxmax()) + 1}")
PY
}

infer() {  # infer NAME PROMPT VECTOR SIGMA
  local csv="$RUN/test_$1.csv"
  if [ -f "$csv" ]; then echo "[skip] $csv"; return; fi
  echo "=== $1 (sigma $4) ==="
  steer infer fa_ir --src-prompt "" --trg-prompt "$2" -v "$3" -s "bias-sigma-$4" \
    $TEST_LIMIT -o "$csv"
}

stage_vector() {
  if [ -f "$BASE" ]; then echo "[skip] $BASE"; return; fi
  steer train sr_rs --src-prompt "Ово је српска реченица" \
    --trg-prompt "Ovo je srpska rečenica" --max-files "$TRAIN_PAIRS" \
    --max-attempts "$MAX_ATTEMPTS" -v "$SR" -s bias-sigma-0.1
}

stage_sigma() { search_sigma "$BASE" "$RUN/sigma_zero_shot.csv"; }

stage_test() {
  local sigma; sigma=$(best_sigma "$RUN/sigma_zero_shot.csv")
  echo "Zero-shot sigma: $sigma"
  infer zero_shot "" "$BASE" "$sigma"
  infer no_prompt "" "$BASE" 0.0
  infer prompt "$PROMPT" "$BASE" 0.0
  infer prompt_2 "$PROMPT_2" "$BASE" 0.0
}

stage_pseudo() {
  local sigma; sigma=$(best_sigma "$RUN/sigma_zero_shot.csv")
  if [ -f "$PSEUDO" ]; then echo "[skip] $PSEUDO"; else
    steer second-pass-train fa_ir --src-prompt "" --trg-prompt "$PROMPT" \
      --max-files "$TRAIN_PAIRS" --max-attempts "$MAX_ATTEMPTS" \
      -v "$BASE" -s "bias-sigma-$sigma"
  fi
  search_sigma "$PSEUDO" "$RUN/sigma_pseudo_label.csv"
  sigma=$(best_sigma "$RUN/sigma_pseudo_label.csv")
  echo "Pseudo-label sigma: $sigma"
  infer pseudo_label "" "$PSEUDO" "$sigma"
}

case "$STAGE" in
  vector) stage_vector ;;
  sigma) stage_sigma ;;
  test) stage_test ;;
  pseudo) stage_pseudo ;;
  all) stage_vector; stage_sigma; stage_test; stage_pseudo ;;
  *) echo "Unknown stage: $STAGE" >&2; exit 1 ;;
esac
