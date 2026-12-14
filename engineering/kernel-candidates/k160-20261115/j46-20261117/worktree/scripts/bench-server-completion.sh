#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:18180}"
OUT_DIR="${OUT_DIR:-results}"
N_PREDICT="${N_PREDICT:-128}"
REPEAT="${REPEAT:-1}"
PROMPT_FILE="${PROMPT_FILE:-}"
PROMPT_REPEAT="${PROMPT_REPEAT:-}"

mkdir -p "${OUT_DIR}"

if [[ -z "${PROMPT_REPEAT}" ]]; then
  if [[ -n "${PROMPT_FILE}" ]]; then
    PROMPT_REPEAT=1
  else
    PROMPT_REPEAT=4
  fi
fi

if ! [[ "${PROMPT_REPEAT}" =~ ^[1-9][0-9]*$ ]]; then
  echo "PROMPT_REPEAT must be a positive integer, got: ${PROMPT_REPEAT}" >&2
  exit 1
fi

if [[ -n "${PROMPT_FILE}" ]]; then
  prompt_args=(--rawfile prompt "${PROMPT_FILE}")
else
  prompt_args=(--arg prompt "You are a security researcher reviewing a production SaaS application. Analyze stale authorization cache risk, identify likely vulnerable transitions, and give concrete test ideas.")
fi
prompt_filter='
  def repeated_prompt($text; $n):
    reduce range(0; $n) as $i
      (""; . + (if $i == 0 then "" else "\n\n" end) + $text);

  {
    prompt: repeated_prompt($prompt; $prompt_repeat),
    n_predict: $n_predict,
    temperature: 0,
    cache_prompt: false,
    stream: false
  }
'

for i in $(seq 1 "${REPEAT}"); do
  out="${OUT_DIR}/server-completion-$(date -u +%Y%m%dT%H%M%SZ)-${i}.json"
  payload="$(mktemp)"
  trap 'rm -f "${payload}"' EXIT
  jq -n "${prompt_args[@]}" \
    --argjson n_predict "${N_PREDICT}" \
    --argjson prompt_repeat "${PROMPT_REPEAT}" \
    "${prompt_filter}" > "${payload}"
  curl -sS --max-time 900 "${BASE_URL%/}/completion" \
    -H 'Content-Type: application/json' \
    --data-binary @"${payload}" \
    | tee "${out}" >/dev/null
  rm -f "${payload}"
  trap - EXIT
  jq '{file:"'"${out}"'", prompt_tokens:.timings.prompt_n, predicted_tokens:.timings.predicted_n, prompt_tok_s:.timings.prompt_per_second, decode_tok_s:.timings.predicted_per_second}' "${out}"
done
