#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:18191}"
OUT_DIR="${OUT_DIR:-results/dspark-vram-soak/$(date -u +%Y%m%dT%H%M%SZ)}"
REQUESTS="${REQUESTS:-50}"
N_PREDICT="${N_PREDICT:-200}"
PROMPT_FILE="${PROMPT_FILE:-}"
PROMPT_REPEAT="${PROMPT_REPEAT:-1}"
CACHE_PROMPT="${CACHE_PROMPT:-true}"
SLEEP_SECONDS="${SLEEP_SECONDS:-1}"
CURL_MAX_TIME="${CURL_MAX_TIME:-900}"

if ! [[ "${REQUESTS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "REQUESTS must be a positive integer, got: ${REQUESTS}" >&2
  exit 1
fi

if ! [[ "${PROMPT_REPEAT}" =~ ^[1-9][0-9]*$ ]]; then
  echo "PROMPT_REPEAT must be a positive integer, got: ${PROMPT_REPEAT}" >&2
  exit 1
fi

case "${CACHE_PROMPT}" in
  true|false) ;;
  *)
    echo "CACHE_PROMPT must be true or false, got: ${CACHE_PROMPT}" >&2
    exit 1
    ;;
esac

if [[ -n "${PROMPT_FILE}" && ! -f "${PROMPT_FILE}" ]]; then
  echo "Prompt file not found: ${PROMPT_FILE}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}/responses" "${OUT_DIR}/rocm-smi"

if [[ -n "${PROMPT_FILE}" ]]; then
  prompt_args=(--rawfile prompt "${PROMPT_FILE}")
else
  prompt_args=(--arg prompt "Explain stale authorization cache bugs in a production SaaS application and give concrete tests.")
fi

prompt_filter='
  def repeated_prompt($text; $n):
    reduce range(0; $n) as $i
      (""; . + (if $i == 0 then "" else "\n\n" end) + $text);

  {
    prompt: repeated_prompt($prompt; $prompt_repeat),
    n_predict: $n_predict,
    temperature: 0,
    cache_prompt: $cache_prompt,
    stream: false
  }
'

sample_vram() {
  local iter="$1"
  local phase="$2"
  local ts raw

  ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  raw="${OUT_DIR}/rocm-smi/${iter}-${phase}.txt"
  rocm-smi --showmeminfo vram > "${raw}"

  awk -v iter="${iter}" -v phase="${phase}" -v ts="${ts}" '
    match($0, /GPU\[([0-9]+)\].*VRAM Total Used Memory \(B\): ([0-9]+)/, m) {
      printf("{\"iter\":%d,\"phase\":\"%s\",\"ts\":\"%s\",\"gpu\":%d,\"used_bytes\":%s}\n",
        iter, phase, ts, m[1], m[2])
    }
  ' "${raw}" >> "${OUT_DIR}/vram.jsonl"
}

request_once() {
  local iter="$1"
  local payload response

  payload="$(mktemp)"
  response="${OUT_DIR}/responses/response-$(printf '%04d' "${iter}").json"
  trap 'rm -f "${payload}"' RETURN

  jq -n "${prompt_args[@]}" \
    --argjson n_predict "${N_PREDICT}" \
    --argjson prompt_repeat "${PROMPT_REPEAT}" \
    --argjson cache_prompt "${CACHE_PROMPT}" \
    "${prompt_filter}" > "${payload}"

  curl -sS --max-time "${CURL_MAX_TIME}" "${BASE_URL%/}/completion" \
    -H 'Content-Type: application/json' \
    --data-binary @"${payload}" \
    | tee "${response}" >/dev/null

  jq -c --argjson iter "${iter}" --arg file "${response}" '
    {
      iter: $iter,
      file: $file,
      prompt_tokens: .timings.prompt_n,
      predicted_tokens: .timings.predicted_n,
      prompt_tok_s: .timings.prompt_per_second,
      decode_tok_s: .timings.predicted_per_second
    }
  ' "${response}" >> "${OUT_DIR}/requests.jsonl"
}

{
  echo "base_url=${BASE_URL}"
  echo "requests=${REQUESTS}"
  echo "n_predict=${N_PREDICT}"
  echo "prompt_file=${PROMPT_FILE:-inline}"
  echo "prompt_repeat=${PROMPT_REPEAT}"
  echo "cache_prompt=${CACHE_PROMPT}"
  echo "sleep_seconds=${SLEEP_SECONDS}"
} > "${OUT_DIR}/run.env"

sample_vram 0 before

for i in $(seq 1 "${REQUESTS}"); do
  sample_vram "${i}" before
  request_once "${i}"
  sample_vram "${i}" after
  sleep "${SLEEP_SECONDS}"
done

jq -sr '
  group_by(.gpu)[] |
  sort_by(.iter, .phase) as $rows |
  ($rows | map(select(.phase == "before" and .iter == 0))[0]) as $base |
  ($rows | map(select(.phase == "after"))[-1]) as $last |
  {
    gpu: $base.gpu,
    start_used_bytes: $base.used_bytes,
    final_used_bytes: $last.used_bytes,
    delta_bytes: ($last.used_bytes - $base.used_bytes),
    delta_mib: (($last.used_bytes - $base.used_bytes) / 1048576)
  }
' "${OUT_DIR}/vram.jsonl" | tee "${OUT_DIR}/vram-summary.jsonl"

echo "Results: ${OUT_DIR}"
