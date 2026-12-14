#!/usr/bin/env bash
set -euo pipefail

ADVISORS="${ADVISORS:-deepseek}"
TASK_FILE="${TASK_FILE:-}"
TASK="${TASK:-}"
CONTEXT_FILES="${CONTEXT_FILES:-}"
OUT_DIR="${OUT_DIR:-results/advisors/$(date -u +%Y%m%dT%H%M%SZ)}"
MAX_CONTEXT_CHARS="${MAX_CONTEXT_CHARS:-50000}"
N_PREDICT="${N_PREDICT:-1200}"
TEMPERATURE="${TEMPERATURE:-0}"
TIMEOUT="${TIMEOUT:-600}"

DEEPSEEK_PROVIDER="${DEEPSEEK_PROVIDER:-llamacpp}"
DEEPSEEK_BASE_URL="${DEEPSEEK_BASE_URL:-http://127.0.0.1:8094}"
DEEPSEEK_MODEL="${DEEPSEEK_MODEL:-deepseek-v4-flash}"

QWEN_PROVIDER="${QWEN_PROVIDER:-openai}"
QWEN_BASE_URL="${QWEN_BASE_URL:-}"
QWEN_MODEL="${QWEN_MODEL:-qwen}"
QWEN_TARGET="${QWEN_TARGET:-qwen3-27b-text}"

mkdir -p "${OUT_DIR}"

if [ -n "${TASK_FILE}" ]; then
  if [ ! -f "${TASK_FILE}" ]; then
    echo "TASK_FILE not found: ${TASK_FILE}" >&2
    exit 1
  fi
  TASK="$(cat "${TASK_FILE}")"
fi

if [ -z "${TASK}" ]; then
  echo "Set TASK or TASK_FILE." >&2
  exit 1
fi

context=""
for file in ${CONTEXT_FILES}; do
  if [ ! -f "${file}" ]; then
    echo "Context file not found: ${file}" >&2
    exit 1
  fi
  context+=$'\n\n'
  context+="===== ${file} ====="
  context+=$'\n'
  context+="$(sed -n "1,1200p" "${file}")"
done

if [ "${#context}" -gt "${MAX_CONTEXT_CHARS}" ]; then
  context="${context:0:${MAX_CONTEXT_CHARS}}"
  context+=$'\n\n[context truncated by MAX_CONTEXT_CHARS]\n'
fi

prompt="$(cat <<EOF
${TASK}

Context:
${context}
EOF
)"

call_llamacpp() {
  local name="$1"
  local base_url="$2"
  local out_json="${OUT_DIR}/${name}.json"
  local out_txt="${OUT_DIR}/${name}.md"

  jq -n \
    --arg prompt "${prompt}" \
    --argjson n_predict "${N_PREDICT}" \
    --argjson temperature "${TEMPERATURE}" \
    '{prompt:$prompt,n_predict:$n_predict,temperature:$temperature,cache_prompt:false,stream:false}' \
    | curl -sS --max-time "${TIMEOUT}" "${base_url%/}/completion" \
      -H 'Content-Type: application/json' \
      -d @- \
    | tee "${out_json}" \
    | jq -r '.content // .response // .text // .' > "${out_txt}"

  echo "${name}: ${out_txt}"
}

call_openai() {
  local name="$1"
  local base_url="$2"
  local model="$3"
  local out_json="${OUT_DIR}/${name}.json"
  local out_txt="${OUT_DIR}/${name}.md"

  if [ -z "${base_url}" ]; then
    echo "${name}: base URL is not set; skipping" >&2
    return 0
  fi

  jq -n \
    --arg model "${model}" \
    --arg prompt "${prompt}" \
    --argjson max_tokens "${N_PREDICT}" \
    --argjson temperature "${TEMPERATURE}" \
    '{model:$model,messages:[{role:"user",content:$prompt}],max_tokens:$max_tokens,temperature:$temperature,stream:false}' \
    | curl -sS --max-time "${TIMEOUT}" "${base_url%/}/v1/chat/completions" \
      -H 'Content-Type: application/json' \
      -d @- \
    | tee "${out_json}" \
    | jq -r '.choices[0].message.content // .choices[0].text // .' > "${out_txt}"

  echo "${name}: ${out_txt}"
}

call_medrag() {
  local name="$1"
  local base_url="$2"
  local target="$3"
  local out_json="${OUT_DIR}/${name}.json"
  local out_txt="${OUT_DIR}/${name}.md"

  if [ -z "${base_url}" ]; then
    echo "${name}: base URL is not set; skipping" >&2
    return 0
  fi

  jq -n \
    --arg system "You are a concise code-review advisor for AMD ROCm/HIP kernel work. Ignore medical RAG context unless explicitly provided." \
    --arg prompt "${prompt}" \
    --arg target "${target}" \
    --argjson n_predict "${N_PREDICT}" \
    --argjson temperature "${TEMPERATURE}" \
    '{system:$system,messages:[{role:"user",content:$prompt}],collectionname:null,all_collections:true,topk:1,temperature:$temperature,n_predict:$n_predict,llm_target:$target,non_medical_image_mode:false,imageurl:null}' \
    | curl -sS --max-time "${TIMEOUT}" "${base_url%/}/api/chat" \
      -H 'Content-Type: application/json' \
      -d @- \
    | tee "${out_json}" \
    | jq -r '.text // .content // .response // .' > "${out_txt}"

  echo "${name}: ${out_txt}"
}

for advisor in ${ADVISORS}; do
  case "${advisor}" in
    deepseek)
      case "${DEEPSEEK_PROVIDER}" in
        llamacpp) call_llamacpp deepseek "${DEEPSEEK_BASE_URL}" ;;
        openai) call_openai deepseek "${DEEPSEEK_BASE_URL}" "${DEEPSEEK_MODEL}" ;;
        medrag) call_medrag deepseek "${DEEPSEEK_BASE_URL}" "${QWEN_TARGET}" ;;
        *) echo "Unknown DEEPSEEK_PROVIDER=${DEEPSEEK_PROVIDER}" >&2; exit 1 ;;
      esac
      ;;
    qwen)
      case "${QWEN_PROVIDER}" in
        llamacpp) call_llamacpp qwen "${QWEN_BASE_URL}" ;;
        openai) call_openai qwen "${QWEN_BASE_URL}" "${QWEN_MODEL}" ;;
        medrag) call_medrag qwen "${QWEN_BASE_URL}" "${QWEN_TARGET}" ;;
        *) echo "Unknown QWEN_PROVIDER=${QWEN_PROVIDER}" >&2; exit 1 ;;
      esac
      ;;
    *)
      echo "Unknown advisor: ${advisor}" >&2
      exit 1
      ;;
  esac
done

