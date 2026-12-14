#!/usr/bin/env bash
set -euo pipefail

repo="${REPO:-/opt/deepseek-v41/historical-projects/deepseek-v4-v620-llamacpp}"
remote="${REMOTE:-gitea}"
branch="${BRANCH:-main}"
today="$(date -u +%F)"
since="${SINCE:-$(date -u -d '1 day ago' +%F)}"
report_dir="$repo/docs/upstream-watch-qwen38-flash-next"
report="$report_dir/$today.md"
lock_file="$repo/.git/watch-qwen38-flash-next.lock"
github_api="${GITHUB_API:-https://api.github.com}"
hf_api="${HF_API:-https://huggingface.co/api/models}"

# Tracking two independent release gates for Qwen3.8-Flash-Next (125B-A6B,
# Qwen4-preview hybrid attention: Gated DeltaNet + QSA) on the V620/gfx1030
# stack:
#   1. Weight availability on Hugging Face (base safetensors + Unsloth GGUF).
#   2. Kernel/runtime support for the new ops (QSA has no llama.cpp or
#      vllm-rdna2 support as of 2026-08-26; Gated DeltaNet landed CPU/CUDA/
#      Metal only via ggml-org/llama.cpp#19504, no HIP path yet).

hf_repos=(
  "Qwen/Qwen3.8-Flash-Next"
  "unsloth/Qwen3.8-Flash-Next-GGUF"
)

watched_prs=(
  "ggml-org/llama.cpp#19504"
  "ggml-org/llama.cpp#27742"
  "edwinbrowwn/llama.cpp-rdna2#29"
)

queries=(
  "repo:ggml-org/llama.cpp is:pr updated:>=$since Qwen3.8-Flash-Next OR QSA OR qwen4 OR qwen4exp OR \"gated delta\""
  "repo:ggml-org/llama.cpp is:issue updated:>=$since Qwen3.8-Flash-Next OR QSA OR qwen4 OR qwen4exp"
  "repo:vllm-project/vllm is:pr updated:>=$since Qwen3.8-Flash-Next OR QSA OR qwen4 OR qwen4exp OR \"gated delta net\""
  "repo:vllm-project/vllm is:issue updated:>=$since Qwen3.8-Flash-Next OR QSA OR qwen4 OR qwen4exp"
)

exec 9>"$lock_file"
flock -n 9 || exit 0

cd "$repo"

if [[ "$(git rev-parse --show-toplevel)" != "$repo" ]]; then
  echo "Refusing to run outside expected repository: $repo" >&2
  exit 1
fi

mkdir -p "$report_dir"
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT

github_curl() {
  local url="$1"
  local -a headers=(-H "Accept: application/vnd.github+json" -H "X-GitHub-Api-Version: 2022-11-28")
  if [[ -n "${GITHUB_TOKEN:-}" ]]; then
    headers+=(-H "Authorization: Bearer ${GITHUB_TOKEN}")
  fi
  curl -fsSL "${headers[@]}" "$url"
}

urlencode() {
  jq -rn --arg value "$1" '$value | @uri'
}

pr_url() {
  printf '%s/repos/%s/pulls/%s' "$github_api" "$1" "$2"
}

search_url() {
  printf '%s/search/issues?q=%s&sort=updated&order=desc&per_page=20' "$github_api" "$(urlencode "$1")"
}

hf_model_url() {
  printf '%s/%s' "$hf_api" "$1"
}

{
  echo "# Qwen3.8-Flash-Next Watch $today"
  echo
  echo "Scope: non-disruptive source/weight scan only. Does not download weights,"
  echo "build images, start containers, or touch GPUs."
  echo
  echo "Lookback: PRs/issues updated since $since UTC."
  echo
  echo "## Hugging Face Weight Availability"
  echo
  echo "| Repo | Last Modified | GGUF Files | Safetensors Files | Total Siblings |"
  echo "| --- | --- | --- | --- | --- |"

  for hf_repo in "${hf_repos[@]}"; do
    if json="$(curl -fsSL "$(hf_model_url "$hf_repo")" 2>/dev/null)"; then
      last_mod="$(jq -r '.lastModified // "unknown"' <<<"$json")"
      gguf_count="$(jq -r '[.siblings[]?.rfilename | select(endswith(".gguf"))] | length' <<<"$json")"
      st_count="$(jq -r '[.siblings[]?.rfilename | select(endswith(".safetensors"))] | length' <<<"$json")"
      total="$(jq -r '.siblings | length' <<<"$json")"
      printf '| `%s` | %s | %s | %s | %s |\n' "$hf_repo" "$last_mod" "$gguf_count" "$st_count" "$total"
    else
      printf '| `%s` | error | unknown | unknown | HF API request failed |\n' "$hf_repo"
    fi
  done

  echo
  echo "## Watched PRs (kernel/op support)"
  echo
  echo "| PR | State | Updated | Head | Mergeable | Title |"
  echo "| --- | --- | --- | --- | --- | --- |"

  for item in "${watched_prs[@]}"; do
    repo_name="${item%%#*}"
    number="${item##*#}"
    if json="$(github_curl "$(pr_url "$repo_name" "$number")" 2>/dev/null)"; then
      jq -r --arg repo "$repo_name" '
        [
          ("[\($repo)#\(.number)](\(.html_url))"),
          .state,
          .updated_at,
          "\(.head.repo.full_name):\(.head.ref)@\(.head.sha[0:12])",
          ((.mergeable // "unknown") | tostring),
          (.title | gsub("\\|"; "\\|"))
        ] | @tsv
      ' <<<"$json" | awk -F '\t' '{ printf "| %s | %s | %s | `%s` | %s | %s |\n", $1, $2, $3, $4, $5, $6 }'
    else
      printf '| %s | error | unknown | unknown | unknown | GitHub request failed |\n' "$item"
    fi
  done

  echo
  echo "## Keyword Scans"

  for query in "${queries[@]}"; do
    echo
    echo "### \`$query\`"
    echo
    if json="$(github_curl "$(search_url "$query")" 2>/dev/null)"; then
      count="$(jq -r '.total_count // 0' <<<"$json")"
      echo "Total matches: $count"
      echo
      if [[ "$count" == "0" ]]; then
        echo "No matching updated items."
      else
        echo "| Item | Updated | Title |"
        echo "| --- | --- | --- |"
        jq -r '
          .items[] |
          [
            ("[\(.repository_url | split("/repos/")[1])#\(.number)](\(.html_url))"),
            .updated_at,
            (.title | gsub("\\|"; "\\|"))
          ] | @tsv
        ' <<<"$json" | awk -F '\t' '{ printf "| %s | %s | %s |\n", $1, $2, $3 }'
      fi
    else
      echo "GitHub search failed."
    fi
  done

  echo
  echo "## Triage Notes"
  echo
  echo "- Promote nothing from this report automatically."
  echo "- GGUF weights ready (Unsloth) + QSA/GatedDeltaNet HIP kernel support merged"
  echo "  are both required before an actual run attempt on the V620 stack makes sense."
  echo "- GPU benchmark windows remain explicit; this cron is source/weight-watch only."
} > "$tmp"

if [[ ! -f "$report" ]] || ! cmp -s "$tmp" "$report"; then
  mv "$tmp" "$report"
else
  rm -f "$tmp"
fi

git add "$report_dir" >/dev/null

if ! git diff --cached --quiet; then
  git commit -m "Qwen3.8-Flash-Next upstream watch $today"
fi

git push "$remote" "$branch"
