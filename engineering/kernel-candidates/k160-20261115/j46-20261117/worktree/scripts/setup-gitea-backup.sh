#!/usr/bin/env bash
set -euo pipefail

REPO_NAME="${REPO_NAME:-deepseek-v4-v620-kernel-lab}"
REMOTE_NAME="${REMOTE_NAME:-gitea}"
BRANCH="${BRANCH:-$(git branch --show-current)}"
GITEA_URL="${GITEA_URL:-}"
GITEA_TOKEN="${GITEA_TOKEN:-}"
GITEA_OWNER="${GITEA_OWNER:-}"
GITEA_REMOTE_URL="${GITEA_REMOTE_URL:-}"
PUSH="${PUSH:-1}"
PUSH_REF="${PUSH_REF:-}"

if [ -z "${BRANCH}" ]; then
  echo "Could not determine current git branch. Set BRANCH explicitly." >&2
  exit 1
fi

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "Run this script from inside the kernel lab git checkout." >&2
  exit 1
fi

if [ -n "${GITEA_URL}" ] && [ -n "${GITEA_TOKEN}" ]; then
  api_owner_path="user/repos"
  if [ -n "${GITEA_OWNER}" ]; then
    api_owner_path="orgs/${GITEA_OWNER}/repos"
  fi

  echo "Ensuring Gitea repo ${REPO_NAME} exists via ${GITEA_URL%/}/api/v1/${api_owner_path}"
  create_payload="$(jq -n --arg name "${REPO_NAME}" '{name:$name, private:true, auto_init:false}')"
  http_code="$(curl -sS -o /tmp/gitea-create-repo.json -w '%{http_code}' \
    -H "Authorization: token ${GITEA_TOKEN}" \
    -H "Content-Type: application/json" \
    -d "${create_payload}" \
    "${GITEA_URL%/}/api/v1/${api_owner_path}")"

  if [ "${http_code}" != "201" ] && [ "${http_code}" != "409" ]; then
    cat /tmp/gitea-create-repo.json >&2
    echo "Gitea repo create failed with HTTP ${http_code}" >&2
    exit 1
  fi
fi

if [ -z "${GITEA_REMOTE_URL}" ]; then
  echo "Set GITEA_REMOTE_URL, for example: git@gitea.example:m/${REPO_NAME}.git" >&2
  exit 1
fi

if git remote get-url "${REMOTE_NAME}" >/dev/null 2>&1; then
  git remote set-url "${REMOTE_NAME}" "${GITEA_REMOTE_URL}"
else
  git remote add "${REMOTE_NAME}" "${GITEA_REMOTE_URL}"
fi

git remote -v | sed -n "/^${REMOTE_NAME}[[:space:]]/p"

if [ "${PUSH}" = "1" ]; then
  if [ -n "${PUSH_REF}" ]; then
    git push "${REMOTE_NAME}" "HEAD:${PUSH_REF}"
  else
    git push -u "${REMOTE_NAME}" "${BRANCH}"
  fi
  git push "${REMOTE_NAME}" --tags
else
  echo "PUSH=0 set; remote configured but nothing pushed."
fi
