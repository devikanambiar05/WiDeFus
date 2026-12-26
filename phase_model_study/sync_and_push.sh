#!/usr/bin/env bash
# Safe push for this repo. Run from anywhere inside the repo:  bash phase_model_study/sync_and_push.sh
#  1. refuses to run with uncommitted changes
#  2. refuses if our local commits touch anything outside phase_model_study/ (and the one
#     cloud workflow file Devika agreed to, .github/workflows/round1.yml)
#  3. pulls the latest remote with rebase, so Devika's new work comes in first
#  4. checks again, then pushes
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
# Kartikey works only in phase_model_study/, plus the cloud workflow file (agreed with Devika,
# 26 Dec 2026). Commits touching anything else are refused.
OWNED=(
    phase_model_study
    .github/workflows/round1.yml
)

if [ -n "$(git status --porcelain)" ]; then
    echo "Uncommitted changes. Commit or stash them first:"
    git status --short
    exit 1
fi

check_outside() {
    local outside excludes=()
    for p in "${OWNED[@]}"; do excludes+=(":(exclude)$p"); done
    outside="$(git diff --name-only "origin/$BRANCH...HEAD" -- . "${excludes[@]}")"
    if [ -n "$outside" ]; then
        echo "Your local commits change files outside phase_model_study/ and .github/workflows/round1.yml. Not pushing:"
        echo "$outside"
        exit 1
    fi
}

git fetch origin
check_outside
git pull --rebase origin "$BRANCH"
check_outside

if [ -z "$(git log "origin/$BRANCH..HEAD" --oneline)" ]; then
    echo "Nothing new to push."
    exit 0
fi
echo "Pushing these commits to origin/$BRANCH:"
git log "origin/$BRANCH..HEAD" --oneline
git push origin "$BRANCH"
