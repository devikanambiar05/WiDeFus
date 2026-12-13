#!/usr/bin/env bash
# Safe push for this repo. Run from anywhere inside the repo:  bash phase_model_study/sync_and_push.sh
#  1. refuses to run with uncommitted changes
#  2. refuses if our local commits touch anything outside phase_model_study/
#  3. pulls the latest remote with rebase, so Devika's new work comes in first
#  4. checks again, then pushes
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
OURS="phase_model_study"

if [ -n "$(git status --porcelain)" ]; then
    echo "Uncommitted changes. Commit or stash them first:"
    git status --short
    exit 1
fi

check_outside() {
    local outside
    outside="$(git diff --name-only "origin/$BRANCH...HEAD" -- . ":(exclude)$OURS")"
    if [ -n "$outside" ]; then
        echo "Your local commits change files outside $OURS/. Not pushing:"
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
