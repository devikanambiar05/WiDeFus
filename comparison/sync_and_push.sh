#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
THEIRS="phase_model_study"

if [ -n "$(git status --porcelain)" ]; then
    echo "Uncommitted changes. Commit or stash first:"
    git status --short
    exit 1
fi

check_theirs() {
    local touched
    touched="$(git diff --name-only "origin/$BRANCH...HEAD" -- "$THEIRS")"
    if [ -n "$touched" ]; then
        echo "Your commits touch $THEIRS/. Not pushing:"
        echo "$touched"
        exit 1
    fi
}

git fetch origin
check_theirs
git pull --rebase origin "$BRANCH"
check_theirs

if [ -z "$(git log "origin/$BRANCH..HEAD" --oneline)" ]; then
    echo "Nothing new to push."
    exit 0
fi

git log "origin/$BRANCH..HEAD" --oneline
git push origin "$BRANCH"