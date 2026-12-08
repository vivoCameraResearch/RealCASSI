#!/usr/bin/env bash
# One-shot upload of the code repository to GitHub.
# Large assets (weights, RealCASSI-Benchmark, reconstructed HSIs) are excluded by
# .gitignore and distributed through the cloud disk; see README > Downloads.
# Usage: bash scripts/push_to_github.sh git@github.com:<user>/RealCASSI.git
set -e
cd "$(dirname "$0")/.."

REPO_URL=${1:?"usage: bash scripts/push_to_github.sh <repo-url>"}

git init
git add -A
git commit -m "RealCASSI: official code release" || echo "[info] nothing to commit"
git branch -M main
if git remote | grep -qx origin; then
    git remote set-url origin "$REPO_URL"
else
    git remote add origin "$REPO_URL"
fi
git push -u origin main
