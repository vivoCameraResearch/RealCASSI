#!/usr/bin/env bash
# Sync generated RealCASSI-Benchmark inputs and official results into the release package.
# Usage: bash scripts/sync_benchmark_to_release.sh [release_root]  (default: ../release)
set -e
cd "$(dirname "$0")/.."
REPO_ROOT=$(pwd)

SRC="$REPO_ROOT/data/KAIST_512_Test"
RELEASE_ROOT=${1:-"$REPO_ROOT/../release"}
DST="$RELEASE_ROOT/RealCASSI-Benchmark"
OURS="$RELEASE_ROOT/ours_results/benchmark"

mkdir -p "$DST/meas" "$DST/label_deg"

# (1) fixed benchmark inputs
cp "$SRC"/meas/*.mat "$DST/meas/"
cp "$SRC"/label_deg/*.mat "$DST/label_deg/"
cp "$SRC"/mask_deg.mat "$SRC"/benchmark.json "$DST/"

# (2) official RealCASSI-Benchmark results (metrics + figures + diagnostics)
rm -rf "$OURS"
mkdir -p "$OURS" "$OURS/diagnostics"
cp "$REPO_ROOT"/results/paper_degraded/metrics_all_pkl.txt \
   "$REPO_ROOT"/results/paper_degraded/metrics_per_scene.txt \
   "$REPO_ROOT"/results/paper_degraded/failed_checkpoints.txt "$OURS/"
cp -r "$REPO_ROOT"/results/paper_degraded/Final "$OURS/Final"
cp -r "$REPO_ROOT"/results/paper_degraded/diagnostics/realcassi "$OURS/diagnostics/realcassi"

echo "[Done] Synced RealCASSI-Benchmark inputs and results to:"
echo "  $DST"
echo "  $OURS"
