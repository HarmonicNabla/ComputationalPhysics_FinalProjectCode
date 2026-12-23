#!/usr/bin/env bash
# ==============================================================================
# Full End-to-End Pipeline Runner (Linux / macOS)
# ==============================================================================
# Runs the entire audited simulation pipeline from scratch:
#   1. Environment & dependency check (python3, gcc, ffmpeg, Python packages)
#   2. Standalone 8-test verification suite (validate.py)
#   3. Three independent globular-cluster merger seeds (42, 44, 46)
#   4. 3D SPH star-collision replays (N = 7,500 pts/star) for seed 46
#   5. Full-HD 1080p 3D movie with embedded SPH collision pop-ups
#
# Usage:
#   chmod +x run_all.sh
#   ./run_all.sh
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "======================================================================"
echo " Globular Cluster Merger + 3D SPH Collision Pipeline (Linux / macOS)"
echo "======================================================================"

echo "[1/5] Checking dependencies..."
for cmd in python3 gcc ffmpeg; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "ERROR: Required tool '$cmd' not found on PATH." >&2
        exit 1
    fi
done

python3 -c "import numpy, scipy, matplotlib, PIL" 2>/dev/null || {
    echo "ERROR: Missing Python packages. Install with:" >&2
    echo "  pip install numpy scipy matplotlib pillow" >&2
    exit 1
}
echo "  All required tools and Python packages found."

echo ""
echo "[2/5] Running standalone verification suite (validate.py)..."
python3 -u validate.py

echo ""
echo "[3/5] Running three independent cluster merger seeds (42, 44, 46)..."
python3 -u simulate.py config_seed42.txt --cluster-only
python3 -u simulate.py config_seed44.txt --cluster-only
python3 -u simulate.py config_seed46.txt --cluster-only

echo ""
echo "[4/5] Replaying all detected seed-46 collisions in 3D SPH (N = 7,500)..."
python3 -u simulate.py config_seed46.txt --replay-only

echo ""
echo "[5/5] Rendering Full-HD 1080p 3D movie with embedded SPH pop-ups..."
python3 -u make_movie.py m30_seed46 --max-popups 10

echo ""
echo "======================================================================"
echo " Pipeline complete!"
echo "   Data outputs : $SCRIPT_DIR/output/"
echo "   Final movie  : $SCRIPT_DIR/output/movie_m30_seed46.mp4"
echo "======================================================================"
