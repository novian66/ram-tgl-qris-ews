#!/usr/bin/env bash
set -euo pipefail

echo "========================================================================"
echo " RAM-TGL QRIS Fraud EWS — Full Reproducibility & Verification Suite"
echo "========================================================================"

echo "[Step 1/4] Running 5-seed RAM-TGL pipeline & stress tests..."
python3 experiments/run_real_qris_pipeline.py

echo "[Step 2/4] Exporting cluster scores, window sensitivity, & CPU runtime..."
python3 experiments/export_real_plot_data.py

echo "[Step 3/4] Regenerating 600-DPI publication figures..."
python3 src/generate_experiment_plots.py

echo "[Step 4/4] Running causality, UU PDP privacy, & metric verification..."
python3 experiments/verify_causality_and_repro.py

echo "========================================================================"
echo " DONE! All tables (results/real_v1/) and figures (figures/) verified."
echo "========================================================================"
