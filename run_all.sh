#!/usr/bin/env bash
# Runs the full replication. Data is bundled in ./data - no configuration needed.
set -u
mkdir -p outputs
for s in 01_data_analysis 02_model_benchmark 04_distribution_shift \
         05_feature_importance 03_resampling 06_final_model; do
    echo "=== $s  ($(date +%H:%M:%S)) ==="
    python3 -u "$s.py" > "outputs/log_${s:0:2}.txt" 2>&1 \
        && echo "    ok" || echo "    FAILED - see outputs/log_${s:0:2}.txt"
done
echo "=== all done ($(date +%H:%M:%S)) ==="
