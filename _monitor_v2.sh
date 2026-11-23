#!/bin/bash
LOG=/root/CAPC-CG-Project-06/07_incremental_learning_qwen3_time/logs/domain_train_qwen3_4b_v2.log
RES=/root/CAPC-CG-Project-06/07_incremental_learning_qwen3_time/results/domain
echo "=== TIME ==="; date '+%F %T'
echo "=== PROC ==="; ps aux | grep run_07_continual | grep -v grep | wc -l
echo "=== DONE METHODS ==="
for m in frozen_stage1 sequential_ft ewc clean_replay_b120 cumulative_joint joint; do
  d="$RES/qwen3_4b__${m}__clean_gold__n6__s42"
  if [ -f "$d/continual_summary.json" ]; then echo "$m: DONE"; else echo "$m: pending/files=$(ls "$d" 2>/dev/null | wc -l)"; fi
done
echo "=== LOG TAIL ==="
tr '\r' '\n' < "$LOG" | grep -v '^$' | tail -3
echo "=== GPU ==="; nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader
echo "=== ERR CHECK ==="; grep -aiE 'Traceback|CUDA error|CUDA unknown|CUDA out of memory|Killed' "$LOG" | tail -3 || true
