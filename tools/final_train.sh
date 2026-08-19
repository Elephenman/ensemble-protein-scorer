#!/bin/bash
# final_train.sh — serial 5-fold final training (1 hidden layer x 32 units)
# Runs folds 0-4 one at a time to stay within the 8 GB machine's memory budget.
cd "A:/Data/ensemble-protein-scorer" || exit 1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY="C:/Users/叶泳峰/.workbuddy/binaries/python/envs/default/Scripts/python.exe"
: > data/train_final.log
for f in 0 1 2 3 4; do
  echo "[final] fold $f start $(date +%H:%M:%S)"
  "$PY" -u tools/train_cross_assay.py --fold "$f" --tag final \
        --n-hidden 1 --hidden 32 --max-rows 300000 \
        --epochs 800 --batch 8192 >> data/train_final.log 2>&1
  echo "[final] fold $f exit=$? $(date +%H:%M:%S)"
done
echo "[final] ALL FOLDS DONE $(date +%H:%M:%S)"
