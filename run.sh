#!/usr/bin/env bash
# Run from the repository root in an activated Python 3.12 environment.
set -euo pipefail

data="${1:-Данные_для_кандидатов(1)}"
tiny="${TINY_MODEL:-cointegrated/rubert-tiny2}"
base="${BASE_MODEL:-ai-forever/ruBert-base}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-7}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-7}"

variant="${2:-v6}"
case "$variant" in
    v1) epochs=0 ;;
    v2|v3) epochs=1 ;;
    v4|v5) epochs=2 ;;
    v6|v7) epochs=3 ;;
    *) echo "Unknown variant: $variant" >&2; exit 2 ;;
esac
python train_classic.py --data "$data"
if [[ "$variant" != v1 && "$variant" != v2 ]]; then
    python train_classic.py --data "$data" --full
fi

# Keep the original five-epoch learning-rate schedule for early checkpoints.
CUDA_VISIBLE_DEVICES="" python train_bert.py --data "$data" --model "$tiny" --output runs/tiny \
    --epochs 5 --stop-after 2 --lr 0.00015 --batch 48 --length 160 --freeze
python train_bert.py --data "$data" --model "$tiny" --output runs/tiny2 \
    --epochs 5 --stop-after 3 --lr 0.00012 --batch 48 --length 192 --seed 137 --normalize

if (( epochs > 0 )); then
    python train_bert.py --data "$data" --model "$base" --output runs/base \
        --epochs 3 --stop-after "$epochs" --lr 0.000025 --head-lr 0.0003 --batch 12 --length 160 --freeze
fi
python evaluate.py --data "$data" --variant "$variant"
