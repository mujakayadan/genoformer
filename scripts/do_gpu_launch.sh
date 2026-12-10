#!/usr/bin/env bash
# Bootstrap and launch Genoformer HGDP+1kG training on a DigitalOcean GPU Droplet.
#
# Usage:
#   ./scripts/do_gpu_launch.sh single   # 1x L40S / RTX 6000 Ada ($1.57/hr)
#   ./scripts/do_gpu_launch.sh fsdp     # 8x H100 ($35.28/hr)
#
# IMPORTANT: DigitalOcean bills GPU Droplets even when powered off.
# Copy out runs/ and destroy the Droplet immediately when finished.

set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MODE="${1:-single}"
CHROMS="${CHROMS:-20 21 22}"
LOCI="${LOCI:-65536}"

if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv sync --frozen --extra gpu

for c in $CHROMS; do
  out_dir="data/real_hgdp_1kg_chr${c}_scaled"
  if [[ ! -d "${out_dir}/train" ]]; then
    echo "Ingesting HGDP+1kG chr${c} (${LOCI} SNPs)..."
    uv run python scripts/prepare_hgdp_1kg.py \
      --chrom "${c}" \
      --loci "${LOCI}" \
      --min-maf 0.05 \
      --split \
      --out "${out_dir}"
  fi
done

case "$MODE" in
  single)
    uv run genoformer train --config configs/phase2_do_l40s_hgdp.toml
    ;;
  fsdp)
    NPROC="${NPROC:-8}"
    uv run torchrun --standalone --nproc_per_node="${NPROC}" \
      -m genoformer.train --config configs/phase2_fsdp_hgdp.toml
    ;;
  *)
    echo "Unknown mode: $MODE (expected 'single' or 'fsdp')" >&2
    exit 2
    ;;
esac
