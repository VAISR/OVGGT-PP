#!/bin/bash
# Download the StreamVGGT checkpoint (used by OVGGT++) and the SALAD checkpoint (loop closure in LHOB).
set -e
mkdir -p ckpt
wget -c https://huggingface.co/lch01/StreamVGGT/resolve/main/checkpoints.pth -O ckpt/checkpoints.pth
wget -c https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt -O ckpt/dino_salad.ckpt
