#!/bin/bash
model=/d/models/dolphin-mixtral-8x22b-q2k-local/dolphin-2.9.2-mixtral-8x22b-Q2_K.gguf
export TENSORHIVE_STATIC_PER_LAYER=3 TENSORHIVE_EXPERT_GPU_MB=20480 TENSORHIVE_TOPK_DECODE=1 TENSORHIVE_NO_EOS_STOP=1
for cfg in zc arena zc arena; do
  if [ $cfg = arena ]; then export TENSORHIVE_RAMTIER=1; else export TENSORHIVE_RAMTIER=0; fi
  ./target/release/tensorhive.exe bench --model $model --prompt "Write a story about a dragon" --tokens 48 --ctx 2048 > abba_$cfg.log 2>&1
  tok=$(grep -oP '= \K[\d.]+(?= tok/s)' abba_$cfg.log | tail -1)
  fill=$(grep -oP 'static-moe\] .* in \K[\d.]+(?=s)' abba_$cfg.log | tail -1)
  tier=$(grep -oP 'ramtier\] .* in \K[\d.]+(?=s)' abba_$cfg.log | tail -1)
  echo "$cfg: ${tok}tok/s fill=${fill}s tier=${tier}s"
done
