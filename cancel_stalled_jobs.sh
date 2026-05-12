#!/bin/bash
# Cancel all stalled Basic SLA jobs that have been queued for hours
cd /datadisk/t-zeyihuang/hamer_clean

experiments=(
  hamer_clean_full_w128c16_h200b_v12_d
  hamer_clean_full_w128c16_a100_v12
  hamer_clean_full_w128c16_a100_v11e_lowlr
  hamer_clean_full_w128c16_a100_v11c_10k
  hamer_clean_full_w128c16_h100_v11e_lowlr
  hamer_clean_full_w128c16_h100_v11c_10k
  hamer_clean_full_w128c16_h100_v12
  hamer_clean_full_w128c16_nca100_v11e_lowlr
  hamer_clean_full_w128c16_nca100_v11c_10k
  hamer_clean_full_w128c16_nca100_v12
)

for exp in "${experiments[@]}"; do
  echo "Cancelling: $exp"
  amlt cancel "$exp" --yes
done

echo "Done."
