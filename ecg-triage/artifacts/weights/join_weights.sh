#!/usr/bin/env bash
# Rebuild the model weights from the 20 MB parts (GitHub file-size limit) and verify their SHA-256.
#   bash weights/join_weights.sh        (works from any directory)
set -euo pipefail
cd "$(dirname "$0")"
for e in final_nogenecg ptbxl_only three_src_noaug; do
  mkdir -p runs/$e; cat parts/$e.pt.part* > runs/$e/best.pt
done
cat parts/xresnet1d101.pt.part* > xresnet1d101.pt
cd ..
grep '\./weights/.*\.pt$' CHECKSUMS.sha256 | sha256sum -c -
echo "weights rebuilt and verified"
