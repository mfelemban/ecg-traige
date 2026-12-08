#!/usr/bin/env bash
# Downloads all public datasets into $ROOT/raw (ROOT from argument or ECGTRIAGE_ROOT).
#   bash scripts/00_download.sh /scratch/ecgtriage [ptbxl ptbxl_plus genecg code15 cinc2020 chapman eik]
# Sizes (approx.): PTB-XL 3 GB, PTB-XL+ 1 GB, GenECG ~25-40 GB, CODE-15% 2.7 GB per part (4 parts by default),
# CinC 2020 subsets ~6 GB, Chapman 2.8 GB. All are open access (CC BY 4.0 / ODC-By); no login required.
set -euo pipefail
ROOT=${1:-${ECGTRIAGE_ROOT:?set ECGTRIAGE_ROOT or pass the root directory}}
shift || true
WHAT=${*:-"ptbxl ptbxl_plus genecg code15 cinc2020 chapman eik"}
CODE15_PARTS=${CODE15_PARTS:-"0 1 2 3"}
RAW=$ROOT/raw; mkdir -p "$RAW"; cd "$RAW"
has() { [[ " $WHAT " == *" $1 "* ]]; }

if has ptbxl; then
  echo "== PTB-XL (single zip; much faster than a recursive download of ~65,000 files)"
  if [ ! -f ptb-xl/ptbxl_database.csv ]; then
    wget -q --show-progress -c -O ptb-xl.zip https://physionet.org/content/ptb-xl/get-zip/1.0.3/
    unzip -q ptb-xl.zip && rm ptb-xl.zip
    mv ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 ptb-xl
  fi
fi
if has ptbxl_plus; then
  echo "== PTB-XL+ (reference features for measurement accuracy)"; mkdir -p ptb-xl-plus
  wget -q --show-progress -r -N -c -np -nH --cut-dirs=3 -P ptb-xl-plus https://physionet.org/files/ptb-xl-plus/1.0.1/features/
fi
if has genecg; then
  echo "== GenECG (Hugging Face: edcci/GenECG)"
  # huggingface_hub >= 1.0 renamed huggingface-cli to hf
  if command -v hf >/dev/null; then hf download edcci/GenECG --repo-type dataset --local-dir genecg --max-workers 8
  else huggingface-cli download edcci/GenECG --repo-type dataset --local-dir genecg; fi
  # unpack archives if the repository stores them zipped
  find genecg -name "*.zip" -exec sh -c 'unzip -q -n "$1" -d "$(dirname "$1")"' _ {} \;
fi
if has code15; then
  echo "== CODE-15% (Zenodo 4916206), parts: $CODE15_PARTS"; mkdir -p code15; cd code15
  wget -q --show-progress -c -O exams.csv "https://zenodo.org/records/4916206/files/exams.csv?download=1"
  for i in $CODE15_PARTS; do
    [ -f "exams_part$i.hdf5" ] && continue
    wget -q --show-progress -c -O "exams_part$i.zip" "https://zenodo.org/records/4916206/files/exams_part$i.zip?download=1"
    unzip -q -o "exams_part$i.zip" && rm "exams_part$i.zip"
  done
  cd ..
fi
if has cinc2020; then
  echo "== PhysioNet/CinC Challenge 2020 (CPSC, CPSC-Extra, INCART, Georgia only; PTB and PTB-XL deliberately excluded)"
  mkdir -p cinc2020
  for s in cpsc_2018 cpsc_2018_extra st_petersburg_incart georgia; do
    wget -q --show-progress -r -N -c -np -nH --cut-dirs=5 -P "cinc2020/$s" "https://physionet.org/files/challenge-2020/1.0.2/training/$s/"
  done
fi
if has chapman; then
  echo "== Chapman-Shaoxing (figshare collection 4560497)"; mkdir -p chapman
  python - <<'EOF'
import json, os, urllib.request
api = "https://api.figshare.com/v2"
def get(u): return json.load(urllib.request.urlopen(u))
want = {"ECGDataDenoised.zip", "Diagnostics.xlsx", "ConditionNames.xlsx", "RhythmNames.xlsx", "AttributesDictionary.xlsx"}
for art in get(f"{api}/collections/4560497/articles?page_size=100"):
    for f in get(f"{api}/articles/{art['id']}/files"):
        if f["name"] in want and not os.path.exists(f"chapman/{f['name']}"):
            print("  downloading", f["name"], f"{f['size']/1e9:.2f} GB")
            urllib.request.urlretrieve(f["download_url"], f"chapman/{f['name']}")
EOF
  [ -d chapman/ECGDataDenoised ] || unzip -q chapman/ECGDataDenoised.zip -d chapman/
fi
if has eik; then
  echo "== ECG-Image-Kit (cross-renderer test images)"
  [ -d ecg-image-kit ] || git clone --depth 1 https://github.com/alphanumericslab/ecg-image-kit
  echo "   create its environment once:  conda create -y -n eik python=3.10 && conda run -n eik pip install -r ecg-image-kit/codes/ecg-image-generator/requirements.txt"
fi
echo "done -> $RAW"
du -sh "$RAW"/* 2>/dev/null || true
