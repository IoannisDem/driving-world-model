#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"
BASE="${1%/}"

python write_split_ids.py "${BASE}/data"
python write_custom_split.py "${BASE}/waymo_split.json"
python write_caption_txt.py "${BASE}/processed-data"
