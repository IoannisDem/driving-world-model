# Post-process Waymo data for training

These scripts prepare the converted Waymo data on S3 so `scripts/training/download_data.py` can download it.

Run them after conversion has written `processed-data/<sample_id>/caption.jsonl`.

## What each script does

1. `write_split_ids.py` lists the raw TFRecords and writes `waymo_split.json`.
2. `write_custom_split.py` reads that file and writes a random 950/50 `custom_waymo_split.json`.
3. `write_caption_txt.py` reads each `caption.jsonl` and writes `caption.txt` next to it.

## Input

The scripts expect this S3 layout under the prefix you pass in:

```
data/training/segment-<id>_with_camera_labels.tfrecord
data/validation/segment-<id>_with_camera_labels.tfrecord
processed-data/<id>/caption.jsonl
```

AWS credentials must be able to list, read, and write that prefix. Python needs `boto3`.

## Output

```
waymo_split.json
custom_waymo_split.json
processed-data/<id>/caption.txt
```

Training uses `custom_waymo_split.json` and the `caption.txt` files.

## Run

From the repo root, pass the S3 prefix:

```bash
bash scripts/post_process/run.sh s3://my-bucket/waymo/raw
```
