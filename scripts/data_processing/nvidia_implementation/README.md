# Convert Waymo TFRecords to Cosmos videos

`convert_waymo.py` reads Waymo Open Dataset segments, writes one 10 fps mp4 per camera, and adds a caption file for each segment.

Inspired by NVIDIA's [`convert_waymo.py`](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/scripts/convert_waymo.py).

## Input

The script reads from the paths you pass on the command line.

| Argument | Required | What it expects |
|---|---|---|
| `--input` | yes | S3 prefix that contains Waymo TFRecords named `segment-<id>_with_camera_labels.tfrecord` |
| `--captions` | yes | Captions file, `.csv` or `.json`, as an `s3://` path or a local path |
| `--output` | yes | S3 prefix or local directory for the converted segments |
| `--workers` | no | Segments processed at the same time. Default is vCPUs / 4 |
| `--tmp` | no | Local scratch directory. Default `/tmp/waymo` |
| `--limit` | no | Convert only the first N pending segments. Default `0` means all |

`--input` must be an `s3://` path. The sample id is taken from the TFRecord name, so `segment-123_4_5_with_camera_labels.tfrecord` becomes `123_4_5`. That id must match the captions file.

Captions format depends on the file extension:

- `.csv`: first row is sample ids, second row is captions, same layout as NVIDIA's `waymo_caption.csv`
- `.json`: `{"<sample_id>": "<caption>", ...}`

A segment with no matching caption is still converted. The script prints a warning and writes `caption` as `null`.

## Output

Each segment is written to `<output>/<sample_id>/`:

```
<output>/<sample_id>/
    pinhole_front.mp4
    pinhole_front_left.mp4
    pinhole_front_right.mp4
    pinhole_side_left.mp4
    pinhole_side_right.mp4
    caption.jsonl
```

`caption.jsonl` is one JSON line with `caption`, `view`, and `tag`. A segment is treated as finished once `caption.jsonl` exists, so rerunning the same command skips completed segments.

## Run on EC2

Use a `c6i.8xlarge` because the job is JPEG decoding and video encoding, and this instance has enough CPU cores for that.

The instance needs an IAM role that can list and read the input bucket and write to the output prefix. Keep the instance and the bucket in the same region.

On a fresh Ubuntu instance, from this folder:

```bash
bash setup.sh
source .venv/bin/activate
```

Test on two segments first:

```bash
python convert_waymo.py \
  --input    s3://my-bucket/waymo/downloads/ \
  --captions s3://my-bucket/waymo/waymo_caption.csv \
  --output   s3://my-bucket/waymo/input/ \
  --workers 2 --limit 2
```

Then run the full set:

```bash
python convert_waymo.py \
  --input    s3://my-bucket/waymo/downloads/ \
  --captions s3://my-bucket/waymo/waymo_caption.csv \
  --output   s3://my-bucket/waymo/input/ \
  --workers 8
```

If a segment fails, the error is printed and the key is written to `failed_keys.txt`. Rerun the same command to retry unfinished segments.
