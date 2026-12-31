# Train Cosmos-Predict2.5 on Waymo

This folder downloads one camera view of the processed Waymo data and LoRA-trains `nvidia/Cosmos-Predict2.5-2B`.

Run it after post-processing has written `custom_waymo_split.json` and `caption.txt`.

## Input

`download_data.py` reads from S3:

```
s3://<bucket>/<prefix>/custom_waymo_split.json
s3://<bucket>/<prefix>/processed-data/<id>/pinhole_front.mp4
s3://<bucket>/<prefix>/processed-data/<id>/caption.txt
```

`--bucket` and `--prefix` default to `S3_BUCKET` and `S3_PREFIX` in `scripts/training/.env`.

`train.py` then reads the local folder from `train_data_dir` in `config.yaml`:

```
datasets/waymo/training/videos/<id>.mp4
datasets/waymo/training/metas/<id>.txt
```

Each video needs at least `num_frames` frames. The default is 29.

## Output

Download writes:

```
datasets/waymo/training/videos/
datasets/waymo/training/metas/
datasets/waymo/validation/videos/
datasets/waymo/validation/metas/
```

Training writes LoRA weights to `output_dir` in `config.yaml`, and uploads checkpoints to `s3_output_uri/<timestamp>/`.

## Setup

Create `scripts/training/.env` with:

```
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_DEFAULT_REGION=...
S3_BUCKET=...
S3_PREFIX=...
HF_TOKEN=...
WANDB_API_KEY=...
```

Accept the Cosmos-Predict2.5 license on Hugging Face before using `HF_TOKEN`.

Install the training packages:

```bash
pip install -r scripts/training/requirements.txt
```

## Run

From the repo root:

```bash
python scripts/training/download_data.py
accelerate launch --multi_gpu --num_processes 8 scripts/training/train.py --config scripts/training/config.yaml
```

`--num_processes` is the number of GPUs on the machine. Each GPU needs 80 GB of memory. `config.yaml` is written for 8 GPUs. Pass a different YAML file with `--config` if needed.
