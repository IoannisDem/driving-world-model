# Copy csv and json
wget https://raw.githubusercontent.com/nv-tlabs/Cosmos-Drive-Dreams/refs/heads/main/cosmos-drive-dreams-toolkits/assets/waymo_all.json
wget https://raw.githubusercontent.com/nv-tlabs/Cosmos-Drive-Dreams/refs/heads/main/cosmos-drive-dreams-toolkits/assets/waymo_caption.csv


# Copying the Waymo Open Dataset to S3

Copy the Waymo Open Dataset from Google Cloud Storage to S3 with `rclone`, run from a cloud VM (e.g. EC2) in the same region as your bucket.

This copy used `c6in.xlarge` because the job is limited by network throughput: rclone streams each file from Google through the instance to S3, and this instance has a high sustained network baseline. Keep the instance in the same region as the S3 bucket.

## Prerequisites

- Register and accept the license at https://waymo.com/open with the Google account you'll use.
- An S3 bucket, and a machine with write access to it (e.g. an EC2 instance with an IAM role allowing `s3:ListBucket`, `s3:PutObject`, `s3:GetObject`).
- A machine with a fast network connection.

## 1. Install

Install [rclone](https://rclone.org/install/) and the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install).

## 2. Authenticate

```bash
gcloud auth application-default login --no-launch-browser   # Google account with Waymo access
aws s3 ls s3://YOUR_BUCKET                                  # check AWS access (instance role or `aws configure`)
```

## 3. Configure rclone

Create `~/.config/rclone/rclone.conf`:

```ini
[gcs]
type = google cloud storage
env_auth = true

[s3]
type = s3
provider = AWS
env_auth = true
region = YOUR_REGION
```

## 4. Copy

Run inside `tmux` (or `screen`) so it survives disconnects:

```bash
rclone copy gcs:waymo_open_dataset_v_1_4_3/individual_files/training \
  s3:YOUR_BUCKET/waymo/training \
  --transfers 32 --checkers 16 --progress \
  --log-file rclone.log --log-level INFO
```

- `--transfers`: files copied in parallel (main speed control).
- `--checkers`: files compared in parallel to decide what to skip.
- Resumable: rerun the same command to skip files already copied.
- Repeat with `validation` / `testing` for the other splits.

Tip: test on a small subset first by adding `--include "segment-1001*"`.

## 5. Verify

```bash
rclone check gcs:waymo_open_dataset_v_1_4_3/individual_files/training \
  s3:YOUR_BUCKET/waymo/training --size-only
```

## Notes

- The source bucket is not Requester Pays, so there's no Google egress charge to you. Uploading to S3 is free; you pay for S3 storage and VM time.
- Terminate the VM when finished.