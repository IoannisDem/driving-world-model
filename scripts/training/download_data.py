"""Download one Waymo camera view and its captions from S3 to local disk."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from config import load_training_env, s3_client


def read_splits(s3, bucket, prefix):
    response = s3.get_object(Bucket=bucket, Key=f"{prefix}/custom_waymo_split.json")
    return json.loads(response["Body"].read())


def sample_files(prefix, sample_id, view, split_dir):
    """Map the S3 keys of one sample to its local paths."""
    source = f"{prefix}/processed-data/{sample_id}"
    return {
        f"{source}/{view}.mp4": split_dir / "videos" / f"{sample_id}.mp4",
        f"{source}/caption.txt": split_dir / "metas" / f"{sample_id}.txt",
    }


def download_file(s3, bucket, key, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(bucket, key, str(path))


def download_files(s3, bucket, files, workers, desc):
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(download_file, s3, bucket, key, path) for key, path in files.items()]
        for future in tqdm(as_completed(futures), total=len(futures), desc=desc, unit="file"):
            future.result()


def download_data(bucket, prefix, output_dir, view="pinhole_front", workers=8):
    load_training_env()
    s3 = s3_client()
    for split, sample_ids in read_splits(s3, bucket, prefix).items():
        files = {}
        for sample_id in sample_ids:
            files.update(sample_files(prefix, sample_id, view, Path(output_dir) / split))
        print(f"{split}: downloading {len(sample_ids)} samples to {Path(output_dir) / split}")
        download_files(s3, bucket, files, workers, desc=split)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default=None, help="S3 bucket. Defaults to $S3_BUCKET.")
    parser.add_argument("--prefix", default=None, help="S3 prefix that contains custom_waymo_split.json and processed-data/. Defaults to $S3_PREFIX.")
    parser.add_argument(
        "--output-dir",
        default="datasets/waymo",
        help="Local folder that will receive training/ and validation/ with videos/ and metas/.",
    )
    parser.add_argument("--view", default="pinhole_front", help="Camera view to download.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel download threads.")
    return parser.parse_args()


def require_env(name):
    value = os.getenv(name)
    if not value:
        raise EnvironmentError(f"Missing required environment variable: {name}")
    return value


def main():
    load_training_env()
    args = parse_args()
    bucket = args.bucket or require_env("S3_BUCKET")
    prefix = (args.prefix or require_env("S3_PREFIX")).strip("/")
    download_data(bucket, prefix, args.output_dir, view=args.view, workers=args.workers)
    print(f"done: s3://{bucket}/{prefix} -> {args.output_dir}")


if __name__ == "__main__":
    main()
