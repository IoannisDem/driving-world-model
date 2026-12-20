"""Load Waymo manifest and TFRecord listings from S3."""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import boto3
from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class S3Path:
    bucket: str
    key: str


@dataclass
class WaymoS3Paths:
    json_path: str
    data_path: str


@dataclass
class WaymoS3Data:
    clip_ids: list[str]
    training_tfrecords: list[str]
    validation_tfrecords: list[str]


@dataclass
class DatasetComparison:
    missing_from_s3: list[str]
    missing_from_manifest: list[str]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Load Waymo clip IDs and TFRecord listings from S3."
    )
    parser.add_argument(
        "--json-path",
        default=None,
        help="S3 path of waymo_all.json. Defaults to s3://$S3_BUCKET/$S3_PREFIX/waymo_all.json.",
    )
    parser.add_argument(
        "--data-path",
        default=None,
        help="S3 path that contains training/ and validation/. Defaults to s3://$S3_BUCKET/$S3_PREFIX/data.",
    )
    return parser.parse_args()


def require_env(name):
    value = os.getenv(name)
    if not value:
        raise EnvironmentError(f"Missing required environment variable: {name}")
    return value


def default_s3_paths():
    bucket = require_env("S3_BUCKET")
    prefix = require_env("S3_PREFIX").strip("/")
    return WaymoS3Paths(
        json_path=f"s3://{bucket}/{prefix}/waymo_all.json",
        data_path=f"s3://{bucket}/{prefix}/data",
    )


def parse_s3_path(s3_path):
    parsed = urlparse(s3_path)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        raise ValueError(f"Expected an s3:// path, got: {s3_path}")
    return S3Path(bucket=parsed.netloc, key=parsed.path.lstrip("/"))


def load_manifest(s3, json_path):
    """Load clip IDs from waymo_all.json on S3."""
    manifest = parse_s3_path(json_path)
    response = s3.get_object(Bucket=manifest.bucket, Key=manifest.key)
    clip_ids = json.loads(response["Body"].read())
    if not isinstance(clip_ids, list):
        raise ValueError("Expected waymo_all.json to contain a JSON array.")
    return [str(clip_id) for clip_id in clip_ids]


def load_tfrecords(s3, data_path, split):
    """Load TFRecord object keys from training/ or validation/."""
    if split not in {"training", "validation"}:
        raise ValueError("split must be 'training' or 'validation'")

    data = parse_s3_path(data_path)
    prefix = f"{data.key.strip('/')}/{split}/"
    keys = []
    paginator = s3.get_paginator("list_objects_v2")

    for page in paginator.paginate(Bucket=data.bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            key = item["Key"]
            if key.endswith(".tfrecord"):
                keys.append(key)

    return keys


def load_waymo_s3_data(s3, paths):
    return WaymoS3Data(
        clip_ids=load_manifest(s3, paths.json_path),
        training_tfrecords=load_tfrecords(s3, paths.data_path, "training"),
        validation_tfrecords=load_tfrecords(s3, paths.data_path, "validation"),
    )


def clip_id_from_key(key):
    filename = key.rsplit("/", 1)[-1]
    prefix = "segment-"
    suffix = "_with_camera_labels.tfrecord"
    if not filename.startswith(prefix) or not filename.endswith(suffix):
        raise ValueError(f"Unexpected TFRecord name: {filename}")
    return filename[len(prefix) : -len(suffix)]


def compare_datasets(data):
    manifest_ids = set(data.clip_ids)
    s3_ids = {
        clip_id_from_key(key)
        for key in data.training_tfrecords + data.validation_tfrecords
    }
    comparison = DatasetComparison(
        missing_from_s3=sorted(manifest_ids - s3_ids),
        missing_from_manifest=sorted(s3_ids - manifest_ids),
    )

    if comparison.missing_from_s3 or comparison.missing_from_manifest:
        raise ValueError(
            "Waymo datasets do not match. "
            f"Missing from S3 training/validation: {comparison.missing_from_s3}. "
            f"Missing from waymo_all.json: {comparison.missing_from_manifest}."
        )

    return comparison


def main():
    load_dotenv(REPO_ROOT / ".env")
    args = parse_args()

    defaults = None
    if args.json_path is None or args.data_path is None:
        defaults = default_s3_paths()

    paths = WaymoS3Paths(
        json_path=args.json_path or defaults.json_path,
        data_path=args.data_path or defaults.data_path,
    )

    s3 = boto3.client("s3")
    data = load_waymo_s3_data(s3, paths)
    compare_datasets(data)

    print(f"manifest clips: {len(data.clip_ids)}")
    print(f"training tfrecords: {len(data.training_tfrecords)}")
    print(f"validation tfrecords: {len(data.validation_tfrecords)}")
    print("Validation succeeded: every clip is present in both datasets.")


if __name__ == "__main__":
    main()
