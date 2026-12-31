"""Write training and validation sample IDs from the raw Waymo tfrecords on S3."""

import argparse
import json
from pathlib import Path

import boto3

SPLITS = ("training", "validation")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data_path",
        help="S3 prefix that contains training/ and validation/, e.g. s3://bucket/waymo/raw/data",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Where to write the JSON. Local path or s3:// URI. Defaults to waymo_split.json next to data_path.",
    )
    return parser.parse_args()


def split_s3_uri(uri):
    if not uri.startswith("s3://"):
        raise ValueError(f"Expected an s3:// path, got: {uri}")
    bucket, _, key = uri[5:].partition("/")
    return bucket, key.rstrip("/")


def default_output(data_path):
    bucket, key = split_s3_uri(data_path)
    parent, _, _ = key.rpartition("/")
    prefix = f"{parent}/" if parent else ""
    return f"s3://{bucket}/{prefix}waymo_split.json"


def sample_id_from_key(key):
    name = key.rsplit("/", 1)[-1]
    prefix, suffix = "segment-", "_with_camera_labels.tfrecord"
    if not name.startswith(prefix) or not name.endswith(suffix):
        raise ValueError(f"Unexpected TFRecord name: {name}")
    return name[len(prefix) : -len(suffix)]


def list_split_ids(s3, bucket, data_prefix, split):
    prefix = f"{data_prefix.strip('/')}/{split}/" if data_prefix else f"{split}/"
    ids = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".tfrecord"):
                ids.append(sample_id_from_key(obj["Key"]))
    return sorted(ids)


def write_json(s3, output, payload):
    text = json.dumps(payload, indent=2) + "\n"
    if output.startswith("s3://"):
        bucket, key = split_s3_uri(output)
        s3.put_object(Bucket=bucket, Key=key, Body=text.encode("utf-8"), ContentType="application/json")
        return
    Path(output).write_text(text, encoding="utf-8")


def main():
    args = parse_args()
    output = args.output or default_output(args.data_path)

    data_bucket, data_prefix = split_s3_uri(args.data_path)
    s3 = boto3.client("s3")
    splits = {split: list_split_ids(s3, data_bucket, data_prefix, split) for split in SPLITS}

    overlap = set(splits["training"]) & set(splits["validation"])
    if overlap:
        raise ValueError(f"Sample IDs present in both splits: {sorted(overlap)[:10]}")

    write_json(s3, output, splits)
    print(f"training: {len(splits['training'])}")
    print(f"validation: {len(splits['validation'])}")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
