"""Read waymo_split.json from S3 and write a random 950/50 custom split."""

import argparse
import json
import random
from pathlib import Path

import boto3

TRAIN_COUNT = 950
VAL_COUNT = 50
OUTPUT_NAME = "custom_waymo_split.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "split_path",
        help="S3 URI of waymo_split.json, e.g. s3://bucket/waymo/raw/waymo_split.json",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Where to write the JSON. Local path or s3:// URI. Defaults to custom_waymo_split.json next to split_path.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for a reproducible shuffle.",
    )
    return parser.parse_args()


def split_s3_uri(uri):
    if not uri.startswith("s3://"):
        raise ValueError(f"Expected an s3:// path, got: {uri}")
    bucket, _, key = uri[5:].partition("/")
    if not bucket or not key:
        raise ValueError(f"Expected an s3://bucket/key path, got: {uri}")
    return bucket, key


def default_output(split_path):
    bucket, key = split_s3_uri(split_path)
    parent, _, _ = key.rpartition("/")
    prefix = f"{parent}/" if parent else ""
    return f"s3://{bucket}/{prefix}{OUTPUT_NAME}"


def read_json(s3, split_path):
    bucket, key = split_s3_uri(split_path)
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    return json.loads(body)


def write_json(s3, output, payload):
    text = json.dumps(payload, indent=2) + "\n"
    if output.startswith("s3://"):
        bucket, key = split_s3_uri(output)
        s3.put_object(Bucket=bucket, Key=key, Body=text.encode("utf-8"), ContentType="application/json")
        return
    Path(output).write_text(text, encoding="utf-8")


def collect_ids(payload):
    if not isinstance(payload, dict):
        raise ValueError("waymo_split.json must be an object with training and validation lists")

    ids = []
    seen = set()
    for split in ("training", "validation"):
        values = payload.get(split)
        if not isinstance(values, list):
            raise ValueError(f"waymo_split.json is missing a '{split}' list")
        for sample_id in values:
            sample_id = str(sample_id)
            if sample_id in seen:
                raise ValueError(f"Duplicate sample ID: {sample_id}")
            seen.add(sample_id)
            ids.append(sample_id)
    return ids


def make_custom_split(ids, seed):
    needed = TRAIN_COUNT + VAL_COUNT
    if len(ids) < needed:
        raise ValueError(f"Need at least {needed} sample IDs, found {len(ids)}")

    shuffled = list(ids)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    chosen = shuffled[:needed]
    training = sorted(chosen[:TRAIN_COUNT])
    validation = sorted(chosen[TRAIN_COUNT:])
    return {"training": training, "validation": validation}


def main():
    args = parse_args()
    output = args.output or default_output(args.split_path)
    s3 = boto3.client("s3")

    ids = collect_ids(read_json(s3, args.split_path))
    splits = make_custom_split(ids, args.seed)
    write_json(s3, output, splits)

    print(f"source ids: {len(ids)}")
    print(f"training: {len(splits['training'])}")
    print(f"validation: {len(splits['validation'])}")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
