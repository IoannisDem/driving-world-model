"""Read caption.jsonl in each processed sample folder and write the caption string to caption.txt."""

import argparse
import json

import boto3


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "processed_path",
        help="S3 prefix of processed sample folders, e.g. s3://bucket/waymo/raw/processed-data",
    )
    return parser.parse_args()


def split_s3_uri(uri):
    if not uri.startswith("s3://"):
        raise ValueError(f"Expected an s3:// path, got: {uri}")
    bucket, _, key = uri[5:].partition("/")
    return bucket, key.rstrip("/")


def list_caption_keys(s3, bucket, prefix):
    prefix = f"{prefix}/" if prefix else ""
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith("/caption.jsonl"):
                keys.append(obj["Key"])
    return sorted(keys)


def caption_text(body):
    text = body.decode("utf-8").strip()
    if not text:
        return ""
    record = json.loads(text.splitlines()[0])
    caption = record.get("caption")
    return "" if caption is None else str(caption)


def main():
    args = parse_args()
    bucket, prefix = split_s3_uri(args.processed_path)
    s3 = boto3.client("s3")
    keys = list_caption_keys(s3, bucket, prefix)
    if not keys:
        raise FileNotFoundError(f"No caption.jsonl files under {args.processed_path}")

    for key in keys:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        txt_key = key[: -len("caption.jsonl")] + "caption.txt"
        s3.put_object(
            Bucket=bucket,
            Key=txt_key,
            Body=(caption_text(body) + "\n").encode("utf-8"),
            ContentType="text/plain",
        )

    print(f"wrote {len(keys)} caption.txt files under {args.processed_path}")


if __name__ == "__main__":
    main()
