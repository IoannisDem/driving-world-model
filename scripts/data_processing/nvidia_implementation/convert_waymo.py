import argparse
import csv
import io
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import boto3
import imageio as imageio_v1
import tensorflow as tf
from waymo_open_dataset import dataset_pb2

CAMERA_NAMES = ["front", "front_left", "front_right", "side_left", "side_right"]
SOURCE_FPS = 10
MARKER = "caption.jsonl"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="s3://bucket/prefix/ containing *.tfrecord")
    p.add_argument("--captions", required=True, help="captions .csv or .json (s3:// or local path)")
    p.add_argument("--output", required=True, help="s3://bucket/prefix/ or local directory")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 4),
                   help="segments processed in parallel (default: vCPUs / 4)")
    p.add_argument("--tmp", default="/tmp/waymo", help="local scratch directory (fast local disk is best)")
    p.add_argument("--limit", type=int, default=0, help="process only the first N pending segments (0 = all)")
    return p.parse_args()


def split_s3_uri(uri: str):
    if not uri.startswith("s3://"):
        raise ValueError(f"not an s3 uri: {uri}")
    bucket, _, key = uri[5:].partition("/")
    return bucket, key


def as_prefix(key: str) -> str:
    return key.rstrip("/") + "/" if key else ""


def sample_id_from_key(key: str) -> str:
    name = Path(key).name.removesuffix(".tfrecord")
    return name.removeprefix("segment-").removesuffix("_with_camera_labels")


def list_keys(s3, bucket: str, prefix: str):
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            yield obj["Key"]


def list_tfrecords(s3, bucket: str, prefix: str) -> list[str]:
    return sorted(k for k in list_keys(s3, bucket, prefix) if k.endswith(".tfrecord"))


def read_text(s3, location: str) -> str:
    if location.startswith("s3://"):
        bucket, key = split_s3_uri(location)
        return s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
    return Path(location).read_text(encoding="utf-8")


def load_captions(s3, location: str) -> dict[str, str]:
    suffix = Path(location).suffix.lower()
    if suffix not in (".csv", ".json"):
        raise ValueError(f"captions must be .csv or .json, got: {location}")
    text = read_text(s3, location)
    if suffix == ".json":
        return {str(k): v for k, v in json.loads(text).items()}
    header, captions = list(csv.reader(io.StringIO(text)))[:2]
    return dict(zip(header, captions))


def completed_ids(s3, output: str) -> set[str]:
    if output.startswith("s3://"):
        bucket, key = split_s3_uri(output)
        prefix, suffix = as_prefix(key), "/" + MARKER
        return {k[len(prefix):-len(suffix)] for k in list_keys(s3, bucket, prefix) if k.endswith(suffix)}
    root = Path(output)
    return {d.name for d in root.iterdir() if (d / MARKER).exists()} if root.exists() else set()


def publish(s3, local_dir: Path, output: str, sample_id: str) -> None:
    """Copy the converted files to --output (S3 or local). caption.jsonl goes last."""
    files = sorted(local_dir.iterdir(), key=lambda f: f.name == MARKER)
    if output.startswith("s3://"):
        bucket, key = split_s3_uri(output)
        prefix = as_prefix(key)
        for f in files:
            s3.upload_file(str(f), bucket, f"{prefix}{sample_id}/{f.name}")
    else:
        dest = Path(output) / sample_id
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, dest / f.name)


def get_camera_name(name_int: int) -> str:
    return dataset_pb2.CameraName.Name.Name(name_int)


def convert_segment(tfrecord: Path, out_dir: Path, caption) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    writers = {
        cam: imageio_v1.get_writer(
            (out_dir / f"pinhole_{cam}.mp4").as_posix(),
            fps=SOURCE_FPS,
            macro_block_size=None,
        )
        for cam in CAMERA_NAMES
    }
    frame_counts = dict.fromkeys(CAMERA_NAMES, 0)

    try:
        dataset = tf.data.TFRecordDataset(tfrecord.as_posix(), compression_type="")
        for data in dataset:
            frame = dataset_pb2.Frame()
            frame.ParseFromString(bytearray(data.numpy()))
            for image_data in frame.images:
                cam = get_camera_name(image_data.name).lower()
                image = tf.image.decode_jpeg(image_data.image).numpy()
                writers[cam].append_data(image)
                frame_counts[cam] += 1
    finally:
        for writer in writers.values():
            writer.close()

    if len(set(frame_counts.values())) != 1 or frame_counts[CAMERA_NAMES[0]] == 0:
        raise RuntimeError(f"unexpected per-camera frame counts: {frame_counts}")

    (out_dir / MARKER).write_text(caption_jsonl(caption))
    return frame_counts


def caption_jsonl(caption) -> str:
    if caption is None:
        return "\n"
    record = {"caption": caption, "view": f"pinhole_{CAMERA_NAMES[0]}", "tag": None}
    return json.dumps(record, separators=(",", ":")).replace("/", "\\/") + "\n"


def init_worker():
    try:
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass


def process_segment(job: dict):
    sample_id = sample_id_from_key(job["key"])
    s3 = boto3.client("s3")

    with tempfile.TemporaryDirectory(dir=job["tmp"]) as tmp:
        tmp = Path(tmp)
        tfrecord = tmp / "segment.tfrecord"
        s3.download_file(job["bucket"], job["key"], str(tfrecord))

        out_dir = tmp / "converted"
        convert_segment(tfrecord, out_dir, job["caption"])
        publish(s3, out_dir, job["output"], sample_id)

    return sample_id


def main():
    args = parse_args()
    s3 = boto3.client("s3")
    bucket, prefix = split_s3_uri(args.input)
    Path(args.tmp).mkdir(parents=True, exist_ok=True)

    keys = list_tfrecords(s3, bucket, prefix)
    captions = load_captions(s3, args.captions)
    done = completed_ids(s3, args.output)

    pending = [k for k in keys if sample_id_from_key(k) not in done]
    if args.limit:
        pending = pending[: args.limit]
    print(f"{len(keys)} tfrecords, {len(captions)} captions, {len(done)} already done, "
          f"{len(pending)} to process with {args.workers} workers", flush=True)

    jobs = []
    for key in pending:
        sample_id = sample_id_from_key(key)
        if sample_id not in captions:
            print(f"warning: no caption for {sample_id}", flush=True)
        jobs.append({"key": key, "bucket": bucket, "output": args.output,
                     "caption": captions.get(sample_id), "tmp": args.tmp})

    failed, ok = [], 0
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn"), initializer=init_worker
    ) as pool:
        futures = {pool.submit(process_segment, job): job["key"] for job in jobs}
        for future in as_completed(futures):
            key = futures[future]
            try:
                sample_id = future.result()
                ok += 1
                print(f"[{ok}/{len(jobs)}] {sample_id}", flush=True)
            except Exception as exc:
                failed.append(key)
                print(f"FAILED {key}: {exc}", flush=True)

    print(f"finished: {ok} ok, {len(failed)} failed")
    if failed:
        Path("failed_keys.txt").write_text("\n".join(failed) + "\n")
        print("failed keys saved to failed_keys.txt")
        sys.exit(1)


if __name__ == "__main__":
    main()
