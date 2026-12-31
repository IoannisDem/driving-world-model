"""Training settings, loaded from a YAML file."""

import os
from dataclasses import dataclass
from pathlib import Path

import boto3
import yaml
from dotenv import load_dotenv

TRAINING_DIR = Path(__file__).resolve().parent


def load_training_env() -> None:
    """Load secrets from the training folder .env only."""
    load_dotenv(TRAINING_DIR / ".env")


def hf_token() -> str | None:
    """Return the Hugging Face token used for the gated Cosmos checkpoint."""
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def s3_client():
    """Build an S3 client from the AWS credentials loaded out of .env."""
    kwargs = {}
    access_key = os.environ.get("AWS_ACCESS_KEY_ID")
    secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY")
    region = os.environ.get("AWS_DEFAULT_REGION") or os.environ.get("AWS_REGION")
    if access_key and secret_key:
        kwargs["aws_access_key_id"] = access_key
        kwargs["aws_secret_access_key"] = secret_key
    if region:
        kwargs["region_name"] = region
    return boto3.client("s3", **kwargs)


@dataclass
class TrainConfig:
    """No defaults on purpose: a missing or misspelled key in the YAML raises an error."""

    # Model
    pretrained_model_name_or_path: str
    revision: str

    # Data
    train_data_dir: str
    height: int
    width: int
    num_frames: int
    train_batch_size: int
    dataloader_num_workers: int

    # LoRA
    lora_rank: int
    lora_alpha: int
    use_dora: bool

    # Conditioning
    conditional_frames_probs: dict[int, float]
    conditional_frame_timestep: float
    cfg_dropout_prob: float

    # Optimizer
    learning_rate: float
    weight_decay: float
    max_grad_norm: float

    # Learning rate schedule
    scheduler_warm_up_steps: int
    num_training_steps: int
    scheduler_f_max: float
    scheduler_f_min: float

    # Training
    num_train_epochs: int
    gradient_accumulation_steps: int
    gradient_checkpointing: bool
    mixed_precision: str | None
    allow_tf32: bool
    seed: int | None

    # Output
    output_dir: str
    logging_dir: str
    report_to: str
    checkpointing_epochs: int
    s3_output_uri: str

    # Final evaluation
    do_final_eval: bool
    num_inference_steps: int


def load_config(path):
    return TrainConfig(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))
