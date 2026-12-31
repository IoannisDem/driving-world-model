#!/usr/bin/env bash

# System tools: curl (for the uv installer)
sudo apt-get update -qq
sudo apt-get install -y -qq curl

# uv (fast Python/venv manager)
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"

# Python 3.10 environment (the Waymo package needs <= 3.10)
uv venv .venv --python 3.10
source .venv/bin/activate

uv pip install \
    waymo-open-dataset-tf-2-11-0==1.6.1 \
    imageio \
    imageio-ffmpeg \
    boto3

# Quick check that the pieces import
TF_CPP_MIN_LOG_LEVEL=2 python -c "
import tensorflow as tf, imageio, imageio_ffmpeg, boto3
from waymo_open_dataset import dataset_pb2
print('tensorflow', tf.__version__, '| ffmpeg', imageio_ffmpeg.get_ffmpeg_exe())
"