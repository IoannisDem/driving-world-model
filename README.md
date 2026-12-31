# Driving world model

LoRA fine-tune of [NVIDIA Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B) on front-camera video from the Waymo Open Dataset.

The conversion step is inspired by NVIDIA's [`convert_waymo.py`](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/scripts/convert_waymo.py).

## Pipeline

1. Copy the Waymo Open Dataset to S3. See [`scripts/move_data_to_s3/README.md`](scripts/move_data_to_s3/README.md).
2. Convert each TFRecord into camera mp4s and `caption.jsonl`. See [`scripts/data_processing/nvidia_implementation/README.md`](scripts/data_processing/nvidia_implementation/README.md).
3. Write the train/validation split and `caption.txt` files. See [`scripts/post_process/README.md`](scripts/post_process/README.md).
4. Download the training view and LoRA-train the model. See [`scripts/training/README.md`](scripts/training/README.md).

## Sample outputs

Each pair uses the same prompt. **Original** is the base Cosmos-Predict2.5 model. **LoRA** is the Waymo fine-tune.

### Rainy residential street

The video is captured from a camera mounted on a car. The camera is facing forward. The video depicts a rainy street scene with a car driving down a residential road.

| Original | LoRA |
| --- | --- |
| ![Original rainy residential street](sample_outputs/1/original.gif) | ![LoRA rainy residential street](sample_outputs/1/lora.gif) |

### City street

The video is captured from a camera mounted on a car. The camera is facing forward. The video depicts a city street with a mix of vehicles and pedestrians.

| Original | LoRA |
| --- | --- |
| ![Original city street](sample_outputs/2/original.gif) | ![LoRA city street](sample_outputs/2/lora.gif) |

### Rainy intersection

The video is captured from a camera mounted on a car. The camera is facing forward. The video depicts a busy city street on a rainy day, with traffic lights and pedestrians holding umbrellas.

| Original | LoRA |
| --- | --- |
| ![Original rainy intersection](sample_outputs/6/original.gif) | ![LoRA rainy intersection](sample_outputs/6/lora.gif) |

### Downtown traffic

The video is captured from a camera mounted on a car. The camera is facing forward. The video depicts a busy city street with multiple lanes of traffic, including cars and a bus.

| Original | LoRA |
| --- | --- |
| ![Original downtown traffic](sample_outputs/12/original.gif) | ![LoRA downtown traffic](sample_outputs/12/lora.gif) |

More pairs are in [`sample_outputs/`](sample_outputs/). Each folder has `original.mp4`, `lora.mp4`, and the prompt in `text.txt`.
