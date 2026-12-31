import argparse
import json
import logging
import math
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import datasets
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

import diffusers
from diffusers import Cosmos2_5_PredictBasePipeline
from diffusers.optimization import get_linear_schedule_with_warmup
from diffusers.training_utils import cast_training_params
from diffusers.utils import (
    convert_state_dict_to_diffusers,
    export_to_video,
    load_video,
)
from diffusers.video_processor import VideoProcessor

from config import hf_token, load_config, load_training_env, s3_client


logger = get_logger(__name__, log_level="INFO")


def split_s3_uri(uri: str) -> tuple[str, str]:
    """Split 's3://bucket/some/prefix' into bucket and key prefix."""
    if not uri.startswith("s3://"):
        raise ValueError(f"Expected an s3:// path, got: {uri}")
    bucket, _, key = uri[5:].partition("/")
    if not bucket:
        raise ValueError(f"Expected an s3://bucket/key path, got: {uri}")
    return bucket, key.strip("/")


def make_s3_run_uri(base_uri: str, timestamp: str) -> str:
    """Append a run timestamp to the configured S3 output prefix."""
    return f"{base_uri.rstrip('/')}/{timestamp}"


def broadcast_run_timestamp(accelerator: Accelerator) -> str:
    """Create one UTC timestamp on the main process and share it with every rank."""
    timestamp_holder = [datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")]
    if accelerator.num_processes > 1:
        torch.distributed.broadcast_object_list(timestamp_holder, src=0)
    return timestamp_holder[0]


def upload_path_to_s3(local_path: str | Path, s3_uri: str) -> None:
    """Upload a local file or directory to the given S3 URI."""
    local_path = Path(local_path)
    if not local_path.exists():
        raise FileNotFoundError(f"Cannot upload missing path: {local_path}")

    bucket, prefix = split_s3_uri(s3_uri)
    s3 = s3_client()

    if local_path.is_file():
        key = f"{prefix}/{local_path.name}" if prefix else local_path.name
        s3.upload_file(str(local_path), bucket, key)
        logger.info(f"Uploaded {local_path} to s3://{bucket}/{key}")
        return

    uploaded = 0
    for file_path in sorted(local_path.rglob("*")):
        if not file_path.is_file():
            continue
        relative = file_path.relative_to(local_path).as_posix()
        key = f"{prefix}/{relative}" if prefix else relative
        s3.upload_file(str(file_path), bucket, key)
        uploaded += 1
    logger.info(f"Uploaded {uploaded} files from {local_path} to {s3_uri.rstrip('/')}/")


class MockSafetyChecker:
    def to(self, *args, **kwargs):
        return self

    def check_text_safety(self, *args, **kwargs):
        return True

    def check_video_safety(self, video):
        return video


def arch_invariant_rand(shape, dtype, device, seed=None):
    rng = np.random.RandomState(seed)
    random_array = rng.standard_normal(shape).astype(np.float32)
    return torch.from_numpy(random_array).to(dtype=dtype, device=device)


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA training for Cosmos-Predict2.5.")
    parser.add_argument("--config", default=Path(__file__).with_name("config.yaml"), help="YAML file with the settings")
    return parser.parse_args()


def set_library_log_verbosity(accelerator: Accelerator) -> None:
    """Keep Hugging Face library logs on the local main process; silence the rest."""
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()


def create_output_dir(accelerator: Accelerator, output_dir: str | None) -> None:
    """Create the training output directory on the main process."""
    if accelerator.is_main_process and output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)


def load_models(args, accelerator: Accelerator):
    """Load Cosmos-Predict2.5, freeze the base weights, and attach LoRA."""
    token = hf_token()
    if not token:
        raise RuntimeError(
            "HF_TOKEN is missing. Put a Hugging Face read token in scripts/training/.env "
            "after accepting the Cosmos-Predict2.5 license."
        )

    pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        revision=args.revision,
        torch_dtype=torch.bfloat16,
        safety_checker=MockSafetyChecker(),
        token=token,
    )

    dit = pipe.transformer
    vae = pipe.vae
    text_encoder = pipe.text_encoder

    dit.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    target_modules_list = ["to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"]
    dit_lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        init_lora_weights=True,
        target_modules=target_modules_list,
        use_dora=args.use_dora,
    )
    logger.info(
        f"Add LoRA: rank={args.lora_rank}, alpha={args.lora_alpha}, targets={target_modules_list}, use_dora={args.use_dora}"
    )

    device = accelerator.device
    dit.to(device)
    vae.to(device)
    text_encoder.to(device)

    dit.add_adapter(dit_lora_config)
    if accelerator.mixed_precision in ["fp16", "bf16"]:
        # only upcast trainable parameters (LoRA) into fp32
        cast_training_params(dit, dtype=torch.float32)

    if args.gradient_checkpointing:
        dit.enable_gradient_checkpointing()

    lora_params = [p for p in dit.parameters() if p.requires_grad]
    return pipe, dit, vae, lora_params


def log_training_info(args, train_dataloader, total_batch_size, max_train_steps) -> None:
    """Log the main training settings before the loop starts."""
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataloader.dataset)}")
    logger.info(f"  Video shape = {(args.height, args.width, args.num_frames)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Gradient Checkpointing = {args.gradient_checkpointing}, allow_tf32 = {args.allow_tf32}")
    logger.info(f"  Total optimization steps = {max_train_steps}")


def make_save_model_hook(accelerator: Accelerator):
    """Save LoRA weights when Accelerate writes a checkpoint."""

    def save_model_hook(models, weights, output_dir):
        if accelerator.is_main_process:
            assert len(models) == 1, f"Expected only one model to save, got {len(models)}"
            dit_lora_state_dict = convert_state_dict_to_diffusers(get_peft_model_state_dict(models[0]))
            weights.pop()
            Cosmos2_5_PredictBasePipeline.save_lora_weights(
                save_directory=output_dir,
                transformer_lora_layers=dit_lora_state_dict,
                safe_serialization=True,
            )

    return save_model_hook


class VideoDataset(Dataset):
    def __init__(
        self,
        dataset_dir: str,
        num_frames: int,
        video_size: tuple[int, int],
        prompt_type: str | None = None,  # "long", "short", "medium", or None for auto
        caption_format: str = "auto",  # "text", "json", or "auto"
        video_paths: Optional[list[str]] = None,
    ) -> None:
        super().__init__()
        self.dataset_dir = dataset_dir
        self.num_frames = num_frames
        self.prompt_type = prompt_type
        self.caption_format = caption_format

        # Determine caption format and directory
        self._setup_caption_format()

        video_dir = os.path.join(self.dataset_dir, "videos")

        if video_paths is None:
            self.video_paths = [os.path.join(video_dir, f) for f in os.listdir(video_dir) if f.endswith(".mp4")]
            self.video_paths = sorted(self.video_paths)
        else:
            self.video_paths = video_paths
        logger.info(f"{len(self.video_paths)} videos in total", main_process_only=True)

        self.video_size = video_size
        self.video_processor = VideoProcessor(vae_scale_factor=8, resample="bilinear")
        self.num_failed_loads = 0

    def __str__(self) -> str:
        return f"{len(self.video_paths)} samples from {self.dataset_dir}"

    def __len__(self) -> int:
        return len(self.video_paths)

    def _load_video(self, video_path: str) -> list:
        frames = load_video(video_path)
        total_frames = len(frames)
        if total_frames < self.num_frames:
            raise ValueError(
                f"Video {video_path} has only {total_frames} frames, at least {self.num_frames} frames are required."
            )

        # randomly sample a consecutive window of frames
        max_start_idx = total_frames - self.num_frames
        start_frame = np.random.randint(0, max_start_idx + 1)
        return frames[start_frame : start_frame + self.num_frames]

    def _setup_caption_format(self) -> None:
        """Determine the caption format and set up the caption directory."""
        metas_dir = os.path.join(self.dataset_dir, "metas")
        captions_dir = os.path.join(self.dataset_dir, "captions")

        if self.caption_format == "auto":
            # Auto-detect based on directory existence
            if os.path.exists(captions_dir) and any(f.endswith(".json") for f in os.listdir(captions_dir)):
                self.caption_format = "json"
                self.caption_dir = captions_dir
            elif os.path.exists(metas_dir) and any(f.endswith(".txt") for f in os.listdir(metas_dir)):
                self.caption_format = "text"
                self.caption_dir = metas_dir
            else:
                raise ValueError(
                    f"Could not auto-detect caption format. Neither 'metas/*.txt' nor 'captions/*.json' found in {self.dataset_dir}"
                )
        elif self.caption_format == "json":
            if not os.path.exists(captions_dir):
                raise ValueError(f"JSON format specified but 'captions' directory not found in {self.dataset_dir}")
            self.caption_dir = captions_dir
        elif self.caption_format == "text":
            if not os.path.exists(metas_dir):
                raise ValueError(f"Text format specified but 'metas' directory not found in {self.dataset_dir}")
            self.caption_dir = metas_dir
        else:
            raise ValueError(f"Invalid caption_format: {self.caption_format}. Must be 'text', 'json', or 'auto'")

    def _load_text(self, text_source: Path) -> str:
        """Load text caption from file."""
        try:
            return text_source.read_text().strip()
        except Exception as e:
            print(f"Failed to read caption file {text_source}: {e}")
            return ""

    def _load_json_caption(self, json_path: Path) -> str:
        """Load caption from JSON file with prompt type selection."""
        try:
            with open(json_path, "r") as f:
                data = json.load(f)

            # Get the first model's captions (e.g., "qwen3_vl_30b_a3b")
            model_key = next(iter(data.keys()))
            captions = data[model_key]

            if self.prompt_type:
                # Use specified prompt type
                if self.prompt_type in captions:
                    return captions[self.prompt_type]
                else:
                    print(
                        f"Prompt type '{self.prompt_type}' not found in {json_path}. "
                        f"Available: {list(captions.keys())}. Using first available."
                    )

            # Use first available prompt type
            first_prompt = next(iter(captions.values()))
            return first_prompt

        except Exception as e:
            print(f"Failed to read JSON caption file {json_path}: {e}")
            return ""

    def _get_frames(self, video_path: str) -> torch.Tensor:
        frames = self._load_video(video_path)  # list of PIL images
        video = self.video_processor.preprocess_video(frames, height=self.video_size[0], width=self.video_size[1])
        # video: [1, C, T, H, W] in [-1, 1]
        return video.squeeze(0)  # [C, T, H, W]

    def __getitem__(self, index: int) -> dict | Any:
        try:
            data = {}
            video = self._get_frames(self.video_paths[index])  # [C, T, H, W]

            # Load caption based on format
            video_path = self.video_paths[index]
            video_basename = os.path.splitext(os.path.basename(video_path))[0]

            if self.caption_format == "json":
                caption_path = os.path.join(self.caption_dir, f"{video_basename}.json")
                caption = self._load_json_caption(Path(caption_path))
            else:  # text format
                caption_path = os.path.join(self.caption_dir, f"{video_basename}.txt")
                caption = self._load_text(Path(caption_path))

            data["video"] = video
            data["caption"] = caption

            return data
        except Exception as e:
            self.num_failed_loads += 1
            print(f"Failed to load video {self.video_paths[index]} (total failures: {self.num_failed_loads}): {e}\n")
            # Randomly sample another video
            return self[np.random.randint(len(self.video_paths))]


def build_dataloader(args):
    dataset = VideoDataset(
        video_paths=None,
        num_frames=args.num_frames,
        video_size=[args.height, args.width],
        dataset_dir=args.train_data_dir,
    )

    dataloader = DataLoader(
        dataset=dataset,
        shuffle=True,
        batch_size=args.train_batch_size,
        drop_last=False,
        num_workers=args.dataloader_num_workers,
        pin_memory=True,
    )
    return dataloader


def get_flow_xt_and_target_v(clean_latent, t, cond_mask):
    # https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py#L779
    noise = torch.randn_like(clean_latent)
    target_velocity = noise - clean_latent
    xt_B_C_T_H_W = noise * t + clean_latent * (1 - t)

    # https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/cosmos_predict2/_src/predict2/models/video2world_model_rectified_flow.py#L104
    xt_B_C_T_H_W = clean_latent * cond_mask + xt_B_C_T_H_W * (1 - cond_mask)
    return xt_B_C_T_H_W, target_velocity


def sample_train_sigma_t(batch_size, distribution, device, dtype=torch.float32, shift=5):
    if distribution == "uniform":
        t = torch.rand((batch_size,)).to(device=device, dtype=dtype)
    elif distribution == "logitnormal":
        t = torch.sigmoid(torch.randn((batch_size,))).to(device=device, dtype=dtype)
    else:
        raise NotImplementedError(f"Time distribution {distribution} is not implemented.")
    sigma_t = shift * t / (1 + (shift - 1) * t)  # 0.0 <= sigma_t <= 1.0
    return sigma_t.view(batch_size, 1, 1, 1, 1)


def get_latent_shape(pipe, args):
    return (
        pipe.vae.config.z_dim,
        (args.num_frames - 1) // pipe.vae_scale_factor_temporal + 1,
        args.height // pipe.vae_scale_factor_spatial,
        args.width // pipe.vae_scale_factor_spatial,
    )


def train(
    args,
    accelerator,
    pipe,
    dit,
    vae,
    lora_params,
    optimizer,
    lr_scheduler,
    train_dataloader,
    device,
    dit_dtype,
) -> None:
    """Run the LoRA training loop."""
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    max_train_steps = args.num_train_epochs * num_update_steps_per_epoch

    log_training_info(args, train_dataloader, total_batch_size, max_train_steps)
    global_step = 0
    first_epoch = 0
    initial_global_step = 0
    progress_bar = tqdm(
        range(0, max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    padding_mask = torch.zeros(1, 1, args.height, args.width, dtype=dit_dtype, device=device)
    latent_shape = get_latent_shape(pipe, args)
    latents_mean = pipe.latents_mean.float().to(device)
    latents_std = pipe.latents_std.float().to(device)  # 1/σ
    # Start training
    torch.set_grad_enabled(True)  # re-enable grad disabled by Cosmos2_5_PredictBasePipeline
    for epoch in range(first_epoch, args.num_train_epochs):
        dit.train()
        train_loss = 0.0
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(dit):
                # Encode ground-truth video to latents
                # https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/cosmos_predict2/_src/predict2/tokenizers/wan2pt1.py#L532
                raw_state = batch["video"].to(device=device, dtype=vae.dtype)
                mu = vae.encode(raw_state).latent_dist.mean  # deterministic
                clean_latent = ((mu - latents_mean) * latents_std).contiguous().float()
                assert not clean_latent.requires_grad
                torch.cuda.empty_cache()

                # Encode text to text embeddings
                prompt_embeds = pipe._get_prompt_embeds(
                    prompt=batch["caption"],
                    device=device,
                )
                assert not prompt_embeds.requires_grad

                # CFG dropout: independently zero out text conditioning per sample
                bsz = clean_latent.shape[0]
                is_drop = torch.rand(bsz, device=device) < args.cfg_dropout_prob
                prompt_embeds[is_drop] = 0.0

                # Create indicator and mask to make the first few frames of x_t be the ground truth frames
                frames_options = list(args.conditional_frames_probs.keys())
                weights = list(args.conditional_frames_probs.values())
                num_conditional_frames = random.choices(frames_options, weights=weights, k=bsz)
                cond_indicator, cond_mask = pipe.create_condition_mask(
                    (bsz, *latent_shape),
                    device=device,
                    dtype=torch.float32,
                    num_cond_latent_frames=num_conditional_frames,
                )

                # Sample a random timestep
                sigma_t = sample_train_sigma_t(bsz, distribution="logitnormal", device=device)
                # 1. Sample noise 2. Get the target velocity 3. Get xt by interpolation between noise and clean
                xt_B_C_T_H_W, target_velocity = get_flow_xt_and_target_v(clean_latent, sigma_t, cond_mask)

                # Denoise
                if args.conditional_frame_timestep >= 0:
                    in_timestep = cond_indicator * args.conditional_frame_timestep + (1 - cond_indicator) * sigma_t

                pred_velocity = dit(
                    hidden_states=xt_B_C_T_H_W.to(dtype=dit_dtype),
                    condition_mask=cond_mask.to(dtype=dit_dtype),
                    timestep=in_timestep,
                    encoder_hidden_states=prompt_embeds.to(dtype=dit_dtype),
                    padding_mask=padding_mask,
                    return_dict=False,
                )[0]
                # Loss is only calculated on the non-conditioned frames
                pred_velocity = pred_velocity.float()
                pred_velocity = target_velocity * cond_mask + pred_velocity * (1 - cond_mask)
                loss = F.mse_loss(pred_velocity.float(), target_velocity.float(), reduction="mean")

                # Gather the losses across all processes for logging (if we use distributed training).
                avg_loss = accelerator.gather(loss.repeat(args.train_batch_size)).mean()
                train_loss += avg_loss.item() / args.gradient_accumulation_steps

                # Backpropagate
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    params_to_clip = lora_params
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                accelerator.log({"train_loss": train_loss}, step=global_step)
                train_loss = 0.0

            logs = {"step_loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)

            if global_step >= max_train_steps:
                break

        if (epoch + 1) % args.checkpointing_epochs == 0 and (epoch + 1) < args.num_train_epochs:
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                save_path = os.path.join(args.output_dir, f"checkpoint-{epoch}")
                accelerator.save_state(save_path)
                logger.info(f"Saved state to {save_path}")
                upload_path_to_s3(save_path, f"{args.s3_run_uri}/checkpoint-{epoch}")
            accelerator.wait_for_everyone()


def after_training(args, accelerator, pipe, dit, train_dataloader, device) -> None:
    """Save the trained LoRA weights and optionally run a final eval."""
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        # Save the lora layers
        unwrapped_dit = accelerator.unwrap_model(dit)
        dit_lora_state_dict = convert_state_dict_to_diffusers(get_peft_model_state_dict(unwrapped_dit))
        Cosmos2_5_PredictBasePipeline.save_lora_weights(
            save_directory=args.output_dir,
            transformer_lora_layers=dit_lora_state_dict,
            safe_serialization=True,
        )
        upload_path_to_s3(
            Path(args.output_dir) / "pytorch_lora_weights.safetensors",
            args.s3_run_uri,
        )

        if args.do_final_eval:
            latent_shape = get_latent_shape(pipe, args)
            noises = arch_invariant_rand((1, *latent_shape), dtype=torch.float32, device=device, seed=args.seed)
            inputs = train_dataloader.dataset[0]

            pipe.transformer.eval()
            with torch.inference_mode():
                frames = pipe(
                    image=None,
                    video=inputs["video"].unsqueeze(0).to(device),
                    prompt=inputs["caption"],
                    num_frames=args.num_frames,
                    num_inference_steps=args.num_inference_steps,
                    latents=noises,  # ensure architecture invariant generation
                    height=args.height,
                    width=args.width,
                ).frames[0]

            export_to_video(frames, os.path.join(args.output_dir, "eval_output.mp4"), fps=16)

    accelerator.end_training()


def main():
    load_training_env()
    args = load_config(parse_args().config)
    if args.use_dora:
        args.output_dir += "-dora"

    logging_dir = Path(args.output_dir, args.logging_dir)

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
    )

    args.s3_run_uri = make_s3_run_uri(args.s3_output_uri, broadcast_run_timestamp(accelerator))
    if accelerator.is_main_process:
        logger.info(f"S3 checkpoint path: {args.s3_run_uri}")

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    set_library_log_verbosity(accelerator)

    set_seed(args.seed)

    create_output_dir(accelerator, args.output_dir)

    pipe, dit, vae, lora_params = load_models(args, accelerator)
    device = accelerator.device
    dit_dtype = dit.dtype
    num_trainable_params = sum(p.numel() for p in lora_params)
    logger.info(f"Total Trainable Parameters: {num_trainable_params / 10**9:.2f}B")

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    optimizer = torch.optim.AdamW(lora_params, lr=args.learning_rate, weight_decay=args.weight_decay)
    lr_scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.scheduler_warm_up_steps,
        num_training_steps=args.num_training_steps,
        f_min=args.scheduler_f_min,
        f_max=args.scheduler_f_max,
    )

    train_dataloader = build_dataloader(args)

    # Prepare everything with our `accelerator`.
    dit, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        dit, optimizer, train_dataloader, lr_scheduler
    )

    accelerator.register_save_state_pre_hook(make_save_model_hook(accelerator))

    if accelerator.is_main_process:
        accelerator.init_trackers("diffusers-lora", config=vars(args))

    train(
        args,
        accelerator,
        pipe,
        dit,
        vae,
        lora_params,
        optimizer,
        lr_scheduler,
        train_dataloader,
        device,
        dit_dtype,
    )
    after_training(args, accelerator, pipe, dit, train_dataloader, device)


if __name__ == "__main__":
    main()