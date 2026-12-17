"""GEAR infinite roaming inference.

Each scene is generated chunk by chunk: chunk 0 from the input image, every later
chunk from history frames retrieved from the scene memory. The DiT runs
sequence-parallel on all GPUs, the geometry models run on rank 0 in between, and
finished chunks are skipped so that an interrupted run resumes where it stopped.
"""

import argparse
import glob
import logging
import os
import subprocess
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.distributed as dist
from diffusers import FlowMatchEulerDiscreteScheduler
from omegaconf import OmegaConf
from peft import LoraConfig, inject_adapter_in_model
from PIL import Image
from safetensors.torch import load_file

from inference_modules.common import (
    SceneNormalization,
    camera_plucker,
    normalize_scene,
    read_scene,
    save_video,
    video_tensor_to_uint8,
)
from inference_modules.estimators import load_da3, load_moge
from inference_modules.first_chunk import far_field_cutoff, prepare_first_chunk
from inference_modules.scene_memory import SceneMemory
from inference_modules.subsequent_chunk import prepare_subsequent_chunk
from inference_modules.warp_correspondence import draw_correspondence_video
from videox_fun.dist import set_multi_gpus_devices
from videox_fun.models import AutoencoderKLWan, AutoTokenizer, CLIPModel, WanT5EncoderModel, WanTransformer3DModel
from videox_fun.pipeline import WanGearPipeline
from videox_fun.utils.utils import filter_kwargs

logger = logging.getLogger("gear")

CONFIG_PATH = os.path.join(REPO_ROOT, "config", "wan2.1", "wan_civitai.yaml")
WAN_SUBDIR = "Wan2.1-I2V-14B-480P"
GEAR_SUBDIR = "geometry-as-address"
MOGE_CHECKPOINT = os.path.join("moge-2-vitl-normal", "model.pt")
DA3_SUBDIR = "depth-anything-3"

LORA_RANK = 32
LORA_ALPHA = 32
LORA_TARGET_MODULES = ["q", "k", "v", "o", "ffn.0", "ffn.2"]
WARP_ADAPTER_LOW_RANK_DIM = 960
CAMERA_ADAPTER_IN_DIM = 6          # Plücker rays
CAMERA_ADAPTER_DOWNSCALE = 8
NUM_ATTENTION_HEADS = 40           # sequence parallelism splits the heads across GPUs
FPS = 10

NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, "
    "paintings, images, static, overall gray, worst quality, low quality, JPEG "
    "compression residue, ugly, incomplete, extra fingers, poorly drawn hands, "
    "poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, "
    "still picture, messy background, three legs, many people in the background, "
    "walking backwards, sun flare, halation, overexposure, hazy highlights"
)


def parse_args():
    parser = argparse.ArgumentParser(description="GEAR infinite roaming inference.")
    parser.add_argument("--data_dir", default="data/demo")
    parser.add_argument("--scene_dir", default="*", help="Scene folder under data_dir; '*' runs every scene (quote it in the shell).")
    parser.add_argument("--max_chunk", type=int, default=-1, help="Chunks to generate per scene; -1 for all of them.")
    parser.add_argument("--checkpoint_dir", default="models_weight")
    parser.add_argument("--output_dir", default="outputs/demo")
    parser.add_argument("--gpu_ids", type=int, nargs="+", default=[0])
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_invisible_octree", action="store_true",
                        help="Filter warp correspondences and gate mesh fusion with the invisible octree.")

    memory = parser.add_argument_group("history memory")
    memory.add_argument("--num_condition_frames", type=int, default=9, help="History frames each chunk is conditioned on.")
    memory.add_argument("--max_keyframes", type=int, default=32, help="Keyframe anchors DA3 sees.")
    memory.add_argument("--keyframe_translation", type=float, default=0.3,
                        help="Camera translation (normalized scene units, input depth ~5) that makes a new keyframe.")
    memory.add_argument("--keyframe_rotation", type=float, default=10.0, help="Camera rotation in degrees that makes a new keyframe.")
    memory.add_argument("--num_fov_frames", type=int, default=10, help="History frames overlapping the last chunk's view that DA3 sees.")
    memory.add_argument("--fusion_window", type=int, default=4, help="Only one frame per window of this size is fused into the memory.")
    memory.add_argument("--da3_process_res", type=int, default=832)
    return parser.parse_args()


# --------------------------------------------------------------------------- #
#   Distributed
# --------------------------------------------------------------------------- #
def launch_workers(gpu_ids) -> bool:
    """Re-launch this script under torchrun with one process per GPU.

    Returns:
        True if the workers were launched (and have finished), in which case the
        calling process has nothing left to do.
    """
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"Duplicate gpu_ids: {gpu_ids}")
    if NUM_ATTENTION_HEADS % len(gpu_ids):
        raise ValueError(f"Sequence parallelism splits {NUM_ATTENTION_HEADS} heads; {len(gpu_ids)} GPUs do not divide them.")
    if "WORLD_SIZE" in os.environ:
        return False
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu_id) for gpu_id in gpu_ids)
    if len(gpu_ids) == 1:
        return False
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={len(gpu_ids)}", __file__, *sys.argv[1:]]
    subprocess.run(command, check=True)
    return True


def is_main_process() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def setup_logging(log_path: str) -> None:
    """Log INFO on rank 0 (console and `log_path`) and only warnings on the other ranks."""
    logging.basicConfig(
        level=logging.INFO if is_main_process() else logging.WARNING,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%m-%d %H:%M:%S",
        force=True,
    )
    if is_main_process():
        add_log_file(log_path)


def add_log_file(path: str) -> logging.Handler:
    """Mirror the root logger into `path`; returns the handler so that it can be removed later."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(handler)
    return handler


# --------------------------------------------------------------------------- #
#   Models
# --------------------------------------------------------------------------- #
def load_matching_state(module: torch.nn.Module, state: dict, name: str) -> None:
    """Load `state` non-strictly, but fail if any of its tensors has no slot in `module`."""
    model_state = module.state_dict()
    unknown = [key for key in state if key not in model_state]
    mismatched = [key for key in state if key in model_state and model_state[key].shape != state[key].shape]
    if unknown or mismatched:
        raise RuntimeError(f"{name}: unknown keys {unknown[:5]}, shape-mismatched keys {mismatched[:5]}")
    module.load_state_dict(state, strict=False)
    logger.info("[Model] loaded %s (%d tensors)", name, len(state))


class GearGenerator:
    def __init__(self, checkpoint_dir: str, device, multi_gpu: bool):
        wan_dir = os.path.join(checkpoint_dir, WAN_SUBDIR)
        gear_dir = os.path.join(checkpoint_dir, GEAR_SUBDIR)
        config = OmegaConf.load(CONFIG_PATH)
        weight_dtype = torch.bfloat16

        transformer_kwargs = OmegaConf.to_container(config["transformer_additional_kwargs"])
        transformer_kwargs.update(
            enable_warp_latent_adapter=True,
            warp_layer_indices=None,  # every other block
            warp_adapter_low_rank_dim=WARP_ADAPTER_LOW_RANK_DIM,
            add_control_adapter=True,
            in_dim_control_adapter=CAMERA_ADAPTER_IN_DIM,
            downscale_factor_control_adapter=CAMERA_ADAPTER_DOWNSCALE,
        )
        transformer = WanTransformer3DModel.from_pretrained(
            os.path.join(wan_dir, transformer_kwargs.get("transformer_subpath", "transformer")),
            transformer_additional_kwargs=transformer_kwargs,
            low_cpu_mem_usage=True,
            torch_dtype=weight_dtype,
            ignore_keys_prefix=("control_adapter.",),
        )
        camera_state = {
            key.removeprefix("control_adapter."): value
            for key, value in load_file(os.path.join(gear_dir, "camera_adapter.safetensors")).items()
        }
        transformer.control_adapter.load_state_dict(camera_state, strict=True)
        logger.info("[Model] loaded camera adapter (%d tensors)", len(camera_state))
        transformer = inject_adapter_in_model(
            LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=LORA_TARGET_MODULES), transformer
        )
        lora_state = {
            key.replace(".lora_A.", ".lora_A.default.").replace(".lora_B.", ".lora_B.default."): value
            for key, value in load_file(os.path.join(gear_dir, "lora.safetensors")).items()
        }
        load_matching_state(transformer, lora_state, "LoRA")
        self.warp_adapter_states = {
            "first": load_file(os.path.join(gear_dir, "warp_latent_adapter.safetensors")),
            "history": load_file(os.path.join(gear_dir, "warp_latent_adapter_history.safetensors")),
        }
        self.active_adapter = None
        for block in transformer.blocks:
            if block.warp_latent_adapter is not None:
                # Same result as gather-then-project, and required for the sharded sequence-parallel path.
                block.warp_latent_adapter.use_optimized_gather = True
        transformer.eval().requires_grad_(False)
        WanGearPipeline.assert_gear_patchify(transformer)

        vae = AutoencoderKLWan.from_pretrained(
            os.path.join(wan_dir, config["vae_kwargs"].get("vae_subpath", "vae")),
            additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
        ).to(weight_dtype).eval()
        tokenizer = AutoTokenizer.from_pretrained(
            os.path.join(wan_dir, config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer"))
        )
        text_encoder = WanT5EncoderModel.from_pretrained(
            os.path.join(wan_dir, config["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder")),
            additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
            low_cpu_mem_usage=True,
            torch_dtype=weight_dtype,
        ).eval()
        clip_image_encoder = CLIPModel.from_pretrained(
            os.path.join(wan_dir, config["image_encoder_kwargs"].get("image_encoder_subpath", "image_encoder"))
        ).to(weight_dtype).eval()
        scheduler = FlowMatchEulerDiscreteScheduler(
            **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(config["scheduler_kwargs"]))
        )

        self.pipeline = WanGearPipeline(
            transformer=transformer,
            vae=vae,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            scheduler=scheduler,
            clip_image_encoder=clip_image_encoder,
        )
        self.pipeline.set_progress_bar_config(disable=not is_main_process())
        if multi_gpu:
            transformer.enable_multi_gpus_inference()
        self.device = device
        self.on_gpu = False

    def use_adapter(self, name: str) -> None:
        """Load the `first` or `history` warp latent adapter into the DiT, if not already active."""
        if name != self.active_adapter:
            load_matching_state(self.pipeline.transformer, self.warp_adapter_states[name], f"warp latent adapter ({name})")
            self.active_adapter = name

    def to_gpu(self) -> None:
        if not self.on_gpu:
            self.pipeline.to(self.device)
            self.on_gpu = True

    def offload(self) -> None:
        if self.on_gpu:
            self.pipeline.to("cpu")
            torch.cuda.empty_cache()
            self.on_gpu = False

    @torch.no_grad()
    def generate(self, inputs: dict, clip_image: Image.Image, history_latents, args) -> tuple:
        """Generate one chunk.

        Args:
            inputs: Chunk inputs from `prepare_first_chunk` / `prepare_subsequent_chunk`.
            clip_image: Input image of the scene, for the CLIP image embedding.
            history_latents: [N_hist, 16, h, w] latents of all frames generated so
                far, from which the condition frames are gathered; None for chunk 0.
            args: Parsed command line arguments (sampling settings).

        Returns:
            `(frames, latents)`: uint8 frames [F, H, W, 3] and latents [F, 16, h, w]
            of the frames this chunk contributes to the roaming.
        """
        using_history = inputs["using_history_memory"]
        num_conditions = len(inputs["condition_frame_indices"])
        prepared_y = None
        if using_history:
            indices = torch.as_tensor(inputs["condition_frame_indices"], dtype=torch.long)
            prepared_y = history_latents.index_select(0, indices).permute(1, 0, 2, 3).unsqueeze(0)

        _, _, num_frames, height, width = inputs["video"].shape
        output = self.pipeline(
            prompt=inputs["prompt"],
            negative_prompt=NEGATIVE_PROMPT if args.guidance_scale > 1.0 else None,
            num_frames=num_frames,
            height=height,
            width=width,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            generator=torch.Generator(device=self.device).manual_seed(args.seed),
            shift=args.shift,
            video=inputs["video"],
            mask_video=inputs["mask_video"],
            control_camera_video=camera_plucker(inputs["camera_intrinsics"], inputs["camera_poses"], height, width),
            latent_correspondence=inputs["warp_correspondence"],
            clip_image=clip_image,
            return_final_latents=True,
            prepared_y_condition=prepared_y,
            using_history_memory=using_history,
            use_denoise_history=True,
            num_history_condition=num_conditions,
        )
        frames = video_tensor_to_uint8(output.videos)
        final_latents = output.final_latents[0].permute(1, 0, 2, 3)
        if using_history:
            return frames[num_conditions:], final_latents[num_conditions:].contiguous()
        condition_latents = output.condition_latents[0].permute(1, 0, 2, 3)
        latents = torch.cat([condition_latents[:num_conditions].to(final_latents.dtype), final_latents[num_conditions:]])
        return frames, latents.contiguous()


class GeometryModels:
    """MoGe-2 and DA3, loaded lazily on rank 0 and parked on CPU while the DiT runs."""

    def __init__(self, checkpoint_dir: str, device: str):
        self.checkpoint_dir = checkpoint_dir
        self.device = device
        self.moge = None
        self.da3 = None

    def to_gpu(self) -> None:
        if self.moge is None:
            self.moge = load_moge(os.path.join(self.checkpoint_dir, MOGE_CHECKPOINT), self.device)
            self.da3 = load_da3(os.path.join(self.checkpoint_dir, DA3_SUBDIR), self.device)
        self.moge.to(self.device)
        self.da3.to(self.device)

    def offload(self) -> None:
        if self.moge is not None:
            self.moge.to("cpu")
            self.da3.to("cpu")
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
#   Roaming
# --------------------------------------------------------------------------- #
def chunk_paths(scene_output_dir: str, chunk_idx: int) -> dict:
    """Output files of one chunk: cached inputs, frames, latents and preview video."""
    chunk_dir = os.path.join(scene_output_dir, f"chunk_{chunk_idx:02d}")
    return {
        "dir": chunk_dir,
        "inputs": os.path.join(chunk_dir, "inputs.pt"),
        "frames": os.path.join(chunk_dir, "frames.npy"),
        "latents": os.path.join(chunk_dir, "latents.pt"),
        "video": os.path.join(scene_output_dir, f"chunk_{chunk_idx:02d}.mp4"),
    }


def save_chunk(paths: dict, frames: np.ndarray, latents: torch.Tensor, inputs: dict) -> None:
    """Frames first, latents last: a chunk counts as done once `latents.pt` exists."""
    np.save(paths["frames"], frames)
    save_video(paths["video"], frames, fps=FPS)
    tmp = paths["latents"] + ".tmp"
    torch.save(latents.cpu(), tmp)
    os.replace(tmp, paths["latents"])
    try:
        condition_images = video_tensor_to_uint8(inputs["video"][:, :, : len(inputs["condition_frame_indices"])])
        target_frames = frames[1:] if not inputs["using_history_memory"] else frames
        draw_correspondence_video(
            condition_images, target_frames, inputs["condition_corres"],
            os.path.join(paths["dir"], "inputs", "warp_correspondence.mp4"),
        )
    except Exception:
        logger.exception("Failed to draw the warp correspondence of %s", paths["dir"])


def run_scene(scene_path: str, output_dir: str, generator: GearGenerator, geometry: GeometryModels, args, device) -> None:
    """Generate every chunk of one scene, resuming from the chunks already on disk.

    Rank 0 prepares each chunk's inputs (geometry, condition frames, warp correspondence) and caches them to `inputs.pt`; all ranks then load them and
    run the DiT together. The scene memory lives on rank 0 only.
    """
    scene = read_scene(scene_path)
    scene_output_dir = os.path.join(output_dir, scene.name)
    num_chunks = scene.num_chunks if args.max_chunk < 0 else min(args.max_chunk, scene.num_chunks)
    log_handler = add_log_file(os.path.join(scene_output_dir, "log.txt")) if is_main_process() else None
    logger.info("[Scene] %s: %d / %d chunks, %d frames", scene.name, num_chunks, scene.num_chunks, sum(scene.chunk_lengths[:num_chunks]))
    normalization_path = os.path.join(scene_output_dir, "scene_normalization.npz")

    memory = None
    history_latents = []
    for chunk_idx in range(num_chunks):
        paths = chunk_paths(scene_output_dir, chunk_idx)
        if not os.path.exists(paths["latents"]):
            start_time = time.perf_counter()
            if is_main_process():
                logger.info("[Scene] %s chunk %d / %d: %s", scene.name, chunk_idx, num_chunks - 1, scene.prompts[chunk_idx])
                generator.offload()
                geometry.to_gpu()
                with torch.no_grad():
                    if chunk_idx == 0:
                        inputs, normalization, _ = prepare_first_chunk(
                            scene, geometry.moge, paths["dir"], device, args.use_invisible_octree,
                        )
                        normalization.save(normalization_path)
                    else:
                        inputs = prepare_subsequent_chunk(
                            normalized_scene, memory, chunk_idx, geometry.moge, geometry.da3, paths["dir"], device, args,
                        )
                geometry.offload()
                torch.save(inputs, paths["inputs"])
            barrier()

            inputs = torch.load(paths["inputs"], weights_only=False)
            generator.use_adapter("first" if chunk_idx == 0 else "history")
            generator.to_gpu()
            latents_so_far = torch.cat(history_latents) if history_latents else None
            frames, latents = generator.generate(inputs, Image.fromarray(scene.image), latents_so_far, args)
            if is_main_process():
                save_chunk(paths, frames, latents, inputs)
                logger.info("[Scene] %s chunk %d done in %.1f min", scene.name, chunk_idx, (time.perf_counter() - start_time) / 60)
            barrier()

        # Rebuilt from the files on disk, so a resumed run reaches the same state as an uninterrupted one.
        history_latents.append(torch.load(paths["latents"]))
        if is_main_process():
            if chunk_idx == 0:
                normalization = SceneNormalization.load(normalization_path)
                normalized_scene = normalize_scene(scene, normalization)
                memory = SceneMemory(
                    normalized_scene.intrinsics, normalized_scene.extrinsics_w2c, scene.height, scene.width,
                    use_invisible_octree=args.use_invisible_octree,
                    far_field_cutoff=far_field_cutoff(normalization),
                    memory_dir=os.path.join(scene_output_dir, "memory"),
                    device=device,
                )
                memory.restore()
            memory.append_frames(np.load(paths["frames"]))

    if is_main_process():
        save_video(os.path.join(scene_output_dir, "video.mp4"), memory.frames[: memory.num_frames], fps=FPS)
        logger.info("[Scene] %s finished: %s", scene.name, os.path.join(scene_output_dir, "video.mp4"))
        logging.getLogger().removeHandler(log_handler)
        log_handler.close()


def main():
    args = parse_args()
    if launch_workers(args.gpu_ids):
        return

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = set_multi_gpus_devices(world_size, 1) if world_size > 1 else torch.device("cuda:0")
    torch.cuda.set_device(device)
    device = str(device)
    setup_logging(os.path.join(args.output_dir, "log.txt"))

    scene_paths = sorted(path for path in glob.glob(os.path.join(args.data_dir, args.scene_dir)) if os.path.isdir(path))
    if not scene_paths:
        raise FileNotFoundError(f"No scene matches {os.path.join(args.data_dir, args.scene_dir)}")
    logger.info("[GEAR] %d scenes on %d GPU(s): %s", len(scene_paths), world_size, [os.path.basename(path) for path in scene_paths])
    logger.info("[GEAR] %s", vars(args))

    generator = GearGenerator(args.checkpoint_dir, device, multi_gpu=world_size > 1)
    geometry = GeometryModels(args.checkpoint_dir, device)
    for scene_path in scene_paths:
        run_scene(scene_path, args.output_dir, generator, geometry, args, device)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
