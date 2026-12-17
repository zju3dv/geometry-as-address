import os
import random
import warnings
from dataclasses import dataclass
from glob import glob
from typing import List, Optional, Union

import imageio
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from tqdm import tqdm

'''
latents -> gt [16, N, H, W]
inpaint_latents -> condition [20, N, H, W] -> 20: 4 mask + 16 latent, mask: known for 1, unknown for 0
warp_correspondence: [3, N, H / S, W / S, N_cond], -1 for no correspondence; single-image condition uses N_cond=1
'''


@dataclass
class GCASample:
    scene_dir: str
    chunk_dir: str
    scene_name: str
    prompt: str
    condition_image: Union[str, List[str]]
    condition_frame_indices: np.ndarray
    generation_frame_indices: np.ndarray
    intrinsics: np.ndarray
    poses: np.ndarray
    sample_size: List[int]
    video_length: int
    pixel_values: torch.Tensor # * GT-RGB 32
    condition_pixel_values: torch.Tensor # * Condition RGB 32, condition frames valid and generation frames zeroed
    hidden_mask: torch.Tensor # * condition mask, 0 for known (condition) frames, 1 for unknown (generation) frames
    warp_correspondence: torch.Tensor # * [3, N, H / S, W / S] or [3, N, H / S, W / S, N_cond], -1 for no correspondence
    clip_image: Image.Image


GLMemSample = GCASample
CACHE_LATENT_PT_NAME = "cache_latent.pt"


def resolve_gca_chunk_name(use_history_memory: bool = False) -> str:
    return "chunk_1_condition" if use_history_memory else "chunk_0_condition"


def resolve_cache_latent_path(scene_dir: str, use_history_memory: bool = False) -> str:
    return os.path.join(scene_dir, resolve_gca_chunk_name(use_history_memory), CACHE_LATENT_PT_NAME)


def load_cache_latent_sample(scene_dir: str, use_history_memory: bool = False):
    cache_path = resolve_cache_latent_path(scene_dir, use_history_memory)
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Cached latent PT file not found: {cache_path}")
    cache_info = torch.load(cache_path, map_location="cpu")
    cache_info["scene_dir"] = scene_dir
    return cache_info


def load_video_frames(video_path: str, video_length: Optional[int], sample_size: List[int], mode: str = "RGB") -> np.ndarray:
    reader = imageio.get_reader(video_path)
    frames = []
    try:
        for frame in reader:
            image = Image.fromarray(frame).convert(mode)
            image = image.resize(
                (sample_size[1], sample_size[0]),
                Image.BICUBIC if mode == "RGB" else Image.NEAREST,
            )
            frames.append(np.array(image))
            if video_length is not None and len(frames) >= video_length:
                break
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"No frames read from {video_path}")
    return np.stack(frames[:video_length] if video_length is not None else frames, axis=0)


def load_condition_images(condition_dir: str, condition_count: int, sample_size: Optional[List[int]] = None):
    images = []
    paths = []
    for frame_index in range(condition_count):
        image_path = os.path.join(condition_dir, f"condition_{frame_index:03d}.png")
        with Image.open(image_path) as loaded_image:
            image = loaded_image.convert("RGB")
            if sample_size is None:
                sample_size = list(image.size[::-1])
            image = image.resize((sample_size[1], sample_size[0]), Image.BICUBIC)
        images.append(np.array(image))
        paths.append(image_path)
    if not images:
        raise ValueError(f"No condition images found in {condition_dir}")
    return np.stack(images, axis=0), paths, sample_size


def fit_frame_count(frames: np.ndarray, frame_count: int, pad_value=None) -> np.ndarray:
    if frames.shape[0] == frame_count:
        return frames
    if frames.shape[0] > frame_count:
        return frames[:frame_count]
    if frames.shape[0] == 0:
        if pad_value is None:
            raise ValueError("Cannot pad an empty frame array without a pad_value.")
        return np.broadcast_to(pad_value, (frame_count, *pad_value.shape)).copy()
    pad_source = frames[-1] if pad_value is None else pad_value
    pad = np.broadcast_to(pad_source, (frame_count - frames.shape[0], *pad_source.shape)).copy()
    return np.concatenate([frames, pad], axis=0)


def fit_indices(indices: np.ndarray, index_count: int, fallback_index: int) -> np.ndarray:
    indices = np.asarray(indices)
    if index_count <= 0:
        return indices[:0]
    if indices.shape[0] >= index_count:
        return indices[:index_count]
    pad_value = indices[-1] if indices.shape[0] else fallback_index
    pad = np.full((index_count - indices.shape[0],), pad_value, dtype=indices.dtype)
    return np.concatenate([indices, pad], axis=0)


def normalize_video(frames: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    return tensor * 2.0 - 1.0


def read_scene_prompt(scene_dir: str, default_prompt: str = " ") -> str:
    prompt_path = os.path.join(scene_dir, "prompt.txt")
    if os.path.exists(prompt_path):
        with open(prompt_path, "r", encoding="utf-8") as prompt_file:
            return prompt_file.read().strip() or default_prompt
    return default_prompt


def read_glmem_prompt(sample: GCASample) -> str:
    return sample.prompt.strip() or " "


def discover_gca_scene_dirs(
    root_dir: str,
    glob_pattern: Optional[str] = None,
    max_train_samples: Optional[int] = None,
    use_history_memory: bool = False,
) -> List[str]:
    chunk_name = resolve_gca_chunk_name(use_history_memory)
    candidates = []
    scene_list_path = os.path.join(root_dir, "scene_lists.txt")

    if glob_pattern is not None:
        for scene_dir in sorted(glob(os.path.join(root_dir, glob_pattern))):
            if os.path.isdir(scene_dir) and os.path.exists(os.path.join(scene_dir, chunk_name, "frame_indices.npz")):
                candidates.append(scene_dir)
        candidates = list(dict.fromkeys(candidates))
    else:
        if os.path.exists(scene_list_path):
            with open(scene_list_path, "r", encoding="utf-8") as scene_list_file:
                for line in scene_list_file: # tqdm(scene_list_file, desc="Reading scene lists", unit="scene"):
                    scene_path = line.strip()
                    if not scene_path:
                        continue
                    if not os.path.isabs(scene_path):
                        scene_path = os.path.join(root_dir, scene_path)
                    candidates.append(scene_path)
            candidates = list(dict.fromkeys(candidates))
        elif os.path.exists(os.path.join(root_dir, chunk_name, "frame_indices.npz")):
            candidates = [root_dir]
        else:
            for frame_indices_path in glob(os.path.join(root_dir, "*", chunk_name, "frame_indices.npz")):
                candidates.append(os.path.dirname(os.path.dirname(frame_indices_path)))
            candidates = [
                scene_dir
                for scene_dir in dict.fromkeys(candidates)
                if os.path.exists(os.path.join(scene_dir, chunk_name, "frame_indices.npz"))
            ]
    
    print(f"[Loading Dataset] Discovered {len(candidates)} scenes under {root_dir}...")

    if max_train_samples is not None:
        candidates = candidates[:max_train_samples]
    if not candidates:
        raise ValueError(f"No GCA training scenes with {chunk_name}/frame_indices.npz found under {root_dir}")
    return candidates


def load_scene_items(root_dir: str, max_train_samples: Optional[int] = None, use_history_memory: bool = False):
    return [
        (os.path.basename(os.path.normpath(scene_dir)), {"scene_dir": scene_dir})
        for scene_dir in discover_gca_scene_dirs(root_dir, max_train_samples, use_history_memory)
    ]


def load_gca_sample(scene_dir: str, video_length: Optional[int], sample_size: List[int], default_prompt: str = " ",
                    use_history_memory: bool = False) -> GCASample:
    chunk_name = resolve_gca_chunk_name(use_history_memory)
    chunk_dir = os.path.join(scene_dir, chunk_name)
    frame_indices_path = os.path.join(chunk_dir, "frame_indices.npz")
    with np.load(frame_indices_path) as frame_indices:
        condition_frame_indices = frame_indices["condition_frame_indices"]
        generation_frame_indices = frame_indices["generation_frame_indices"]

    condition_images, condition_image_paths, sample_size = load_condition_images(
        os.path.join(chunk_dir, "condition"),
        len(condition_frame_indices),
        sample_size,
    )
    condition_count = min(condition_images.shape[0], video_length if video_length is not None else condition_images.shape[0])
    actual_video_length = video_length if video_length is not None else condition_count + len(generation_frame_indices)
    generation_count = max(actual_video_length - condition_count, 0)
    condition_images = condition_images[:condition_count]
    condition_image_paths = condition_image_paths[:condition_count]

    gt_rgb_path = os.path.join(chunk_dir, "generation", "gt_rgb.mp4")
    if not os.path.exists(gt_rgb_path):
        raise FileNotFoundError(f"GT RGB video not found for training: {gt_rgb_path}")
    if generation_count:
        generation_gt_rgb = load_video_frames(gt_rgb_path, generation_count, sample_size, mode="RGB")
        generation_gt_rgb = fit_frame_count(generation_gt_rgb, generation_count)
    else:
        generation_gt_rgb = np.empty((0, sample_size[0], sample_size[1], 3), dtype=np.uint8)
    gt_rgb = np.concatenate([condition_images, generation_gt_rgb], axis=0)

    zero_generation = np.zeros((generation_count, sample_size[0], sample_size[1], 3), dtype=np.uint8)
    condition_video = np.concatenate([condition_images, zero_generation], axis=0)
    # GEAR training stores an invisible mask here. The network condition
    # later receives 1 - hidden_mask, so generation frames become mask=0.
    hidden_mask = np.ones((actual_video_length, sample_size[0], sample_size[1]), dtype=np.float32)
    hidden_mask[:condition_count] = 0.0 # * condition_frames are known (mask=0), generation frames are unknown (mask=1)

    # import ipdb; ipdb.set_trace()

    warp_correspondence_path = os.path.join(chunk_dir, "warp_correspondence.npz")
    generation_correspondence = np.load(warp_correspondence_path, allow_pickle=True)["warp_corres"]
    
    if generation_count:
        pad_value = np.full(generation_correspondence.shape[1:], -1, dtype=generation_correspondence.dtype)
        generation_correspondence = fit_frame_count(generation_correspondence, generation_count, pad_value=pad_value)
    else:
        generation_correspondence = np.empty((0, *generation_correspondence.shape[1:]), dtype=generation_correspondence.dtype)
    
    condition_correspondence = np.full(
        (condition_count, *generation_correspondence.shape[1:]),
        -1,
        dtype=generation_correspondence.dtype,
    ) # [N_cond, H / s, W / s, N_cond, 3]

    # import ipdb; ipdb.set_trace()
    latent_correspondence = np.concatenate([condition_correspondence, generation_correspondence], axis=0)
    if latent_correspondence.ndim == 4 and latent_correspondence.shape[-1] == 3:
        latent_correspondence = torch.from_numpy(latent_correspondence).permute(3, 0, 1, 2).long()
    elif latent_correspondence.ndim == 5 and latent_correspondence.shape[-1] == 3: # ! Using History
        latent_correspondence = torch.from_numpy(latent_correspondence).permute(4, 0, 1, 2, 3).long() # * [3, N, H / S, W / S, N_cond]
    else:
        raise ValueError(
            "Expected warp correspondence shape [N,H,W,3] or [N,H,W,N_cond,3], "
            f"got {latent_correspondence.shape} from {warp_correspondence_path}"
        )

    fallback_index = int(condition_frame_indices[-1]) if len(condition_frame_indices) else 0
    selected_condition_indices = fit_indices(condition_frame_indices, condition_count, fallback_index)
    selected_generation_indices = fit_indices(generation_frame_indices, generation_count, fallback_index)
    selected_frame_indices = np.concatenate([selected_condition_indices, selected_generation_indices], axis=0)
    
    # import ipdb; ipdb.set_trace()
    
    intrinsics = np.load(os.path.join(scene_dir, "intrinsics.npy"))[selected_frame_indices]
    poses = np.load(os.path.join(scene_dir, "poses.npy"))[selected_frame_indices]

    clip_image = Image.fromarray(condition_images[0]).convert("RGB")

    # import ipdb; ipdb.set_trace()

    return GCASample(
        scene_dir=scene_dir,
        chunk_dir=chunk_dir,
        scene_name=os.path.basename(os.path.normpath(scene_dir)),
        prompt=read_scene_prompt(scene_dir, default_prompt),
        condition_image=condition_image_paths if use_history_memory else condition_image_paths[0],
        condition_frame_indices=condition_frame_indices,
        generation_frame_indices=generation_frame_indices,
        intrinsics=intrinsics,
        poses=poses,
        sample_size=sample_size,
        video_length=actual_video_length,
        pixel_values=normalize_video(gt_rgb),
        condition_pixel_values=normalize_video(condition_video),
        hidden_mask=torch.from_numpy(hidden_mask).unsqueeze(1), # ? Hidden Mask -> known 0; unknown 1
        warp_correspondence=latent_correspondence,
        clip_image=clip_image,
    )


class DL3DVGCAChunkDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        video_length: int,
        sample_size: List[int],
        max_train_samples: Optional[int] = None,
        max_load_retries: Optional[int] = None,
        use_history_memory: bool = False,
        use_cache_latent: bool = False,
    ):
        self.root_dir = root_dir
        self.scene_dirs = discover_gca_scene_dirs(
            root_dir,
            max_train_samples=None if use_cache_latent else max_train_samples,
            use_history_memory=use_history_memory,
        )

        self.video_length = video_length
        self.sample_size = sample_size
        self.max_load_retries = max_load_retries
        self.use_history_memory = use_history_memory
        self.use_cache_latent = use_cache_latent
        self._warned_bad_indices = set()

    def __len__(self):
        return len(self.scene_dirs)

    def get_sample(self, index) -> GCASample:
        if self.use_cache_latent:
            return load_cache_latent_sample(
                self.scene_dirs[index],
                use_history_memory=self.use_history_memory,
            )
        return load_gca_sample(
            self.scene_dirs[index],
            self.video_length,
            self.sample_size,
            use_history_memory=self.use_history_memory,
        )

    def _warn_bad_sample(self, sample_index: int, error: Exception):
        if sample_index in self._warned_bad_indices:
            return
        self._warned_bad_indices.add(sample_index)
        warnings.warn(
            f"Skipping bad GCA sample index={sample_index}, scene={self.scene_dirs[sample_index]}: "
            f"{type(error).__name__}: {error}",
            RuntimeWarning,
        )

    def get_resampled_sample(self, index) -> GCASample:
        if not self.scene_dirs:
            raise RuntimeError("Cannot sample from an empty GCA dataset.")

        first_index = int(index) % len(self.scene_dirs)
        max_attempts = self.max_load_retries or len(self.scene_dirs)
        max_attempts = min(max_attempts, len(self.scene_dirs))
        candidate_indices = [first_index]
        if max_attempts > 1:
            offset = random.randrange(len(self.scene_dirs))
            candidate_indices.extend(
                (first_index + offset + attempt) % len(self.scene_dirs)
                for attempt in range(max_attempts - 1)
            )

        last_error = None
        for sample_index in candidate_indices:
            try:
                return self.get_sample(sample_index)
            except Exception as error:
                last_error = error
                self._warn_bad_sample(sample_index, error)

        raise RuntimeError(
            f"Failed to load a valid GCA sample after {max_attempts} attempts starting from index={first_index}."
        ) from last_error
    
    def load_cached_camera_metadata(self, scene_dir: str, cache_sample: dict, video_length: int, use_history_memory: bool = False):
        chunk_dir = os.path.join(scene_dir, resolve_gca_chunk_name(use_history_memory))

        condition_frame_indices = np.asarray(cache_sample.get("condition_frame_indices"))
        generation_frame_indices = np.asarray(cache_sample.get("generation_frame_indices"))

        selected_frame_indices = np.concatenate([condition_frame_indices, generation_frame_indices], axis=0)

        intrinsics = np.load(os.path.join(scene_dir, "intrinsics.npy"))[selected_frame_indices]
        poses = np.load(os.path.join(scene_dir, "poses.npy"))[selected_frame_indices]
        condition_image = os.path.join(chunk_dir, "condition", "condition_000.png")
        return condition_image, intrinsics, poses


    def __getitem__(self, index):
        sample = self.get_resampled_sample(index) 
        if self.use_cache_latent:
            # TODO: sample camera poses
            scene_dir = sample.get("scene_dir") or self.scene_dirs[index]
            condition_image, intrinsics, poses = self.load_cached_camera_metadata(
                scene_dir,
                sample,
                self.video_length,
                use_history_memory=self.use_history_memory,
            )

            item = {
                "scene": sample["scene"],
                "scene_dir": scene_dir,
                "latents": sample["latents"],                   # ! [16, 32, 60, 104] GT
                "inpaint_latents": sample["inpaint_latents"],   # ! [20, 32, 60, 104] Condition (4 mask + 16 latent)
                "prompt_embeds": sample["prompt_embeds"],
                "clip_context": sample["clip_context"],
                # "control_camera_latents": sample["control_camera_latents"],
                "warp_correspondence": sample["warp_correspondence"],
                "condition_image": condition_image,
                "intrinsics": intrinsics, # ! note -> [32, 4] [condition_frames, generation_frames]
                "poses": poses, # ! note -> [32, 4, 4] [condition_frames, generation_frames]
            }
            if "control_camera_latents" in sample:
                item["control_camera_latents"] = sample["control_camera_latents"]
            
            return item
        # self.get_sample(index)
        # import ipdb; ipdb.set_trace()
        return {
            "scene": sample.scene_name,
            "pixel_values": sample.pixel_values, # [32,3,480,832] -> GT
            "condition_pixel_values": sample.condition_pixel_values, # [32,3,480,832], condition frames are valid, the rest are zeroed generation frames
            "warped_pixel_values": sample.condition_pixel_values, # [32,3,480,832] -> Condition Video (condition frames + zeroed generation frames)
            "hidden_mask": sample.hidden_mask, # [32,1,480,832] -> 0 for known (condition) frames, 1 for unknown (generation) frames
            "clip_pixel_values": sample.pixel_values[0], # [3,480,832] -> CLIP Image (first condition frame)
            "prompt": sample.prompt, # str
            "condition_image": sample.condition_image, # path
            "intrinsics": sample.intrinsics, # [32, 4]
            "poses": sample.poses, # [32, 4, 4]
            "warp_correspondence": sample.warp_correspondence,

            # gt latent
            # condition mask latent
            # text_embedding -> prompt_embeds
            # clip_embedding -> clip_context
            # plucker condition -> control_camera_latents
        }


DL3DVGCADataset = DL3DVGCAChunkDataset
GLMemDataset = DL3DVGCAChunkDataset


def collate_fn(examples):
    if examples and "latents" in examples[0]: # ! cache latent mode
        batch = {
            "scene": [example["scene"] for example in examples],
            "scene_dir": [example["scene_dir"] for example in examples],
            "latents": torch.stack([example["latents"] for example in examples]),
            "inpaint_latents": torch.stack([example["inpaint_latents"] for example in examples]),
            "prompt_embeds": [example["prompt_embeds"] for example in examples],
            "clip_context": torch.stack([example["clip_context"] for example in examples]),
            # "control_camera_latents": torch.stack([example["control_camera_latents"] for example in examples]),
            "warp_correspondence": torch.stack([example["warp_correspondence"] for example in examples]),

            "condition_image": [example["condition_image"] for example in examples],
            "intrinsics": [example["intrinsics"] for example in examples],
            "poses": [example["poses"] for example in examples],
        }
        if "control_camera_latents" in examples[0]:
            batch["control_camera_latents"] = torch.stack([example["control_camera_latents"] for example in examples])
        return batch
        
    return {
        "scene": [example["scene"] for example in examples],
        "pixel_values": torch.stack([example["pixel_values"] for example in examples]),
        "condition_pixel_values": torch.stack([example["condition_pixel_values"] for example in examples]),
        "warped_pixel_values": torch.stack([example["warped_pixel_values"] for example in examples]),
        "hidden_mask": torch.stack([example["hidden_mask"] for example in examples]),
        "clip_pixel_values": torch.stack([example["clip_pixel_values"] for example in examples]),
        "prompt": [example["prompt"] for example in examples],
        "condition_image": [example["condition_image"] for example in examples],
        "intrinsics": [example["intrinsics"] for example in examples],
        "poses": [example["poses"] for example in examples],
        "warp_correspondence": torch.stack([example["warp_correspondence"] for example in examples]),
    }