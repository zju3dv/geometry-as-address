"""GEAR pipeline: frame-level Wan2.1 I2V conditioned on warped frames and token correspondence."""

import inspect
import math
from torch import FloatTensor
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import logging

import numpy as np
import torch
import torchvision.transforms.functional as TF
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
from diffusers.utils import replace_example_docstring
from diffusers.utils.torch_utils import randn_tensor
from einops import rearrange
from PIL import Image

from ..utils.fm_solvers import FlowDPMSolverMultistepScheduler, get_sampling_sigmas
from ..utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from .pipeline_wan_fun_inpaint import (
    EXAMPLE_DOC_STRING,
    WanPipelineOutput,
    resize_mask,
    retrieve_timesteps,
    WanFunInpaintPipeline
)


class WanGearPipeline(WanFunInpaintPipeline):
    """Wan2.1 I2V pipeline variant used by GEAR.

    GEAR keeps the Wan2.1 I2V patchify condition (`mask latent + warped RGB
    latent`) but denoises at frame-level: the DiT latent timeline has one latent
    frame for every input frame. To match that, each condition frame is encoded
    by the VAE independently as a one-frame video.
    """

    # Validation builds the pipeline with pre-computed prompt_embeds/clip_context so
    # that T5 and the CLIP image encoder never have to be resident.
    _optional_components = ["tokenizer", "text_encoder", "clip_image_encoder"]

    @staticmethod
    def assert_gear_patchify(transformer, expected_in_channels: int = 36):
        """Check that `transformer` takes the 36-channel Wan2.1 I2V input (noisy + mask + warped latents)."""
        patch_embedding = getattr(transformer, "patch_embedding", None)
        if patch_embedding is None or not hasattr(patch_embedding, "in_channels"):
            return
        if patch_embedding.in_channels != expected_in_channels:
            raise ValueError(
                "WanGearPipeline expects a Wan2.1 I2V transformer whose "
                f"patch_embedding has {expected_in_channels} input channels "
                "(16 noisy latent + 4 mask latent + 16 warped latent), but got "
                f"{patch_embedding.in_channels}."
            )

    def prepare_latents(
        self,
        batch_size,
        num_channels_latents,
        num_frames,
        height,
        width,
        dtype,
        device,
        generator,
        latents=None,
    ):
        """Initial noise [B, C, F, h, w] with one latent frame per video frame (no temporal compression)."""
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, "
                f"but requested an effective batch size of {batch_size}."
            )

        shape = (
            batch_size,
            num_channels_latents,
            num_frames,
            height // self.vae.spatial_compression_ratio,
            width // self.vae.spatial_compression_ratio,
        )
        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device)

        if hasattr(self.scheduler, "init_noise_sigma"):
            latents = latents * self.scheduler.init_noise_sigma
        return latents

    def prepare_mask_latents(
        self,
        mask,
        masked_image,
        batch_size,
        height,
        width,
        dtype,
        device,
        generator,
        do_classifier_free_guidance,
        noise_aug_strength,
    ):
        """VAE-encode the mask and masked video frame by frame, each frame as a one-frame video."""
        if mask is not None:
            b, c, f, h, w = mask.shape
            mask = rearrange(mask, "b c f h w -> (b f) c 1 h w").to(device=device, dtype=self.vae.dtype)
            mask_latents = []
            for i in range(mask.shape[0]):
                mask_latents.append(self.vae.encode(mask[i : i + 1])[0].mode())
            mask = torch.cat(mask_latents, dim=0)
            mask = rearrange(mask, "(b f) c 1 h w -> b c f h w", b=b, f=f)

        if masked_image is not None:
            b, c, f, h, w = masked_image.shape
            masked_image = rearrange(masked_image, "b c f h w -> (b f) c 1 h w").to(
                device=device,
                dtype=self.vae.dtype,
            )
            masked_image_latents = []
            for i in range(masked_image.shape[0]):
                masked_image_latents.append(self.vae.encode(masked_image[i : i + 1])[0].mode())
            masked_image_latents = torch.cat(masked_image_latents, dim=0)
            masked_image_latents = rearrange(
                masked_image_latents,
                "(b f) c 1 h w -> b c f h w",
                b=b,
                f=f,
            )
        else:
            masked_image_latents = None

        return mask, masked_image_latents

    def decode_latents(self, latents: torch.Tensor, use_frame_latent=True) -> torch.Tensor:
        """Decode [B, C, F, h, w] latents to a [B, 3, F, H, W] numpy video in [0, 1], frame by frame by default."""
        b, c, f, h, w = latents.shape
        if use_frame_latent:
            frame_latents = rearrange(latents, "b c f h w -> (b f) c 1 h w")
        else:
            frame_latents = latents
            
        frames = self.vae.decode(frame_latents.to(self.vae.dtype)).sample
        if use_frame_latent:
            frames = rearrange(frames, "(b f) c 1 h w -> b c f h w", b=b, f=f)
        frames = (frames / 2 + 0.5).clamp(0, 1)
        return frames.cpu().float().numpy()

    def _set_flow_match_timesteps(self, num_inference_steps, device, timesteps, shift):
        """Set the flow-matching timesteps with the requested `shift`; returns `(timesteps, num_steps)`."""
        if timesteps is not None:
            return retrieve_timesteps(self.scheduler, device=device, timesteps=timesteps)

        set_timesteps_params = inspect.signature(self.scheduler.set_timesteps).parameters
        if "shift" in set_timesteps_params:
            self.scheduler.set_timesteps(num_inference_steps, device=device, shift=shift)
            return self.scheduler.timesteps, num_inference_steps

        # diffusers' FlowMatchEulerDiscreteScheduler resolves the shift from the private
        # `_shift` attribute and caches sigma_min/sigma_max in `__init__`, so writing to
        # the config would silently leave the sampling schedule at its construction value.
        if getattr(self.scheduler, "shift", None) != shift:
            self.scheduler = self.scheduler.__class__.from_config(self.scheduler.config, shift=shift)
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        return self.scheduler.timesteps, num_inference_steps
    
    def _get_timestep_sigmas(self, timestep, latents: torch.Tensor) -> torch.Tensor:
        """Scheduler sigma of `timestep` (nearest step if not exact), broadcastable to `latents`."""
        if not hasattr(self.scheduler, "sigmas"):
            raise ValueError("`use_denoise_history=True` requires a scheduler with `sigmas`.")

        sigmas = self.scheduler.sigmas.to(device=latents.device, dtype=latents.dtype)
        schedule_timesteps = self.scheduler.timesteps.to(device=latents.device)
        if hasattr(timestep, "to"):
            timestep = timestep.to(device=latents.device, dtype=schedule_timesteps.dtype)
        else:
            timestep = schedule_timesteps.new_tensor(timestep)
        if timestep.ndim > 0:
            timestep = timestep.flatten()[0]

        step_indices = (schedule_timesteps == timestep).nonzero()
        if step_indices.numel() == 0:
            step_index = (schedule_timesteps - timestep).abs().sort().indices[0].item()
        else:
            step_index = step_indices.flatten()[0].item()

        sigma = sigmas[step_index].flatten()
        while len(sigma.shape) < latents.ndim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    def prepare_gear_condition(
        self,
        video,
        mask_video,
        latents,
        batch_size,
        height,
        width,
        dtype,
        device,
        generator,
        do_classifier_free_guidance,
    ):
        """Build the I2V condition `y` [B, 20, F, h, w] = `[mask latent (4) | known-frame latent (16)]`.

        Args:
            video: [B, 3, F, H, W] frames in [0, 1]; only the known frames matter.
            mask_video: [B, 1, F, H, W], 0 on known pixels and 255 on pixels to generate.

        In the mask latent, 1 marks known frames and 0 frames to generate.
        """
        if video is None or mask_video is None:
            raise ValueError("GEAR inference requires both `video` and `mask_video`.")

        video_length = video.shape[2]
        init_video = self.image_processor.preprocess(
            rearrange(video, "b c f h w -> (b f) c h w"),
            height=height,
            width=width,
        )
        init_video = rearrange(init_video.to(dtype=torch.float32), "(b f) c h w -> b c f h w", f=video_length)

        if (mask_video == 255).all():
            mask_latents = torch.tile(torch.zeros_like(latents)[:, :1].to(device, dtype), [1, 4, 1, 1, 1])
            masked_video_latents = torch.zeros_like(latents).to(device, dtype)
            return torch.cat([mask_latents, masked_video_latents], dim=1)

        mask_condition = self.mask_processor.preprocess(
            rearrange(mask_video, "b c f h w -> (b f) c h w"),
            height=height,
            width=width,
        )
        mask_condition = rearrange(
            mask_condition.to(dtype=torch.float32),
            "(b f) c h w -> b c f h w",
            f=video_length,
        )

        # mask_condition is 0 on known pixels and 1 on pixels to generate. Keep the
        # known RGB and clear the unknown regions before VAE encoding.
        masked_video: Any = init_video * (torch.tile(mask_condition, [1, 3, 1, 1, 1]) < 0.5)
        _, masked_video_latents = self.prepare_mask_latents(
            None,
            masked_video,
            batch_size,
            height,
            width,
            dtype,
            device,
            generator,
            do_classifier_free_guidance,
            noise_aug_strength=None,
        )
        mask_latents = resize_mask(1 - mask_condition, masked_video_latents, True).to(device, dtype)
        mask_latents = mask_latents.repeat(1, 4, 1, 1, 1)  # 1 where known, 0 where unknown
        return torch.cat([mask_latents, masked_video_latents], dim=1)


    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def __call__(
        self,
        prompt: Optional[Union[str, List[str]]] = None,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        height: int = 512,
        width: int = 896,
        video: Union[torch.FloatTensor] = None,
        mask_video: Union[torch.FloatTensor] = None,
        control_camera_video: Union[torch.FloatTensor] = None,
        latent_correspondence: Union[torch.FloatTensor] = None,
        num_frames: int = 32,
        num_inference_steps: int = 50,
        timesteps: Optional[List[int]] = None,
        guidance_scale: float = 1.0,
        num_videos_per_prompt: int = 1,
        eta: float = 0.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.FloatTensor] = None,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        negative_prompt_embeds: Optional[torch.FloatTensor] = None,
        output_type: str = "pil",
        return_dict: bool = True,
        callback_on_step_end: Optional[
            Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]
        ] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        clip_image: Image = None,
        clip_context: Optional[torch.FloatTensor] = None,
        max_sequence_length: int = 512,
        comfyui_progressbar: bool = False,
        shift: int = 5,
        validate_patchify: bool = True,
        return_denoising_latents: bool = False,
        return_final_latents: bool = False,
        max_denoising_latent_steps: int = 5,

        using_history_memory: bool = False,
        rope_frame_indices: Optional[Union[torch.Tensor, np.ndarray, List[int], List[List[int]]]] = None,
        prepared_y_condition: Optional[torch.FloatTensor] = None, 

        use_denoise_history: bool = True,
        num_history_condition: int = 9
    ) -> Union[WanPipelineOutput, Tuple]:
        """Generate one chunk with the GEAR frame-level Wan2.1 I2V pipeline.

        The chunk is laid out as `[condition frames | generation frames]`. Only the
        GEAR-specific arguments are listed; the others follow `WanFunInpaintPipeline`.

        Examples:

        Args:
            video: [B, 3, F, H, W] frames in [0, 1]; the condition frames are known.
            mask_video: [B, 1, F, H, W], 0 on known pixels and 255 on pixels to generate.
            control_camera_video: [B, 6, F, H, W] Plücker rays for the camera adapter.
            latent_correspondence: Token-level warp correspondence with entries
                `(source_frame, source_x, source_y)` or -1, on the DiT token grid
                (h' = H // 16, w' = W // 16): [B, 3, F, h', w'] (or [B, F, h', w', 3])
                for the first chunk, [B, 3, F, h', w', N_cond] (or
                [B, F, h', w', N_cond, 3]) with `using_history_memory`.
            shift: Flow-matching timestep shift.
            validate_patchify: Check the transformer input channels first.
            return_denoising_latents: Also return intermediate results of up to
                `max_denoising_latent_steps` evenly spaced steps.
            return_final_latents: Also return the final latents and the condition latents.
            using_history_memory: Condition on `num_history_condition` history frames
                instead of a single input frame.
            rope_frame_indices: Optional [F] or [B, F] frame indices for the temporal
                RoPE; not used by GEAR inference.
            prepared_y_condition: Optional [B, 16, N_cond, h, w] latents of the
                condition frames, used instead of re-encoding the decoded frames.
            use_denoise_history: At every step, reset the condition latent frames to
                their clean latents noised to the current sigma with fixed noise.
            num_history_condition: Number of condition frames with history memory.

        Returns:
            `WanPipelineOutput` with `videos` [B, 3, F, H, W] in [0, 1] (or latents),
            plus `final_latents` / `condition_latents` with `return_final_latents`;
            a tuple if `return_dict` is False.
        """
        if validate_patchify:
            self.assert_gear_patchify(self.transformer)
        

        if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
            callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs
        num_videos_per_prompt = 1

        self.check_inputs(
            prompt,
            height,
            width,
            negative_prompt,
            callback_on_step_end_tensor_inputs,
            prompt_embeds,
            negative_prompt_embeds,
        )
        self._guidance_scale = guidance_scale
        self._attention_kwargs = attention_kwargs
        self._interrupt = False

        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        elif isinstance(prompt_embeds, (list, tuple)):
            # encode_prompt returns one variable-length tensor per prompt, so a
            # pre-computed embedding arrives as a list rather than a batched tensor.
            batch_size = len(prompt_embeds)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device
        # The text encoder is absent when callers pass pre-computed prompt_embeds
        # to avoid holding T5 in memory.
        weight_dtype = self.text_encoder.dtype if self.text_encoder is not None else self.transformer.dtype
        do_classifier_free_guidance = guidance_scale > 1.0

        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt,
            negative_prompt,
            do_classifier_free_guidance,
            num_videos_per_prompt=num_videos_per_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            max_sequence_length=max_sequence_length,
            device=device,
        )
        in_prompt_embeds = negative_prompt_embeds + prompt_embeds if do_classifier_free_guidance else prompt_embeds

        if isinstance(self.scheduler, FlowMatchEulerDiscreteScheduler):
            timesteps, num_inference_steps = self._set_flow_match_timesteps(
                num_inference_steps,
                device,
                timesteps,
                shift,
            )
        elif isinstance(self.scheduler, FlowUniPCMultistepScheduler):
            self.scheduler.set_timesteps(num_inference_steps, device=device, shift=shift)
            timesteps = self.scheduler.timesteps
        elif isinstance(self.scheduler, FlowDPMSolverMultistepScheduler):
            sampling_sigmas = get_sampling_sigmas(num_inference_steps, shift)
            timesteps, _ = retrieve_timesteps(self.scheduler, device=device, sigmas=sampling_sigmas)
        else:
            timesteps, num_inference_steps = retrieve_timesteps(self.scheduler, num_inference_steps, device, timesteps)
        self._num_timesteps = len(timesteps)
        
        logging.info(f"\033[95m[Inference] Timesteps: {timesteps} ...\033[0m")

        if comfyui_progressbar:
            from comfy.utils import ProgressBar

            pbar = ProgressBar(num_inference_steps + 2)

        latent_channels = self.vae.config.latent_channels
        latents = self.prepare_latents(
            batch_size * num_videos_per_prompt,
            latent_channels,
            num_frames,
            height,
            width,
            weight_dtype,
            device,
            generator,
            latents,
        )
        if comfyui_progressbar:
            pbar.update(1)

        y = self.prepare_gear_condition(
            video,
            mask_video,
            latents,
            batch_size,
            height,
            width,
            weight_dtype,
            device,
            generator,
            do_classifier_free_guidance,
        )  # [B, 20, F, h, w]

        num_condition_latent_frames = num_history_condition if using_history_memory else 1
        if prepared_y_condition is not None:
            # Latents re-encoded from decoded frames accumulate error over the chunks, so the
            # generated latents of the history frames replace the encoded ones.
            prepared_y_condition = prepared_y_condition.to(device=device, dtype=weight_dtype)
            num_condition_latent_frames = prepared_y_condition.shape[2]
            y[:, 4:, :num_condition_latent_frames] = prepared_y_condition

        # Clean latents and fixed noise of the condition frames, for `use_denoise_history`.
        history_condition_clean_latents = y[:, 4:, :num_condition_latent_frames].to(device=device, dtype=weight_dtype)
        history_condition_noise = latents[:, :, :num_condition_latent_frames].detach().clone()

        control_camera_latents = None
        if control_camera_video is not None:
            control_camera_latents = control_camera_video.to(device=device, dtype=weight_dtype)

        if latent_correspondence is not None:
            if latent_correspondence.ndim == 4 and latent_correspondence.shape[-1] == 3:
                latent_correspondence = latent_correspondence.unsqueeze(0)
            if latent_correspondence.ndim == 5 and latent_correspondence.shape[1] == 3:
                pass
            elif latent_correspondence.ndim == 5 and latent_correspondence.shape[-1] == 3:
                latent_correspondence = latent_correspondence.permute(0, 4, 1, 2, 3)
            elif latent_correspondence.ndim == 6 and latent_correspondence.shape[1] == 3:
                pass
            elif latent_correspondence.ndim == 6 and latent_correspondence.shape[-1] == 3:
                latent_correspondence = latent_correspondence.permute(0, 5, 1, 2, 3, 4)
            expected_ndim = 6 if using_history_memory else 5
            if latent_correspondence.ndim != expected_ndim or latent_correspondence.shape[1] != 3:
                raise ValueError(
                    "`latent_correspondence` must have shape [B,3,F,H,W] / [B,F,H,W,3] "
                    "or history shape [B,3,F,H,W,N_cond] / [B,F,H,W,N_cond,3], "
                    f"but got {tuple(latent_correspondence.shape)}."
                )
            if latent_correspondence.shape[0] == 1 and batch_size > 1:
                latent_correspondence = latent_correspondence.expand(
                    batch_size,
                    *([-1] * (latent_correspondence.ndim - 1)),
                )
            elif latent_correspondence.shape[0] != batch_size:
                raise ValueError(
                    f"Correspondence batch size {latent_correspondence.shape[0]} does not match prompt batch size {batch_size}."
                )
            latent_correspondence = latent_correspondence.to(device=device, dtype=torch.long)

        if rope_frame_indices is not None:
            rope_frame_indices = torch.as_tensor(rope_frame_indices, device=device, dtype=torch.long)
            if rope_frame_indices.ndim == 1:
                rope_frame_indices = rope_frame_indices.unsqueeze(0)
            if rope_frame_indices.ndim != 2:
                raise ValueError(
                    "`rope_frame_indices` must have shape [F] or [B,F], "
                    f"but got {tuple(rope_frame_indices.shape)}."
                )
            if rope_frame_indices.shape[0] == 1 and batch_size > 1:
                rope_frame_indices = rope_frame_indices.expand(batch_size, -1)
            elif rope_frame_indices.shape[0] != batch_size:
                raise ValueError(
                    f"RoPE frame index batch size {rope_frame_indices.shape[0]} does not match prompt batch size {batch_size}."
                )

        if clip_context is not None:
            clip_context = clip_context.to(device, weight_dtype)
        elif clip_image is not None:
            clip_image = TF.to_tensor(clip_image).sub_(0.5).div_(0.5).to(device, weight_dtype)
            clip_context = self.clip_image_encoder([clip_image[:, None, :, :]])
        else:
            black = Image.new("RGB", (512, 512), color=(0, 0, 0))
            clip_image = TF.to_tensor(black).sub_(0.5).div_(0.5).to(device, weight_dtype)
            clip_context = torch.zeros_like(self.clip_image_encoder([clip_image[:, None, :, :]]))
        if comfyui_progressbar:
            pbar.update(1)

        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)
        target_shape = (
            self.vae.latent_channels,
            num_frames,
            width // self.vae.spatial_compression_ratio,
            height // self.vae.spatial_compression_ratio,
        )
        seq_len = math.ceil(
            (target_shape[2] * target_shape[3])
            / (self.transformer.config.patch_size[1] * self.transformer.config.patch_size[2])
            * target_shape[1]
        )

        scheduler_order = getattr(self.scheduler, "order", 1)
        num_warmup_steps = max(len(timesteps) - num_inference_steps * scheduler_order, 0)
        self.transformer.num_inference_steps = len(timesteps)
        denoising_latent_indices = []
        denoising_latents = []
        if return_denoising_latents:
            if max_denoising_latent_steps <= 0:
                raise ValueError("`max_denoising_latent_steps` must be positive.")
            num_saved_steps = min(len(timesteps), max_denoising_latent_steps)
            if num_saved_steps == len(timesteps):
                denoising_latent_indices = list(range(len(timesteps)))
            elif num_saved_steps == 1:
                denoising_latent_indices = [len(timesteps) - 1]
            else:
                denoising_latent_indices = sorted(
                    {round(i * (len(timesteps) - 1) / (num_saved_steps - 1)) for i in range(num_saved_steps)}
                )

        with self.progress_bar(total=len(timesteps)) as progress_bar:
            for i, t in enumerate(timesteps):
                self.transformer.current_steps = i
                if self.interrupt:
                    continue

                # Keep the condition frames on the noising trajectory of their clean latents.
                if use_denoise_history: # ! optional
                    sigmas = self._get_timestep_sigmas(t, latents)
                    latents[:, :, :num_condition_latent_frames] = (1.0 - sigmas) * history_condition_clean_latents + sigmas * history_condition_noise

                latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
                if hasattr(self.scheduler, "scale_model_input"):
                    latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
                # Accelerate may wrap the prepared transformer so its output is
                # converted to float32. Keep the next model input aligned with
                # the model weights instead of letting inference drift to fp32.
                latent_model_input = latent_model_input.to(device=device, dtype=weight_dtype)

                y_input = torch.cat([y] * 2) if do_classifier_free_guidance else y
                y_camera_input = None
                if control_camera_latents is not None:
                    y_camera_input = (
                        torch.cat([control_camera_latents] * 2)
                        if do_classifier_free_guidance
                        else control_camera_latents
                    )
                clip_context_input = torch.cat([clip_context] * 2) if do_classifier_free_guidance else clip_context
                correspondence_input = (
                    torch.cat([latent_correspondence] * 2)
                    if do_classifier_free_guidance and latent_correspondence is not None
                    else latent_correspondence
                )
                rope_frame_indices_input = (
                    torch.cat([rope_frame_indices] * 2)
                    if do_classifier_free_guidance and rope_frame_indices is not None
                    else rope_frame_indices
                )
                timestep = t.expand(latent_model_input.shape[0])

                with torch.cuda.amp.autocast(dtype=weight_dtype), torch.cuda.device(device=device):
                    noise_pred = self.transformer(
                        x=latent_model_input,                # [B, 16, F, h, w]
                        context=in_prompt_embeds,
                        t=timestep,
                        seq_len=seq_len,
                        y=y_input.to(device, weight_dtype),  # [B, 20, F, h, w]
                        y_camera=y_camera_input,
                        clip_fea=clip_context_input,

                        warp_correspondence=correspondence_input,  # [B, 3, F, h', w'(, N_cond)]
                        using_history_memory=using_history_memory,
                        rope_frame_indices=rope_frame_indices_input,
                    )

                if do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)

                latents: Any | FloatTensor | None = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]
                if i in denoising_latent_indices:
                    denoising_latents.append(latents.detach().cpu())

                if callback_on_step_end is not None:
                    callback_kwargs = {k: locals()[k] for k in callback_on_step_end_tensor_inputs}
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)
                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                    negative_prompt_embeds = callback_outputs.pop("negative_prompt_embeds", negative_prompt_embeds)

                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % scheduler_order == 0):
                    progress_bar.update()
                if comfyui_progressbar:
                    pbar.update(1)

        final_latents = latents.detach().cpu() if return_final_latents else None
        final_condition_latents = y[:, 4:].detach().cpu() if return_final_latents else None

        if output_type == "pil":
            video = torch.from_numpy(self.decode_latents(latents))
            denoising_videos = [
                torch.from_numpy(self.decode_latents(step_latents.to(device=device, dtype=latents.dtype)))
                for step_latents in denoising_latents
            ]
        else:
            video = latents
            denoising_videos = denoising_latents

        self.maybe_free_model_hooks()
        if not return_dict:
            outputs = [video]
            if return_denoising_latents:
                outputs.append(denoising_videos)
            if return_final_latents:
                outputs.append(final_latents)
            return tuple(outputs) if len(outputs) > 1 else video
        output = WanPipelineOutput(videos=video)
        if return_denoising_latents:
            output.denoising_videos = denoising_videos
        if return_final_latents:
            output.final_latents = final_latents
            output.condition_latents = final_condition_latents
        return output
