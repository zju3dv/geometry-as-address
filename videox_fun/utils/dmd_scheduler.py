"""Few-step sampler for the DMD2-distilled GEAR student.

The distilled generator is not an ODE integrator: at every timestep it predicts
x0 directly, and its next input is that prediction re-noised to the next
timestep. `simulate_student_rollout` in `train_14b_dmd.py` is exactly that loop,
and this scheduler exposes it through the `set_timesteps`/`step` interface so
`WanGearPipeline.__call__` can drive it without a second sampling loop.

Two details keep inference on the same schedule the distillation used:

* The requested timesteps are snapped onto the constructor-state schedule of
  `FlowMatchEulerDiscreteScheduler`, which is the schedule `train_14b_dmd.py`
  reads its sigmas from. `set_timesteps(n)` would instead re-apply the shift on
  top of an already shifted grid, so a requested 750 would land on a different
  sigma than the student ever saw.
* `sigmas` is kept index-aligned with `timesteps` (no appended zero) because the
  x0 prediction of the last step is the sample itself, so no sigma after the
  final timestep is ever needed.
"""

import json
import os
from typing import List, Optional, Sequence, Tuple, Union

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteSchedulerOutput,
)
from diffusers.utils.torch_utils import randn_tensor

# The schedule of VideoX-Fun's train_distill.py: it reads `--denoising_step_indices_list
# 1000 750 500 250` as positions on the shift=5 grid (unshifted t = 1, 0.75, 0.5, 0.25), which
# lands on sigma = 1.0 / 0.9375 / 0.8333 / 0.625. Timesteps here are snapped by value, so the
# list is written out already shifted.
DEFAULT_DENOISING_STEP_LIST: Tuple[float, ...] = (1000.0, 937.5, 833.3333, 625.0)
# What a checkpoint without DMD_SCHEDULE_FILENAME next to its LoRA was trained on.
LEGACY_DENOISING_STEP_LIST: Tuple[float, ...] = (1000.0, 750.0, 500.0, 250.0)
DMD_SCHEDULE_FILENAME = "dmd_schedule.json"


def save_checkpoint_denoising_step_list(checkpoint_dir: str, denoising_step_list: Sequence[float]) -> None:
    with open(os.path.join(checkpoint_dir, DMD_SCHEDULE_FILENAME), "w") as f:
        json.dump({"denoising_step_list": [float(t) for t in denoising_step_list]}, f, indent=2)


def load_checkpoint_denoising_step_list(checkpoint_dir: str) -> Optional[List[float]]:
    """The schedule recorded by `save_checkpoint_denoising_step_list`, or None if there is none."""
    path = os.path.join(checkpoint_dir, DMD_SCHEDULE_FILENAME)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return [float(t) for t in json.load(f)["denoising_step_list"]]


class DMDFlowMatchScheduler(FlowMatchEulerDiscreteScheduler):
    """Flow-matching scheduler that samples with the DMD2 student rollout.

    Args:
        denoising_step_list: Decreasing timesteps of the distilled sampler. Must
            match `--denoising_step_list` of the distillation run.
    """

    def __init__(
        self,
        denoising_step_list: Sequence[float] = DEFAULT_DENOISING_STEP_LIST,
        **kwargs,
    ):
        super().__init__(**kwargs)
        # Snapshotted before any set_timesteps call rewrites them in place.
        self._distillation_timesteps = self.timesteps.clone().cpu().float()
        self._distillation_sigmas = self.sigmas.clone().cpu().float()
        self.set_timesteps(denoising_step_list=denoising_step_list)

    @property
    def denoising_step_list(self) -> List[float]:
        return [float(timestep) for timestep in self.timesteps]

    def snap_to_distillation_schedule(
        self,
        requested_timesteps: Sequence[float],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the (timesteps, sigmas) entries closest to `requested_timesteps`."""
        requested = torch.tensor([float(timestep) for timestep in requested_timesteps], dtype=torch.float32)
        if requested.numel() == 0:
            raise ValueError("`denoising_step_list` must contain at least one timestep.")
        if sorted(requested.tolist(), reverse=True) != requested.tolist():
            raise ValueError(f"`denoising_step_list` must be strictly decreasing, got {requested.tolist()}.")

        indices = torch.argmin(
            (self._distillation_timesteps.unsqueeze(0) - requested.unsqueeze(1)).abs(),
            dim=1,
        )
        return self._distillation_timesteps[indices], self._distillation_sigmas[indices]

    def set_timesteps(
        self,
        num_inference_steps: Optional[int] = None,
        device: Optional[Union[str, torch.device]] = None,
        shift: Optional[float] = None,
        denoising_step_list: Optional[Sequence[float]] = None,
        **kwargs,
    ) -> None:
        # The pipeline forwards its own `--num_inference_steps` here; the number of
        # steps is a property of the distilled student, so it is ignored on purpose.
        if shift is not None and abs(float(shift) - float(self.config.shift)) > 1e-6:
            raise ValueError(
                f"DMDFlowMatchScheduler was built with shift={float(self.config.shift)} but sampling "
                f"requested shift={float(shift)}. The distilled timesteps are snapped onto the "
                "shift the student was trained with, so they cannot be re-shifted here."
            )

        if denoising_step_list is None:
            denoising_step_list = getattr(self, "timesteps", None)
            if denoising_step_list is None:
                denoising_step_list = DEFAULT_DENOISING_STEP_LIST
        timesteps, sigmas = self.snap_to_distillation_schedule(denoising_step_list)

        # The rollout starts from pure noise, which is only a valid x_t at the first
        # timestep if that timestep carries sigma ~ 1.
        first_sigma = float(sigmas[0])
        if first_sigma < 0.999:
            raise ValueError(
                f"The first denoising step t={float(timesteps[0]):.2f} has sigma={first_sigma:.4f}, but the "
                "DMD rollout starts from pure noise (sigma=1). Start the list at the noisiest timestep, "
                f"e.g. {float(self._distillation_timesteps[0]):.0f}."
            )

        self.timesteps = timesteps.to(device=device)
        self.sigmas = sigmas
        self.num_inference_steps = len(timesteps)
        self._step_index = None
        self._begin_index = None

    def scale_model_input(self, sample: torch.Tensor, timestep: Optional[torch.Tensor] = None) -> torch.Tensor:
        return sample

    def index_for_timestep(self, timestep, schedule_timesteps: Optional[torch.Tensor] = None) -> int:
        if schedule_timesteps is None:
            schedule_timesteps = self.timesteps
        schedule_timesteps = schedule_timesteps.to(dtype=torch.float32).flatten().cpu()
        query = torch.as_tensor(timestep, dtype=torch.float32).flatten()[0].cpu()
        return int(torch.argmin((schedule_timesteps - query).abs()).item())

    def step(
        self,
        model_output: torch.Tensor,
        timestep: Union[float, torch.Tensor],
        sample: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        return_dict: bool = True,
        **kwargs,
    ) -> Union[FlowMatchEulerDiscreteSchedulerOutput, Tuple]:
        """Predict x0 from the flow prediction and re-noise it to the next timestep."""
        step_index = self.index_for_timestep(timestep)
        sigma = self.sigmas[step_index].to(device=sample.device, dtype=torch.float64)

        # fp64 keeps x0 = x_t - sigma_t * v stable at the sigma ~ 1 end, matching
        # `convert_flow_pred_to_x0` in train_14b_dmd.py.
        pred_x0 = sample.double() - sigma * model_output.double()

        if step_index + 1 < len(self.timesteps):
            next_sigma = self.sigmas[step_index + 1].to(device=sample.device, dtype=torch.float64)
            noise = randn_tensor(
                sample.shape,
                generator=generator,
                device=sample.device,
                dtype=torch.float32,
            ).double()
            prev_sample = (1.0 - next_sigma) * pred_x0 + next_sigma * noise
        else:
            prev_sample = pred_x0

        prev_sample = prev_sample.to(dtype=sample.dtype)
        self._step_index = step_index + 1

        if not return_dict:
            return (prev_sample,)
        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev_sample)
