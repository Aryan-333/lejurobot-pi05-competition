"""
PI05 Policy Wrapper for the Kuavo Data Challenge evaluation pipeline.

Wraps the lerobot PI05Policy with its pre/postprocessors into a single object
that implements the interface expected by sim_auto_test.py (eval, to, reset,
config, select_action). The wrapper owns all preprocessing (normalization,
language tokenization) and postprocessing (action unnormalization) internally,
so the outer evaluation loop should use identity pre/postprocessors.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.factory import make_pre_post_processors

logger = logging.getLogger("pi05_wrapper")


@dataclass
class _PI05WrapperConfig:
    """Shim config to satisfy sim_auto_test.py's access to policy.config.*"""
    n_obs_steps: int = 1
    input_features: Dict[str, Any] = field(default_factory=dict)
    output_features: Dict[str, Any] = field(default_factory=dict)


class PI05PolicyWrapper:
    """
    Self-contained PI05 policy that absorbs all pre/postprocessing.

    The outer evaluation loop calls:
        observation = preprocessor(observation)   # identity
        action = policy.select_action(observation) # this wrapper
        action = postprocessor(action)            # identity

    Internally this wrapper does:
        1. Inject the task description string into the observation
        2. Run the checkpoint's preprocessor (normalize state, tokenize language, etc.)
        3. Call PI05Policy.select_action (VLA diffusion inference)
        4. Run the checkpoint's postprocessor (unnormalize action)
        5. Return the action tensor
    """

    def __init__(
        self,
        pretrained_path: Path,
        task_description: str,
        device: torch.device = torch.device("cuda"),
    ):
        self._task_description = task_description
        self._device = device

        self._disable_cudnn_sdpa()

        logger.info(f"Loading PI05 from {pretrained_path}")
        self._policy = PI05Policy.from_pretrained(pretrained_path, strict=False)
        self._policy.eval()
        self._policy.to(device)

        # Look for preprocessor JSONs in the pretrained_path itself first,
        # then fall back to parent (baseline convention: parent of epoch dir)
        if (pretrained_path / "policy_preprocessor.json").exists():
            processor_dir = pretrained_path
        elif "/epoch" in str(pretrained_path):
            processor_dir = Path(str(pretrained_path).split("/epoch", 1)[0])
        else:
            processor_dir = pretrained_path.parent
        logger.info(f"Loading pre/postprocessors from {processor_dir}")
        self._preprocessor, self._postprocessor = make_pre_post_processors(
            None, processor_dir
        )

        self._config = _PI05WrapperConfig(
            n_obs_steps=self._policy.config.n_obs_steps,
            input_features={
                k: {"type": v.type.name, "shape": list(v.shape)}
                for k, v in self._policy.config.input_features.items()
            },
            output_features={
                k: {"type": v.type.name, "shape": list(v.shape)}
                for k, v in self._policy.config.output_features.items()
            },
        )

        logger.info(
            f"PI05PolicyWrapper ready | task='{task_description}' | "
            f"n_obs_steps={self._config.n_obs_steps} | device={device}"
        )

    # ------ Interface expected by sim_auto_test.py ------

    @property
    def config(self) -> _PI05WrapperConfig:
        return self._config

    def eval(self):
        self._policy.eval()
        return self

    def to(self, device):
        self._device = device
        self._policy.to(device)
        return self

    def reset(self):
        self._policy.reset()

    @torch.inference_mode()
    def select_action(self, observation: dict) -> torch.Tensor:
        """
        Full inference pipeline: fix shapes -> inject task -> preprocess -> infer -> postprocess.

        Args:
            observation: Raw observation dict from KuavoSimEnv (gym).
                Keys like "observation.images.head_cam_h", "observation.state", etc.

        Returns:
            Action tensor of shape (1, action_dim) ready for env.step().
        """
        observation = self._fix_depth_channels(observation)
        observation["task"] = self._task_description
        observation = self._preprocessor(observation)

        action = self._policy.select_action(observation)

        action = self._postprocessor(action)
        action = self._clamp_gripper_channels(action)
        return action

    @staticmethod
    def _disable_cudnn_sdpa():
        """Blackwell (sm_103) cuDNN may lack valid SDPA execution plans.
        Disable the cuDNN backend for scaled_dot_product_attention so PyTorch
        falls back to the FlashAttention or Math kernel instead."""
        try:
            torch.backends.cuda.enable_cudnn_sdp(False)
            logger.info("Disabled cuDNN SDPA backend (Blackwell compatibility)")
        except AttributeError:
            torch.backends.cudnn.enabled = False
            logger.info("Disabled cuDNN entirely (older PyTorch, no per-backend toggle)")

    @staticmethod
    def _fix_depth_channels(observation: dict) -> dict:
        """
        The simulator returns depth as (B, 1, H, W) but PI05 was trained on
        (B, 3, H, W) depth (the rosbag-to-lerobot conversion repeats the channel).
        Expand 1-channel depth to 3-channel to match training format.
        """
        for key in list(observation.keys()):
            if "depth" not in key:
                continue
            tensor = observation[key]
            if not isinstance(tensor, torch.Tensor):
                continue
            if tensor.dim() == 4 and tensor.shape[1] == 1:
                observation[key] = tensor.expand(-1, 3, -1, -1).contiguous()
        return observation

    @staticmethod
    def _clamp_gripper_channels(action: torch.Tensor) -> torch.Tensor:
        """Clamp gripper channels to [0, 1] to match Kuavo action bounds."""
        if not isinstance(action, torch.Tensor):
            return action
        if action.ndim == 2 and action.shape[-1] >= 16:
            action = action.clone()
            action[..., 7] = torch.clamp(action[..., 7], 0.0, 1.0)
            action[..., 15] = torch.clamp(action[..., 15], 0.0, 1.0)
        return action

    @classmethod
    def from_pretrained(
        cls,
        pretrained_path: Path,
        task_description: str = "Toy Sorting",
        device: torch.device = torch.device("cuda"),
        **kwargs,
    ) -> "PI05PolicyWrapper":
        return cls(
            pretrained_path=pretrained_path,
            task_description=task_description,
            device=device,
        )
