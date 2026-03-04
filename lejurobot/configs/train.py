from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from lerobot.configs.train import TrainPipelineConfig


@dataclass
class TrainPipelineConfigLejuRobot(TrainPipelineConfig):
    """
    Base training configuration for LejuRobot (single GPU).
    
    Attributes:
        split_ratio: Fraction of episodes reserved for training (rest is used for eval).
        only_last_best: When True, keeps only 'last' and 'best' checkpoints.
        num_eval_batches: Number of batches to use for evaluation.
        eval_batch_size: Batch size for evaluation. If None, uses the training batch_size.
            Set lower than batch_size to avoid OOM during eval.
        early_stopping_patience: Stop training if best_mean doesn't improve for this many
            consecutive evaluations. 0 disables early stopping.
    """
    # Train/eval split
    split_ratio: float = 0.8
    
    # Checkpoint management
    only_last_best: bool = True
    
    # Evaluation configuration
    num_eval_batches: int = 50
    eval_batch_size: Optional[int] = None

    # Early stopping (0 = disabled)
    early_stopping_patience: int = 0

    def _has_resumable_checkpoint(self) -> bool:
        return (
            isinstance(self.output_dir, Path)
            and self.output_dir.is_dir()
            and (self.output_dir / "checkpoints" / "last" / "resume_state.json").exists()
        )

    def validate(self) -> None:
        # Detect if we have a resumable "last" checkpoint in output_dir
        self._auto_resume = not self.resume and self._has_resumable_checkpoint()

        if self._auto_resume:
            # Temporarily rename output_dir so parent's validate() doesn't see
            # an existing directory and raise FileExistsError, and so it doesn't
            # enter the resume-from-config_path codepath.
            real_output_dir = self.output_dir
            self.output_dir = None  # let parent generate a throwaway path
            super().validate()
            self.output_dir = real_output_dir
            self.resume = True
        else:
            super().validate()


@dataclass
class DistributedTrainConfig(TrainPipelineConfigLejuRobot):
    """
    Extended training configuration for distributed (multi-GPU) training with DDP.
    
    Inherits all parameters from TrainPipelineConfigLejuRobot and adds DDP-specific options.
    
    Attributes:
        gradient_accumulation_steps: Number of steps to accumulate gradients before update.
            Effective batch size = batch_size * num_gpus * gradient_accumulation_steps
        sync_batch_norms: Convert BatchNorm to SyncBatchNorm for multi-GPU consistency.
        find_unused_parameters: DDP option to detect unused parameters in backward pass.
            Required for models with conditional computation paths.
        broadcast_buffers: Sync model buffers (like BatchNorm stats) across GPUs.
        enable_profiling: Enable torch.profiler for performance analysis.
        profiling_warmup_steps: Number of warmup steps before profiling starts.
        profiling_active_steps: Number of steps to profile after warmup.
        profiling_output_dir: Directory to save profiling traces (defaults to output_dir/profiling).
    """
    # Gradient Accumulation for larger effective batch sizes
    # Formula: effective_batch = batch_size * world_size * gradient_accumulation_steps
    gradient_accumulation_steps: int = 1
    
    # DDP configuration
    sync_batch_norms: bool = False  # Convert BatchNorm to SyncBatchNorm
    find_unused_parameters: bool = True  # Required for some models with conditional paths
    broadcast_buffers: bool = True  # Sync buffers like BatchNorm running stats
    
    # Profiling configuration (optional, for debugging performance)
    enable_profiling: bool = False
    profiling_warmup_steps: int = 5
    profiling_active_steps: int = 10
    profiling_output_dir: Optional[str] = None
