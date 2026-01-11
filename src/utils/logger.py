"""
TAWRA Logging Utilities
=======================

TensorBoard logging and metrics tracking for N1 and N2 training.
"""

import os
from typing import Dict, Optional, Any
from datetime import datetime


class TrainingLogger:
    """
    TensorBoard logger for TAWRA training.
    
    Features:
    - Automatic run naming with timestamps
    - Curriculum phase tracking for N1
    - Resolution tracking for N2
    - Metric aggregation and smoothing
    """
    
    def __init__(
        self,
        log_dir: str = "logs",
        experiment_name: str = "tawra",
        use_tensorboard: bool = True
    ):
        """
        Initialize logger.
        
        Args:
            log_dir: Base directory for logs
            experiment_name: Name prefix for this experiment
            use_tensorboard: Whether to use TensorBoard (requires tensorboard)
        """
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        self.use_tensorboard = use_tensorboard
        
        # Create timestamped run directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_name = f"{experiment_name}_{timestamp}"
        self.run_dir = os.path.join(log_dir, self.run_name)
        os.makedirs(self.run_dir, exist_ok=True)
        
        # Initialize TensorBoard writer
        self.writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(self.run_dir)
                print(f"📊 TensorBoard logging to: {self.run_dir}")
            except ImportError:
                print("⚠️ TensorBoard not available, logging to console only")
                self.use_tensorboard = False
        
        # Metrics storage
        self.step = 0
        self.episode = 0
        self.metrics_buffer: Dict[str, list] = {}
        
    def log_scalar(
        self,
        tag: str,
        value: float,
        step: Optional[int] = None
    ):
        """Log a scalar value."""
        step = step if step is not None else self.step
        
        if self.writer:
            self.writer.add_scalar(tag, value, step)
        
        # Also store locally
        if tag not in self.metrics_buffer:
            self.metrics_buffer[tag] = []
        self.metrics_buffer[tag].append((step, value))
        
    def log_scalars(
        self,
        main_tag: str,
        tag_scalar_dict: Dict[str, float],
        step: Optional[int] = None
    ):
        """Log multiple scalars under a main tag."""
        step = step if step is not None else self.step
        
        if self.writer:
            self.writer.add_scalars(main_tag, tag_scalar_dict, step)
            
    def log_histogram(
        self,
        tag: str,
        values: Any,
        step: Optional[int] = None
    ):
        """Log a histogram of values."""
        step = step if step is not None else self.step
        
        if self.writer:
            self.writer.add_histogram(tag, values, step)
            
    def log_episode(
        self,
        reward: float,
        length: int,
        info: Optional[Dict[str, float]] = None
    ):
        """Log episode completion metrics."""
        self.episode += 1
        
        self.log_scalar("episode/reward", reward, self.episode)
        self.log_scalar("episode/length", length, self.episode)
        
        if info:
            for key, value in info.items():
                self.log_scalar(f"episode/{key}", value, self.episode)
                
    def log_n1_curriculum(
        self,
        phase: str,
        mean_reward: float,
        p_out: float,
        iou: float
    ):
        """Log N1 curriculum learning metrics."""
        phase_map = {"A": 0, "B": 1, "C": 2}
        phase_num = phase_map.get(phase, 0)
        
        self.log_scalar("n1/phase", phase_num)
        self.log_scalar("n1/mean_reward", mean_reward)
        self.log_scalar("n1/p_out", p_out)
        self.log_scalar("n1/iou", iou)
        
    def log_n2_progress(
        self,
        resolution: int,
        mean_reward: float,
        precision: float,
        recall: float,
        boundary_size: int
    ):
        """Log N2 sculpting progress."""
        self.log_scalar("n2/resolution", resolution)
        self.log_scalar("n2/mean_reward", mean_reward)
        self.log_scalar("n2/precision", precision)
        self.log_scalar("n2/recall", recall)
        self.log_scalar("n2/boundary_size", boundary_size)
        
    def log_training_step(
        self,
        loss: float,
        policy_loss: float,
        value_loss: float,
        entropy: float,
        learning_rate: float
    ):
        """Log PPO training step metrics."""
        self.step += 1
        
        self.log_scalar("train/loss", loss)
        self.log_scalar("train/policy_loss", policy_loss)
        self.log_scalar("train/value_loss", value_loss)
        self.log_scalar("train/entropy", entropy)
        self.log_scalar("train/learning_rate", learning_rate)
        
    def get_smoothed_metric(
        self,
        tag: str,
        window: int = 100
    ) -> Optional[float]:
        """Get smoothed (averaged) value of a metric over last N steps."""
        if tag not in self.metrics_buffer:
            return None
            
        values = self.metrics_buffer[tag][-window:]
        if not values:
            return None
            
        return sum(v[1] for v in values) / len(values)
        
    def save_checkpoint_info(
        self,
        checkpoint_path: str,
        metrics: Dict[str, float]
    ):
        """Log checkpoint save with associated metrics."""
        info_path = checkpoint_path.replace(".pt", "_info.txt")
        
        with open(info_path, "w") as f:
            f.write(f"Checkpoint: {checkpoint_path}\n")
            f.write(f"Step: {self.step}\n")
            f.write(f"Episode: {self.episode}\n")
            f.write("-" * 40 + "\n")
            for key, value in metrics.items():
                f.write(f"{key}: {value:.6f}\n")
                
    def close(self):
        """Close the logger and flush all data."""
        if self.writer:
            self.writer.close()
            print(f"📊 Logs saved to: {self.run_dir}")


def create_logger(
    agent_type: str,
    phase: Optional[str] = None,
    resolution: Optional[int] = None
) -> TrainingLogger:
    """
    Factory function to create appropriately named loggers.
    
    Args:
        agent_type: "n1" or "n2"
        phase: Curriculum phase for N1 ("A", "B", "C")
        resolution: Voxel resolution for N2 (16, 32, 64)
        
    Returns:
        Configured TrainingLogger instance
    """
    name_parts = [agent_type]
    
    if phase:
        name_parts.append(f"phase{phase}")
    if resolution:
        name_parts.append(f"res{resolution}")
        
    experiment_name = "_".join(name_parts)
    
    return TrainingLogger(
        log_dir="logs",
        experiment_name=experiment_name,
        use_tensorboard=True
    )
