"""
TAWRA N1 Smart Packer Environment
==================================

Gymnasium environment for OBB optimization with Curriculum Learning.

The agent learns to predict an OBB that:
1. CONTAINS the object (hard constraint via quadratic penalty)
2. MINIMIZES volume (soft objective)

Curriculum Phases:
- Phase A: Translation only (cx, cy, cz)
- Phase B: Translation + Scale (w, h, d)
- Phase C: Full (+ rotation θ)

Author: TAWRA Team
Date: December 2025
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from typing import Dict, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path

# Import TAWRA modules
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from core.geometry.projections import DifferentiableProjector
from core.geometry.transformations import OBBTransform, compute_aabb_from_voxels
from core.rewards import N1RewardCalculator, N1RewardConfig


@dataclass
class CurriculumPhase:
    """Configuration for a curriculum learning phase."""
    name: str
    freeze_rotation: bool
    freeze_scale: bool
    freeze_translation: bool
    target_coverage: float  # Advance to next phase when achieved
    max_steps: int


# Curriculum phases definition
CURRICULUM_PHASES = {
    'A': CurriculumPhase(
        name='Translation',
        freeze_rotation=True,
        freeze_scale=True,
        freeze_translation=False,
        target_coverage=0.95,
        max_steps=50
    ),
    'B': CurriculumPhase(
        name='Translation+Scale',
        freeze_rotation=True,
        freeze_scale=False,
        freeze_translation=False,
        target_coverage=0.98,
        max_steps=75
    ),
    'C': CurriculumPhase(
        name='Full',
        freeze_rotation=False,
        freeze_scale=False,
        freeze_translation=False,
        target_coverage=0.99,
        max_steps=100
    )
}


class N1SmartPackerEnv(gym.Env):
    """
    N1 OBB Optimization Environment.
    
    Observation Space:
        - 6 silhouettes (6, H, W)
        - Current OBB parameters (9): center(3) + extents(3) + rotation(3)
    
    Action Space:
        - Continuous adjustments to OBB parameters
        - Dimension depends on curriculum phase
    
    Reward:
        R_N1 = R_fit + R_volume + R_aspect
        (See core/rewards.py for details)
    """
    
    metadata = {'render_modes': ['human', 'rgb_array']}
    
    def __init__(
        self,
        silhouette_size: int = 64,
        curriculum_phase: str = 'A',
        max_steps: int = 50,
        device: str = 'cpu',
        reward_config: Optional[N1RewardConfig] = None
    ):
        super().__init__()
        
        self.silhouette_size = silhouette_size
        self.device = torch.device(device)
        self.max_steps = max_steps
        
        # Curriculum setup
        self.curriculum_phase = curriculum_phase
        self.phase_config = CURRICULUM_PHASES[curriculum_phase]
        
        # Action dimension depends on phase
        self._setup_action_space()
        
        # Observation space: silhouettes + OBB params
        self.observation_space = spaces.Dict({
            'silhouettes': spaces.Box(
                low=0, high=1,
                shape=(6, silhouette_size, silhouette_size),
                dtype=np.float32
            ),
            'obb_params': spaces.Box(
                low=-2, high=2,
                shape=(9,),  # center(3) + extents(3) + rotation(3)
                dtype=np.float32
            )
        })
        
        # Reward calculator
        self.reward_config = reward_config or N1RewardConfig()
        self.reward_calculator = N1RewardCalculator(self.reward_config)
        
        # Projector
        self.projector = DifferentiableProjector(
            image_size=silhouette_size,
            softness=15.0
        ).to(self.device)
        
        # State
        self.current_step = 0
        self.gt_silhouettes = None
        self.gt_voxels = None
        self.obb = None
        self.max_volume = 1.0
        
        # Metrics
        self.episode_rewards = []
        self.best_coverage = 0.0
    
    def _setup_action_space(self):
        """Configure action space based on curriculum phase."""
        phase = self.phase_config
        
        # Count active dimensions
        dims = 0
        self.action_mapping = []
        
        if not phase.freeze_translation:
            dims += 3
            self.action_mapping.extend(['cx', 'cy', 'cz'])
        
        if not phase.freeze_scale:
            dims += 3
            self.action_mapping.extend(['w', 'h', 'd'])
        
        if not phase.freeze_rotation:
            dims += 3
            self.action_mapping.extend(['rx', 'ry', 'rz'])
        
        # Action bounds: small adjustments per step
        self.action_space = spaces.Box(
            low=-0.1,
            high=0.1,
            shape=(dims,),
            dtype=np.float32
        )
        
        self.action_dim = dims
    
    def set_curriculum_phase(self, phase: str):
        """Switch curriculum phase."""
        if phase not in CURRICULUM_PHASES:
            raise ValueError(f"Unknown phase: {phase}")
        
        self.curriculum_phase = phase
        self.phase_config = CURRICULUM_PHASES[phase]
        self._setup_action_space()
        
        print(f"[N1] Switched to Phase {phase}: {self.phase_config.name}")
    
    def load_asset(
        self,
        silhouettes: np.ndarray,
        voxels: Optional[np.ndarray] = None
    ):
        """
        Load an asset for training.
        
        Args:
            silhouettes: (6, H, W) binary silhouettes
            voxels: Optional (D, H, W) voxel grid for AABB initialization
        """
        self.gt_silhouettes = torch.from_numpy(silhouettes).float().to(self.device)
        
        # Estimate AABB from silhouettes (more reliable than voxels)
        # Silhouettes are in order: front, back, left, right, top, bottom
        center, extents = self._estimate_aabb_from_silhouettes(silhouettes)
        self.initial_center = center
        self.initial_extents = extents
        self.max_volume = 8.0 * np.prod(self.initial_extents) * 1.5
        
        if voxels is not None:
            self.gt_voxels = torch.from_numpy(voxels).float().to(self.device)
        else:
            self.gt_voxels = None
    
    def _estimate_aabb_from_silhouettes(
        self,
        silhouettes: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimate 3D AABB from 6 orthographic silhouettes.
        
        Uses the bounding boxes of each silhouette to infer 3D bounds.
        Silhouette order: front, back, left, right, top, bottom
        
        Args:
            silhouettes: (6, H, W) binary silhouettes
        
        Returns:
            center: (3,) normalized center [-1, 1]
            extents: (3,) normalized half-extents
        """
        H, W = silhouettes.shape[1], silhouettes.shape[2]
        
        def get_bbox(sil):
            """Get bounding box of white pixels in normalized coords."""
            white = np.where(sil > 0.5)
            if len(white[0]) == 0:
                return 0, 0, 0, 0  # Empty silhouette
            y_min, y_max = white[0].min(), white[0].max()
            x_min, x_max = white[1].min(), white[1].max()
            # Normalize to [-1, 1]
            return (
                (x_min / W) * 2 - 1,
                (x_max / W) * 2 - 1,
                (y_min / H) * 2 - 1,
                (y_max / H) * 2 - 1
            )
        
        # Front/back views (looking along Z): give X and Y bounds
        front_bbox = get_bbox(silhouettes[0])
        back_bbox = get_bbox(silhouettes[1])
        
        # Left/right views (looking along X): give Z and Y bounds
        left_bbox = get_bbox(silhouettes[2])
        right_bbox = get_bbox(silhouettes[3])
        
        # Top/bottom views (looking along Y): give X and Z bounds
        top_bbox = get_bbox(silhouettes[4])
        bottom_bbox = get_bbox(silhouettes[5])
        
        # Combine estimates (average across views that see each axis)
        # X: from front, back, top, bottom
        x_min = np.mean([front_bbox[0], back_bbox[0], top_bbox[0], bottom_bbox[0]])
        x_max = np.mean([front_bbox[1], back_bbox[1], top_bbox[1], bottom_bbox[1]])
        
        # Y: from front, back, left, right
        y_min = np.mean([front_bbox[2], back_bbox[2], left_bbox[2], right_bbox[2]])
        y_max = np.mean([front_bbox[3], back_bbox[3], left_bbox[3], right_bbox[3]])
        
        # Z: from left, right, top, bottom
        z_min = np.mean([left_bbox[0], right_bbox[0], top_bbox[2], bottom_bbox[2]])
        z_max = np.mean([left_bbox[1], right_bbox[1], top_bbox[3], bottom_bbox[3]])
        
        center = np.array([
            (x_min + x_max) / 2,
            (y_min + y_max) / 2,
            (z_min + z_max) / 2
        ], dtype=np.float32)
        
        extents = np.array([
            (x_max - x_min) / 2,
            (y_max - y_min) / 2,
            (z_max - z_min) / 2
        ], dtype=np.float32)
        
        # Ensure minimum extent
        extents = np.maximum(extents, 0.1)
        
        return center, extents
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict]:
        """Reset environment."""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.episode_rewards = []
        
        # Initialize OBB
        # Add small random perturbation to initial position
        noise = self.np_random.uniform(-0.1, 0.1, 3)
        center = self.initial_center + noise
        
        # Scale: start slightly larger to ensure coverage
        extents = self.initial_extents * 1.2
        
        # Rotation: start at zero
        rotation = np.array([0.0, 0.0, 0.0])
        
        self.obb = {
            'center': center.astype(np.float32),
            'extents': extents.astype(np.float32),
            'rotation': rotation.astype(np.float32)
        }
        
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, info
    
    def step(self, action: np.ndarray) -> Tuple[Dict, float, bool, bool, Dict]:
        """
        Execute one step.
        
        Args:
            action: OBB parameter adjustments
        
        Returns:
            observation, reward, terminated, truncated, info
        """
        self.current_step += 1
        
        # Apply action to OBB parameters
        self._apply_action(action)
        
        # Compute reward
        reward, metrics = self._compute_reward()
        self.episode_rewards.append(reward)
        
        # Check termination
        terminated = False
        truncated = self.current_step >= self.max_steps
        
        # Early termination if excellent coverage
        if metrics['coverage'] >= self.phase_config.target_coverage:
            terminated = True
            reward += 1.0  # Bonus for achieving target
        
        # Track best coverage
        self.best_coverage = max(self.best_coverage, metrics['coverage'])
        
        obs = self._get_observation()
        info = {**self._get_info(), **metrics}
        
        return obs, float(reward), terminated, truncated, info
    
    def _apply_action(self, action: np.ndarray):
        """Apply action to OBB parameters based on curriculum phase."""
        idx = 0
        
        if not self.phase_config.freeze_translation:
            self.obb['center'] += action[idx:idx+3]
            idx += 3
        
        if not self.phase_config.freeze_scale:
            # Ensure extents stay positive
            self.obb['extents'] = np.maximum(
                self.obb['extents'] + action[idx:idx+3],
                0.05
            )
            idx += 3
        
        if not self.phase_config.freeze_rotation:
            self.obb['rotation'] += action[idx:idx+3]
            # Clamp rotation to [-π, π]
            self.obb['rotation'] = np.clip(
                self.obb['rotation'],
                -np.pi, np.pi
            )
    
    def _compute_reward(self) -> Tuple[float, Dict]:
        """Compute N1 reward."""
        # Convert OBB to tensors
        center = torch.from_numpy(self.obb['center']).float().to(self.device)
        extents = torch.from_numpy(self.obb['extents']).float().to(self.device)
        rotation = torch.from_numpy(self.obb['rotation']).float().to(self.device)
        
        # Project OBB to silhouettes
        proj_silhouettes = self.projector(center, extents, rotation)
        
        # Compute R_fit
        r_fit, fit_metrics = self.reward_calculator.compute_r_fit(
            self.gt_silhouettes.unsqueeze(0),
            proj_silhouettes.unsqueeze(0)
        )
        
        # Compute volume
        volume = 8.0 * extents[0] * extents[1] * extents[2]
        
        # R_volume (only if containment satisfied)
        r_volume = self.reward_calculator.compute_r_volume(
            volume,
            torch.tensor(self.max_volume, device=self.device),
            fit_metrics['p_out']
        )
        
        # Total reward
        total_reward = r_fit.item() + r_volume.item()
        
        metrics = {
            'r_fit': r_fit.item(),
            'r_volume': r_volume.item(),
            'p_out': fit_metrics['p_out'].item(),
            'coverage': fit_metrics['coverage'].item(),
            'volume': volume.item(),
            'total_reward': total_reward
        }
        
        return total_reward, metrics
    
    def _get_observation(self) -> Dict[str, np.ndarray]:
        """Get current observation."""
        # Flatten OBB params
        obb_params = np.concatenate([
            self.obb['center'],
            self.obb['extents'],
            self.obb['rotation']
        ])
        
        return {
            'silhouettes': self.gt_silhouettes.cpu().numpy(),
            'obb_params': obb_params
        }
    
    def _get_info(self) -> Dict:
        """Get info dict."""
        return {
            'step': self.current_step,
            'phase': self.curriculum_phase,
            'phase_name': self.phase_config.name,
            'best_coverage': self.best_coverage
        }
    
    def render(self):
        """Render current state (optional)."""
        pass
    
    def close(self):
        """Cleanup."""
        pass


class N1VecEnvWrapper:
    """
    Vectorized environment wrapper for efficient batch training.
    """
    
    def __init__(
        self,
        num_envs: int,
        **env_kwargs
    ):
        self.num_envs = num_envs
        self.envs = [N1SmartPackerEnv(**env_kwargs) for _ in range(num_envs)]
    
    def reset(self):
        """Reset all environments."""
        obs_list = []
        info_list = []
        
        for env in self.envs:
            obs, info = env.reset()
            obs_list.append(obs)
            info_list.append(info)
        
        return self._stack_obs(obs_list), info_list
    
    def step(self, actions: np.ndarray):
        """Step all environments."""
        obs_list = []
        rewards = []
        terminateds = []
        truncateds = []
        infos = []
        
        for i, env in enumerate(self.envs):
            obs, reward, terminated, truncated, info = env.step(actions[i])
            
            # Auto-reset on termination
            if terminated or truncated:
                obs, reset_info = env.reset()
                info['final_info'] = info.copy()
            
            obs_list.append(obs)
            rewards.append(reward)
            terminateds.append(terminated)
            truncateds.append(truncated)
            infos.append(info)
        
        return (
            self._stack_obs(obs_list),
            np.array(rewards),
            np.array(terminateds),
            np.array(truncateds),
            infos
        )
    
    def _stack_obs(self, obs_list):
        """Stack observations from multiple envs."""
        return {
            'silhouettes': np.stack([o['silhouettes'] for o in obs_list]),
            'obb_params': np.stack([o['obb_params'] for o in obs_list])
        }
    
    def load_assets(self, silhouettes_batch, voxels_batch=None):
        """Load assets to each environment."""
        for i, env in enumerate(self.envs):
            voxels = voxels_batch[i] if voxels_batch is not None else None
            env.load_asset(silhouettes_batch[i], voxels)
    
    def set_curriculum_phase(self, phase: str):
        """Set curriculum phase for all environments."""
        for env in self.envs:
            env.set_curriculum_phase(phase)


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("N1 Smart Packer Environment - Test")
    print("=" * 60)
    
    # Create environment
    env = N1SmartPackerEnv(
        silhouette_size=64,
        curriculum_phase='A',
        max_steps=50
    )
    
    # Create synthetic silhouettes
    silhouettes = np.zeros((6, 64, 64), dtype=np.float32)
    silhouettes[:, 16:48, 16:48] = 1.0
    
    # Create synthetic voxels
    voxels = np.zeros((64, 64, 64), dtype=np.float32)
    voxels[16:48, 16:48, 16:48] = 1.0
    
    # Load asset
    env.load_asset(silhouettes, voxels)
    
    # Reset
    obs, info = env.reset()
    print(f"\nInitial observation:")
    print(f"  Silhouettes shape: {obs['silhouettes'].shape}")
    print(f"  OBB params: {obs['obb_params']}")
    print(f"  Phase: {info['phase_name']}")
    
    # Run a few steps
    print("\nRunning 10 steps...")
    total_reward = 0
    
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        if i % 3 == 0:
            print(f"  Step {i+1}: reward={reward:.4f}, coverage={info['coverage']:.2%}")
    
    print(f"\nTotal reward: {total_reward:.4f}")
    print(f"Best coverage: {info['best_coverage']:.2%}")
    
    # Test curriculum phase switch
    print("\n[TEST] Switching to Phase B...")
    env.set_curriculum_phase('B')
    print(f"  New action dim: {env.action_dim}")
    print(f"  Action mapping: {env.action_mapping}")
    
    print("\n" + "=" * 60)
    print("Test complete! ✓")
    print("=" * 60)
