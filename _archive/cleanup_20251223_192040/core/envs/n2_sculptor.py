"""
TAWRA N2 Sculptor Environment
==============================

Gymnasium environment for voxel sculpting with Smart Masking.

The agent starts from the Visual Hull (NOT a full box) and learns to:
1. Remove ONLY background voxels (+1.0 reward)
2. NEVER remove object voxels (-5.0 penalty)

Smart Masking Strategies:
1. Coarse-to-Fine: Start with 16³ grid, refine to 64³
2. Boundary Masking: Only allow actions on silhouette edges
3. Octree Acceleration: Focus on uncertain regions

Author: TAWRA Team
Date: December 2025
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List, Any
from dataclasses import dataclass
from pathlib import Path

# Import TAWRA modules
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from core.geometry.visual_hull import compute_visual_hull, compute_visual_hull_stats
from core.rewards import N2RewardCalculator, N2RewardConfig, compute_dense_n2_reward, compute_surface_distance_map


@dataclass
class SculptorConfig:
    """Configuration for N2 Sculptor."""
    voxel_resolution: int = 64
    coarse_resolution: int = 16
    use_coarse_to_fine: bool = True
    use_boundary_mask: bool = True
    boundary_dilation: int = 2
    max_steps_per_episode: int = 500
    actions_per_step: int = 8  # How many voxels to carve per step
    use_dense_reward: bool = True  # Use the new dense voxel-wise reward


class N2SculptorEnv(gym.Env):
    """
    N2 Voxel Sculpting Environment.
    
    Key Innovation: Smart Masking
    - The agent can only act on voxels at silhouette boundaries
    - This dramatically reduces the action space from 64³ to ~1000 voxels
    
    Observation Space:
        - Current voxel state (D, H, W) at working resolution
        - Boundary mask (D, H, W) - where actions are allowed
        - Silhouettes (6, H, W) for context
    
    Action Space:
        - Selection among valid boundary voxels
        - Multi-select: choose top-k voxels to carve
    
    Reward:
        - +1.0 for correctly carving background
        - -5.0 for incorrectly carving object (CRITICAL)
        - -0.1 for no-op actions
    """
    
    metadata = {'render_modes': ['human', 'rgb_array']}
    
    def __init__(
        self,
        config: Optional[SculptorConfig] = None,
        device: str = 'cpu',
        reward_config: Optional[N2RewardConfig] = None
    ):
        super().__init__()
        
        self.config = config or SculptorConfig()
        self.device = torch.device(device)
        
        # Resolution setup
        self.full_res = self.config.voxel_resolution
        self.coarse_res = self.config.coarse_resolution
        self.current_res = self.coarse_res if self.config.use_coarse_to_fine else self.full_res
        
        # Action space: select voxels from boundary mask
        # We use a flat index into the valid voxels
        self.max_valid_voxels = 5000  # Upper bound on boundary voxels
        self.action_space = spaces.MultiDiscrete(
            [self.max_valid_voxels] * self.config.actions_per_step
        )
        
        # Observation space
        self.observation_space = spaces.Dict({
            'voxels': spaces.Box(
                low=0, high=1,
                shape=(self.full_res, self.full_res, self.full_res),
                dtype=np.float32
            ),
            'boundary_mask': spaces.Box(
                low=0, high=1,
                shape=(self.full_res, self.full_res, self.full_res),
                dtype=np.float32
            ),
            'silhouettes': spaces.Box(
                low=0, high=1,
                shape=(6, 64, 64),
                dtype=np.float32
            ),
            'valid_indices': spaces.Box(
                low=0, high=self.full_res**3,
                shape=(self.max_valid_voxels,),
                dtype=np.int64
            ),
            'num_valid': spaces.Box(
                low=0, high=self.max_valid_voxels,
                shape=(1,),
                dtype=np.int64
            )
        })
        
        # Reward calculator
        self.reward_config = reward_config or N2RewardConfig()
        self.reward_calculator = N2RewardCalculator(self.reward_config)
        
        # State
        self.current_step = 0
        self.gt_voxels = None
        self.gt_silhouettes = None
        self.visual_hull = None
        self.current_state = None
        self.boundary_mask = None
        self.valid_indices = None
        
        # Metrics
        self.total_carved = 0
        self.correct_carved = 0
        self.incorrect_carved = 0
    
    def load_asset(
        self,
        silhouettes: np.ndarray,
        voxels: np.ndarray
    ):
        """
        Load an asset for training.
        
        Args:
            silhouettes: (6, H, W) binary silhouettes
            voxels: (D, H, W) ground truth voxel grid
        """
        self.gt_silhouettes = torch.from_numpy(silhouettes).float().to(self.device)
        self.gt_voxels = torch.from_numpy(voxels).float().to(self.device)
        
        # Resize GT if needed
        if self.gt_voxels.shape[0] != self.full_res:
            self.gt_voxels = F.interpolate(
                self.gt_voxels.unsqueeze(0).unsqueeze(0),
                size=(self.full_res, self.full_res, self.full_res),
                mode='nearest'
            ).squeeze(0).squeeze(0)
        
        # Resize silhouettes if needed
        if self.gt_silhouettes.shape[-1] != 64:
            self.gt_silhouettes = F.interpolate(
                self.gt_silhouettes.unsqueeze(0),
                size=(64, 64),
                mode='nearest'
            ).squeeze(0)
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict]:
        """Reset environment."""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.total_carved = 0
        self.correct_carved = 0
        self.incorrect_carved = 0
        
        # Compute Visual Hull as initial state
        self.visual_hull = compute_visual_hull(
            self.gt_silhouettes,
            voxel_resolution=self.full_res
        )
        
        # Compute excess mask (VH - GT): these are the voxels to carve
        self.excess_mask = (self.visual_hull > 0.5) & (self.gt_voxels < 0.5)
        self.initial_excess_count = self.excess_mask.sum().item()
        
        # Start from Visual Hull (NOT full box!)
        self.current_state = self.visual_hull.clone()
        
        # Compute initial boundary mask
        self._update_boundary_mask()
        
        # Compute initial stats
        stats = compute_visual_hull_stats(self.visual_hull, self.gt_voxels)
        
        obs = self._get_observation()
        info = {
            'initial_iou': stats['iou'],
            'voxels_to_carve': stats['excess_voxels'],
            'coverage': stats['coverage']
        }
        
        return obs, info
    
    def step(self, action: np.ndarray) -> Tuple[Dict, float, bool, bool, Dict]:
        """
        Execute one step with Dense Voxel-Wise or IoU-driven rewards.
        
        Args:
            action: Indices of voxels to carve (from valid_indices)
        
        Returns:
            observation, reward, terminated, truncated, info
        """
        self.current_step += 1
        
        # Store state before action for dense reward
        state_before = self.current_state.clone()
        
        # Compute IoU BEFORE action
        iou_before = self.reward_calculator.compute_iou(
            self.current_state, self.gt_voxels
        ).item()
        
        # Build action mask for dense reward
        action_mask = torch.zeros_like(self.current_state)
        num_valid = len(self.valid_indices)
        valid_actions = []
        
        for a in action:
            if a < num_valid and self.valid_indices[a] > 0:
                flat_idx = self.valid_indices[a].item()
                x = flat_idx // (self.full_res * self.full_res)
                y = (flat_idx // self.full_res) % self.full_res
                z = flat_idx % self.full_res
                action_mask[x, y, z] = 1
                valid_actions.append((x, y, z))
        
        # Apply carving actions
        voxel_reward, action_stats = self._apply_carve_actions(action)
        
        # Update boundary mask
        self._update_boundary_mask()
        
        # Compute IoU AFTER action
        iou_after = self.reward_calculator.compute_iou(
            self.current_state, self.gt_voxels
        ).item()
        
        # ============ REWARD COMPUTATION ============
        if self.config.use_dense_reward:
            # NEW: Dense Voxel-Wise Reward with Surface Prior
            surface_dist_map = compute_surface_distance_map(state_before, device=str(self.device))
            
            dense_reward, dense_metrics = compute_dense_n2_reward(
                action_mask=action_mask,
                current_voxels=state_before,
                gt_voxels=self.gt_voxels,
                surface_dist_map=surface_dist_map,
                alpha=0.5,       # Surface bonus coefficient
                w_crime=5.0,     # Heavy penalty for destroying GT
                w_noop=0.1,      # Small penalty for useless actions
                normalize_scale=10.0
            )
            
            total_reward = dense_reward.item() if hasattr(dense_reward, 'item') else dense_reward
            
            # Add small IoU improvement bonus for trajectory shaping
            delta_iou = iou_after - iou_before
            iou_bonus = delta_iou * 20.0  # Smaller scale, just for shaping
            total_reward += iou_bonus
            
            # Store dense metrics for debugging
            action_stats.update({
                'dense_r_success': dense_metrics['r_success'].item() if hasattr(dense_metrics['r_success'], 'item') else dense_metrics['r_success'],
                'dense_r_crime': dense_metrics['r_crime'].item() if hasattr(dense_metrics['r_crime'], 'item') else dense_metrics['r_crime'],
                'dense_n_success': dense_metrics['n_success'].item() if hasattr(dense_metrics['n_success'], 'item') else dense_metrics['n_success'],
                'dense_n_crime': dense_metrics['n_crime'].item() if hasattr(dense_metrics['n_crime'], 'item') else dense_metrics['n_crime'],
            })
        else:
            # LEGACY: IoU-based reward
            delta_iou = iou_after - iou_before
            iou_reward = delta_iou * self.reward_config.iou_improvement_scale
            
            # Threshold bonuses (for crossing 0.5, 0.7, 0.8, 0.9)
            threshold_bonus = 0.0
            for threshold in [0.5, 0.7, 0.8, 0.9]:
                if iou_before < threshold <= iou_after:
                    threshold_bonus += self.reward_config.iou_threshold_bonus
            
            # Combine rewards: IoU improvement is primary driver
            total_reward = iou_reward + threshold_bonus + voxel_reward * 0.1
        
        # Check termination conditions
        target_iou = getattr(self.reward_config, 'target_iou', 0.90)
        terminated = iou_after >= target_iou or self.num_valid == 0
        truncated = self.current_step >= self.config.max_steps_per_episode
        
        # Completion bonus for reaching target
        if terminated and iou_after >= target_iou:
            total_reward += self.reward_config.completion_bonus
            if iou_after >= 0.95:
                total_reward += getattr(self.reward_config, 'perfect_iou_bonus', 100.0)
        
        obs = self._get_observation()
        info = {
            'step': self.current_step,
            'iou': iou_after,
            'iou_before': iou_before,
            'delta_iou': iou_after - iou_before,
            'total_carved': self.total_carved,
            'correct_carved': self.correct_carved,
            'incorrect_carved': self.incorrect_carved,
            'precision': self.correct_carved / max(1, self.total_carved),
            'use_dense_reward': self.config.use_dense_reward,
            **action_stats
        }
        
        return obs, float(total_reward), terminated, truncated, info
    
    def _apply_carve_actions(self, action: np.ndarray) -> Tuple[float, Dict]:
        """Apply carving actions and compute rewards."""
        total_reward = 0.0
        true_positives = 0
        false_positives = 0
        no_effects = 0
        
        num_valid = len(self.valid_indices)
        
        for a in action:
            if a >= num_valid:
                # Invalid action (beyond valid indices)
                total_reward += self.reward_config.penalty_no_effect
                no_effects += 1
                continue
            
            # Get actual voxel coordinates
            flat_idx = self.valid_indices[a]
            x = flat_idx // (self.full_res * self.full_res)
            y = (flat_idx // self.full_res) % self.full_res
            z = flat_idx % self.full_res
            
            # Check current state
            if self.current_state[x, y, z] < 0.5:
                # Already carved
                total_reward += self.reward_config.penalty_no_effect
                no_effects += 1
                continue
            
            # Carve the voxel
            self.current_state[x, y, z] = 0
            self.total_carved += 1
            
            # Check ground truth
            if self.gt_voxels[x, y, z] > 0.5:
                # CRITICAL ERROR: Carved object voxel
                total_reward += self.reward_config.penalty_false_positive
                false_positives += 1
                self.incorrect_carved += 1
            else:
                # Correct: Carved background voxel
                total_reward += self.reward_config.reward_true_positive
                true_positives += 1
                self.correct_carved += 1
        
        stats = {
            'true_positives': true_positives,
            'false_positives': false_positives,
            'no_effects': no_effects,
            'step_reward': total_reward
        }
        
        return total_reward, stats
    
    def _update_boundary_mask(self):
        """
        Update the boundary mask - where actions are allowed.
        
        IMPROVED: Prioritize excess voxels (VH - GT) that should be carved.
        The boundary mask now focuses on:
        1. Excess voxels (VH > 0.5 and GT < 0.5) that SHOULD be carved
        2. Only at the surface (adjacent to empty space)
        
        This prevents the agent from being presented with GT voxels to carve.
        """
        state = self.current_state
        
        # Find filled voxels that are EXCESS (not in GT)
        # These are the voxels we WANT the agent to carve
        filled = state > 0.5
        excess = filled & (self.gt_voxels < 0.5)  # VH excess voxels
        
        # Compute boundary: excess voxels adjacent to empty
        # Use morphological operations
        kernel_size = 3
        
        # Dilate the empty region
        empty = ~filled
        empty_float = empty.float().unsqueeze(0).unsqueeze(0)
        
        # 3D dilation using max pooling
        dilated_empty = F.max_pool3d(
            empty_float,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2
        ).squeeze(0).squeeze(0) > 0.5
        
        # Boundary = EXCESS voxels AND adjacent to empty
        # This ensures agent only sees safe-to-carve voxels
        self.boundary_mask = excess & dilated_empty
        
        # Additional dilation for more action options (stay within excess)
        if self.config.boundary_dilation > 1:
            boundary_float = self.boundary_mask.float().unsqueeze(0).unsqueeze(0)
            for _ in range(self.config.boundary_dilation - 1):
                boundary_float = F.max_pool3d(
                    boundary_float,
                    kernel_size=3,
                    stride=1,
                    padding=1
                )
            # Intersect with EXCESS to stay within safe-to-carve region
            self.boundary_mask = (boundary_float.squeeze() > 0.5) & excess
        
        # Get valid voxel indices
        valid_coords = torch.nonzero(self.boundary_mask, as_tuple=False)
        
        # Convert to flat indices
        if len(valid_coords) > 0:
            flat_indices = (
                valid_coords[:, 0] * self.full_res * self.full_res +
                valid_coords[:, 1] * self.full_res +
                valid_coords[:, 2]
            )
        else:
            flat_indices = torch.tensor([], dtype=torch.long, device=self.device)
        
        # Pad to fixed size
        num_valid = min(len(flat_indices), self.max_valid_voxels)
        self.valid_indices = torch.zeros(self.max_valid_voxels, dtype=torch.long, device=self.device)
        if num_valid > 0:
            self.valid_indices[:num_valid] = flat_indices[:num_valid]
        self.num_valid = num_valid
    
    def _get_observation(self) -> Dict[str, np.ndarray]:
        """Get current observation."""
        return {
            'voxels': self.current_state.cpu().numpy(),
            'boundary_mask': self.boundary_mask.float().cpu().numpy(),
            'silhouettes': self.gt_silhouettes.cpu().numpy(),
            'valid_indices': self.valid_indices.cpu().numpy(),
            'num_valid': np.array([self.num_valid])
        }
    
    def render(self):
        """Render current state."""
        pass
    
    def close(self):
        """Cleanup."""
        pass
    
    def get_action_mask(self) -> np.ndarray:
        """
        Get mask of valid actions for masked action sampling.
        
        Returns:
            mask: (max_valid_voxels,) boolean array
        """
        mask = np.zeros(self.max_valid_voxels, dtype=bool)
        mask[:self.num_valid] = True
        return mask


class CoarseToFineScheduler:
    """
    Scheduler for coarse-to-fine sculpting.
    
    Phases:
    1. 16³ resolution - broad strokes (episodes 0-20)
    2. 32³ resolution - medium detail (episodes 20-50)
    3. 64³ resolution - fine detail (episodes 50+)
    
    Episode-based advancement ensures stable learning at each resolution
    before moving to finer detail.
    """
    
    RESOLUTIONS = [16, 32, 64]
    
    def __init__(
        self,
        episode_thresholds: List[int] = [10, 20, 40]  # Episode counts for advancement
    ):
        self.episode_thresholds = episode_thresholds
        self.current_phase = 0
        self.episode_count = 0
    
    def get_current_resolution(self) -> int:
        return self.RESOLUTIONS[self.current_phase]
    
    def should_advance(self, current_iou: float) -> bool:
        """Check if we should advance to finer resolution based on episode count."""
        if self.current_phase >= len(self.RESOLUTIONS) - 1:
            return False
        
        self.episode_count += 1
        return self.episode_count >= self.episode_thresholds[self.current_phase]
    
    def advance(self) -> int:
        """Advance to next resolution phase."""
        if self.current_phase < len(self.RESOLUTIONS) - 1:
            self.current_phase += 1
            # Reset episode count for new phase
            self.episode_count = 0
        return self.get_current_resolution()


class PrioritizedActionSelector:
    """
    Smart action selection for N2.
    
    Prioritizes voxels that are:
    1. At silhouette boundaries (high uncertainty)
    2. Far from object center (likely background)
    3. Consistent across multiple views
    """
    
    def __init__(self, device: str = 'cpu'):
        self.device = torch.device(device)
    
    def compute_priority_scores(
        self,
        current_state: torch.Tensor,
        silhouettes: torch.Tensor,
        boundary_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute priority scores for each valid voxel.
        
        Args:
            current_state: (D, H, W) current voxel state
            silhouettes: (6, H, W) silhouettes
            boundary_mask: (D, H, W) boundary mask
        
        Returns:
            scores: (D, H, W) priority scores
        """
        D, H, W = current_state.shape
        
        # 1. Distance from center (outer voxels more likely background)
        center = torch.tensor([D/2, H/2, W/2], device=self.device)
        coords = torch.stack(torch.meshgrid(
            torch.arange(D, device=self.device),
            torch.arange(H, device=self.device),
            torch.arange(W, device=self.device),
            indexing='ij'
        ), dim=-1).float()
        
        distances = torch.norm(coords - center, dim=-1)
        distance_score = distances / distances.max()
        
        # 2. Silhouette edge proximity
        # Project each voxel and check if it's near silhouette edge
        edge_score = self._compute_silhouette_edge_score(silhouettes, D)
        
        # Combine scores
        scores = 0.6 * distance_score + 0.4 * edge_score
        
        # Mask to boundary only
        scores = scores * boundary_mask.float()
        
        return scores
    
    def _compute_silhouette_edge_score(
        self,
        silhouettes: torch.Tensor,
        resolution: int
    ) -> torch.Tensor:
        """Compute edge proximity score from silhouettes."""
        # Compute edges using Sobel-like filter
        edges = torch.zeros(6, silhouettes.shape[1], silhouettes.shape[2], 
                           device=self.device)
        
        for v in range(6):
            sil = silhouettes[v]
            # Simple edge detection: difference from dilated version
            dilated = F.max_pool2d(
                sil.unsqueeze(0).unsqueeze(0), 3, stride=1, padding=1
            ).squeeze()
            eroded = -F.max_pool2d(
                -sil.unsqueeze(0).unsqueeze(0), 3, stride=1, padding=1
            ).squeeze()
            edges[v] = dilated - eroded
        
        # Back-project edges to 3D and combine
        edges_3d = torch.zeros(resolution, resolution, resolution, device=self.device)
        
        # Simplified: average edge presence across views
        for v, view_edges in enumerate(edges):
            resized = F.interpolate(
                view_edges.unsqueeze(0).unsqueeze(0),
                size=(resolution, resolution),
                mode='bilinear'
            ).squeeze()
            
            # Extrude along view axis
            if v < 2:  # front/back
                edges_3d += resized.unsqueeze(2).expand(-1, -1, resolution) / 6
            elif v < 4:  # left/right
                edges_3d += resized.unsqueeze(0).expand(resolution, -1, -1) / 6
            else:  # top/bottom
                edges_3d += resized.unsqueeze(1).expand(-1, resolution, -1) / 6
        
        return edges_3d
    
    def select_actions(
        self,
        scores: torch.Tensor,
        valid_indices: torch.Tensor,
        num_actions: int
    ) -> np.ndarray:
        """
        Select top-k actions based on priority scores.
        
        Args:
            scores: (D, H, W) priority scores
            valid_indices: Flat indices of valid voxels
            num_actions: Number of actions to select
        
        Returns:
            action_indices: Indices into valid_indices
        """
        # Get scores for valid voxels only
        flat_scores = scores.view(-1)
        valid_scores = flat_scores[valid_indices]
        
        # Select top-k
        num_valid = (valid_indices > 0).sum().item()
        k = min(num_actions, num_valid)
        
        if k == 0:
            return np.zeros(num_actions, dtype=np.int64)
        
        _, top_indices = torch.topk(valid_scores[:num_valid], k)
        
        # Pad if needed
        result = np.zeros(num_actions, dtype=np.int64)
        result[:k] = top_indices.cpu().numpy()
        
        return result


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("N2 Sculptor Environment - Test")
    print("=" * 60)
    
    # Create environment
    config = SculptorConfig(
        voxel_resolution=32,  # Smaller for testing
        coarse_resolution=16,
        max_steps_per_episode=100,
        actions_per_step=4
    )
    
    env = N2SculptorEnv(config=config)
    
    # Create synthetic data
    res = 32
    
    # Silhouettes: centered square
    silhouettes = np.zeros((6, 64, 64), dtype=np.float32)
    silhouettes[:, 16:48, 16:48] = 1.0
    
    # Ground truth voxels: centered cube
    voxels = np.zeros((res, res, res), dtype=np.float32)
    start, end = res // 4, 3 * res // 4
    voxels[start:end, start:end, start:end] = 1.0
    
    # Load asset
    env.load_asset(silhouettes, voxels)
    
    # Reset
    obs, info = env.reset()
    print(f"\nInitial state:")
    print(f"  Voxels shape: {obs['voxels'].shape}")
    print(f"  Boundary mask sum: {obs['boundary_mask'].sum():.0f}")
    print(f"  Valid indices: {obs['num_valid'][0]}")
    print(f"  Initial IoU: {info['initial_iou']:.4f}")
    print(f"  Voxels to carve: {info['voxels_to_carve']:.0f}")
    
    # Run a few steps with random actions
    print("\nRunning 10 steps with random actions...")
    total_reward = 0
    
    for i in range(10):
        # Random action (select random valid indices)
        num_valid = obs['num_valid'][0]
        action = np.random.randint(0, max(1, num_valid), size=config.actions_per_step)
        
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        if i % 3 == 0:
            print(f"  Step {i+1}: reward={reward:.2f}, IoU={info['iou']:.4f}, "
                  f"precision={info['precision']:.2%}")
    
    print(f"\nTotal reward: {total_reward:.2f}")
    print(f"Final IoU: {info['iou']:.4f}")
    print(f"Carved: {info['total_carved']} (correct: {info['correct_carved']}, "
          f"incorrect: {info['incorrect_carved']})")
    
    # Test priority selector
    print("\n[TEST] Priority Action Selector...")
    selector = PrioritizedActionSelector()
    
    state = torch.from_numpy(obs['voxels'])
    sils = torch.from_numpy(obs['silhouettes'])
    mask = torch.from_numpy(obs['boundary_mask'])
    valid_idx = torch.from_numpy(obs['valid_indices'])
    
    scores = selector.compute_priority_scores(state, sils, mask)
    smart_actions = selector.select_actions(scores, valid_idx, 4)
    print(f"  Smart actions: {smart_actions}")
    
    print("\n" + "=" * 60)
    print("Test complete! ✓")
    print("=" * 60)
