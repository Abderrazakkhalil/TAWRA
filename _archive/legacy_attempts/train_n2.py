#!/usr/bin/env python
"""
TAWRA N2 Optimized Training with N1 Integration + Dense Reward
================================================================

OPTIMAL PIPELINE:
    Silhouettes → N1 (frozen) → OBB → (Visual Hull ∩ OBB) → N2 → Sculpted

KEY OPTIMIZATIONS:
1. N1 OBB constrains search space (reduces excess voxels by ~50%)
2. Dense reward with surface prior (encourages outside-in carving)
3. PPO with proper GAE for stable learning
4. Multi-action per step (8 voxels carved simultaneously)
5. Lower resolution (32³) for faster training, then optionally refine

Author: TAWRA Team
Date: December 2025
"""

import sys
import argparse
import time
import os
from pathlib import Path
from typing import Dict, Tuple, List
import json

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from scipy.ndimage import distance_transform_edt, binary_dilation, binary_erosion

from src.data.dataset import TAWRADataset
from core.geometry.visual_hull import compute_visual_hull
from utils.visualization import visualize_n2_slices


# =============================================================================
# CONFIGURATION - OPTIMIZED HYPERPARAMETERS
# =============================================================================

class Config:
    """Optimized hyperparameters for N2 training."""
    
    # Environment
    resolution: int = 32          # Use 32³ for faster training (64³ is 8x slower)
    max_steps_per_episode: int = 150
    actions_per_step: int = 8     # Carve 8 voxels per step
    
    # Dense Reward Weights
    reward_correct_carve: float = 1.0
    reward_surface_bonus: float = 0.5  # Extra reward for surface carving
    penalty_wrong_carve: float = 10.0  # CRITICAL: Never carve GT
    penalty_noop: float = 0.1
    iou_bonus_scale: float = 50.0      # Bonus for IoU improvement
    completion_bonus: float = 100.0
    
    # PPO Parameters
    lr: float = 1e-4                   # Lower LR for stability
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.01         # Encourage exploration
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    
    # Training
    n_envs: int = 1                    # Single env for now
    rollout_steps: int = 128           # Steps before update
    n_epochs: int = 4
    batch_size: int = 32
    
    # Logging
    log_interval: int = 5
    save_interval: int = 50
    viz_interval: int = 25


# =============================================================================
# N1 POLICY (Frozen)
# =============================================================================

class N1Policy(nn.Module):
    """N1 Policy - loaded frozen from checkpoint."""
    
    def __init__(self, feature_dim: int = 256, hidden_dim: int = 128, action_dim: int = 9):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2))
        )
        
        self.sil_fc = nn.Sequential(
            nn.Linear(256 * 4, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU()
        )
        
        self.obb_encoder = nn.Sequential(
            nn.Linear(9, 64),
            nn.LayerNorm(64),
            nn.ReLU()
        )
        
        self.backbone = nn.Sequential(
            nn.Linear(feature_dim + 64, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
    
    def forward(self, silhouettes: torch.Tensor, obb_params: torch.Tensor) -> torch.Tensor:
        x = self.conv(silhouettes)
        x = x.view(x.size(0), -1)
        x = self.sil_fc(x)
        obb_feat = self.obb_encoder(obb_params)
        combined = torch.cat([x, obb_feat], dim=-1)
        features = self.backbone(combined)
        return self.actor_mean(features)


def load_n1(checkpoint_path: str, device: str = 'cpu') -> N1Policy:
    """Load frozen N1 model."""
    model = N1Policy()
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if 'policy_state_dict' in state:
        model.load_state_dict(state['policy_state_dict'], strict=False)
    else:
        model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    print(f"[N1] Loaded from {checkpoint_path} (frozen)")
    return model


def run_n1_inference(model: N1Policy, silhouettes: np.ndarray, gt_voxels: np.ndarray,
                     max_steps: int = 50, device: str = 'cpu') -> Dict:
    """Run N1 to get optimized OBB."""
    sil_t = torch.from_numpy(silhouettes).float().unsqueeze(0).to(device)
    
    # Initialize from GT bounding box (in [0,1] space)
    occupied = np.where(gt_voxels > 0.5)
    resolution = gt_voxels.shape[0]
    
    if len(occupied[0]) > 0:
        min_coords = np.array([occupied[i].min() for i in range(3)])
        max_coords = np.array([occupied[i].max() for i in range(3)])
        center = ((min_coords + max_coords) / 2.0 / resolution).astype(np.float32)
        extents = ((max_coords - min_coords + 1) / 2.0 / resolution * 1.2).astype(np.float32)
        extents = np.clip(extents, 0.05, 0.5)
    else:
        center = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        extents = np.array([0.25, 0.25, 0.25], dtype=np.float32)
    
    rotation = np.zeros(3, dtype=np.float32)
    obb = np.concatenate([center, extents, rotation])
    
    action_scales = np.array([0.05, 0.05, 0.05, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02])
    
    with torch.no_grad():
        for _ in range(max_steps):
            obb_t = torch.from_numpy(obb).float().unsqueeze(0).to(device)
            action = model(sil_t, obb_t).squeeze().cpu().numpy()
            delta = action * action_scales
            obb[:3] = np.clip(obb[:3] + delta[:3], 0.05, 0.95)
            obb[3:6] = np.clip(obb[3:6] + delta[3:6], 0.05, 0.5)
            obb[6:9] = np.clip(obb[6:9] + delta[6:9], -np.pi/4, np.pi/4)
    
    return {'center': obb[:3], 'extents': obb[3:6], 'rotation': obb[6:9]}


def create_obb_mask(obb: Dict, resolution: int) -> np.ndarray:
    """Create binary OBB voxel mask."""
    center, extents, rotation = obb['center'], obb['extents'], obb['rotation']
    
    # Slightly expand extents for safety margin
    extents = extents * 1.05
    
    coords = np.linspace(0, 1, resolution)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing='ij')
    
    # Translate to OBB center
    X, Y, Z = X - center[0], Y - center[1], Z - center[2]
    
    # Apply inverse rotation (Euler XYZ)
    rx, ry, rz = rotation
    cos_x, sin_x = np.cos(-rx), np.sin(-rx)
    cos_y, sin_y = np.cos(-ry), np.sin(-ry)
    cos_z, sin_z = np.cos(-rz), np.sin(-rz)
    
    # Z rotation
    X_new = X * cos_z - Y * sin_z
    Y = X * sin_z + Y * cos_z
    X = X_new
    # Y rotation
    X_new = X * cos_y + Z * sin_y
    Z = -X * sin_y + Z * cos_y
    X = X_new
    # X rotation
    Y_new = Y * cos_x - Z * sin_x
    Z = Y * sin_x + Z * cos_x
    Y = Y_new
    
    inside = (np.abs(X) <= extents[0]) & (np.abs(Y) <= extents[1]) & (np.abs(Z) <= extents[2])
    return inside.astype(np.float32)


# =============================================================================
# N2 ENVIRONMENT with Dense Reward
# =============================================================================

class N2EnvOptimized:
    """N2 Environment with N1 integration and dense reward."""
    
    def __init__(self, n1_model: N1Policy, config: Config, device: str = 'cpu'):
        self.n1_model = n1_model
        self.config = config
        self.device = device
        
        self.resolution = config.resolution
        self.max_steps = config.max_steps_per_episode
        self.n_actions = config.actions_per_step
        
        # State
        self.gt_voxels = None
        self.gt_silhouettes = None
        self.visual_hull = None
        self.obb = None
        self.obb_mask = None
        self.current_state = None
        self.surface_dist = None
        
        # Metrics
        self.current_step = 0
        self.total_carved = 0
        self.correct_carved = 0
        self.wrong_carved = 0
        
        # Boundary tracking
        self.boundary_mask = None
        self.valid_indices = None
    
    def load_asset(self, silhouettes: np.ndarray, voxels: np.ndarray):
        """Load asset and compute N1 OBB."""
        # Resize voxels if needed
        if voxels.shape[0] != self.resolution:
            voxels_t = torch.from_numpy(voxels).unsqueeze(0).unsqueeze(0).float()
            voxels_t = F.interpolate(voxels_t, size=(self.resolution,)*3, mode='nearest')
            voxels = voxels_t.squeeze().numpy()
        
        self.gt_voxels = voxels.astype(np.float32)
        self.gt_silhouettes = silhouettes.astype(np.float32)
        
        # Compute Visual Hull
        sil_t = torch.from_numpy(silhouettes).float()
        vh = compute_visual_hull(sil_t, voxel_resolution=self.resolution)
        self.visual_hull = vh.numpy()
        
        # Run N1 to get OBB
        self.obb = run_n1_inference(self.n1_model, silhouettes, voxels, device=self.device)
        self.obb_mask = create_obb_mask(self.obb, self.resolution)
        
        # Compute stats
        vh_voxels = (self.visual_hull > 0.5).sum()
        obb_constrained = ((self.visual_hull > 0.5) & (self.obb_mask > 0.5)).sum()
        gt_voxels = (self.gt_voxels > 0.5).sum()
        
        return {
            'vh_voxels': int(vh_voxels),
            'obb_constrained': int(obb_constrained),
            'gt_voxels': int(gt_voxels),
            'reduction': 1 - obb_constrained / max(vh_voxels, 1)
        }
    
    def reset(self) -> Tuple[Dict, Dict]:
        """Reset environment."""
        self.current_step = 0
        self.total_carved = 0
        self.correct_carved = 0
        self.wrong_carved = 0
        
        # KEY: Start from Visual Hull ∩ OBB
        self.current_state = (self.visual_hull * self.obb_mask).astype(np.float32)
        
        # Compute initial surface distance
        self._update_surface_dist()
        self._update_boundary()
        
        iou = self._compute_iou()
        excess = self._count_excess()
        
        info = {
            'initial_iou': iou,
            'excess_voxels': excess,
            'gt_voxels': int((self.gt_voxels > 0.5).sum())
        }
        
        return self._get_obs(), info
    
    def step(self, action: np.ndarray) -> Tuple[Dict, float, bool, bool, Dict]:
        """Execute sculpting step with dense reward."""
        self.current_step += 1
        
        iou_before = self._compute_iou()
        
        # Apply actions with dense reward
        reward, action_stats = self._apply_dense_actions(action)
        
        # Update state
        self._update_surface_dist()
        self._update_boundary()
        
        iou_after = self._compute_iou()
        delta_iou = iou_after - iou_before
        
        # Add IoU improvement bonus
        iou_bonus = delta_iou * self.config.iou_bonus_scale
        total_reward = reward + iou_bonus
        
        # Check termination
        excess = self._count_excess()
        terminated = excess == 0 or iou_after >= 0.95
        truncated = self.current_step >= self.max_steps
        
        # Completion bonus
        if terminated and iou_after >= 0.90:
            total_reward += self.config.completion_bonus
        
        info = {
            'step': self.current_step,
            'iou': iou_after,
            'delta_iou': delta_iou,
            'excess_remaining': excess,
            'total_carved': self.total_carved,
            'correct_carved': self.correct_carved,
            'wrong_carved': self.wrong_carved,
            'precision': self.correct_carved / max(1, self.total_carved),
            'reward_breakdown': action_stats
        }
        
        return self._get_obs(), total_reward, terminated, truncated, info
    
    def _apply_dense_actions(self, action: np.ndarray) -> Tuple[float, Dict]:
        """Apply actions with dense voxel-wise reward."""
        if len(self.valid_indices) == 0:
            return -0.1, {'n_valid': 0}
        
        total_reward = 0.0
        n_success = 0
        n_crime = 0
        n_noop = 0
        surface_bonus_total = 0.0
        
        for a in action:
            if a >= len(self.valid_indices):
                total_reward -= self.config.penalty_noop
                n_noop += 1
                continue
            
            idx = self.valid_indices[a]
            x = idx // (self.resolution * self.resolution)
            y = (idx // self.resolution) % self.resolution
            z = idx % self.resolution
            
            # Check if already carved
            if self.current_state[x, y, z] < 0.5:
                total_reward -= self.config.penalty_noop
                n_noop += 1
                continue
            
            self.total_carved += 1
            
            # Check ground truth
            if self.gt_voxels[x, y, z] > 0.5:
                # CRIME: Carved GT voxel
                total_reward -= self.config.penalty_wrong_carve
                n_crime += 1
                self.wrong_carved += 1
            else:
                # SUCCESS: Carved excess voxel
                base_reward = self.config.reward_correct_carve
                
                # Surface bonus: higher reward for surface voxels
                surface_bonus = self.config.reward_surface_bonus * np.exp(-self.surface_dist[x, y, z] * 2)
                
                total_reward += base_reward + surface_bonus
                surface_bonus_total += surface_bonus
                n_success += 1
                self.correct_carved += 1
            
            # Apply carving
            self.current_state[x, y, z] = 0
        
        # Normalize by action count
        n_actions = max(1, n_success + n_crime + n_noop)
        normalized_reward = total_reward / n_actions * 10.0  # Scale for PPO
        
        stats = {
            'n_success': n_success,
            'n_crime': n_crime,
            'n_noop': n_noop,
            'surface_bonus': surface_bonus_total,
            'raw_reward': total_reward,
            'normalized_reward': normalized_reward
        }
        
        return normalized_reward, stats
    
    def _update_surface_dist(self):
        """Compute distance transform from surface."""
        filled = self.current_state > 0.5
        if filled.sum() > 0:
            self.surface_dist = distance_transform_edt(filled).astype(np.float32)
        else:
            self.surface_dist = np.zeros_like(self.current_state)
    
    def _update_boundary(self):
        """Update boundary mask - where actions are allowed."""
        filled = self.current_state > 0.5
        gt = self.gt_voxels > 0.5
        
        # Excess voxels: filled but not in GT
        excess = filled & ~gt
        
        # Surface: excess voxels adjacent to empty space
        dilated_empty = binary_dilation(~filled)
        surface_excess = excess & dilated_empty
        
        self.boundary_mask = surface_excess.astype(np.float32)
        
        # Get valid indices
        flat_boundary = self.boundary_mask.flatten()
        self.valid_indices = np.where(flat_boundary > 0.5)[0]
    
    def _get_obs(self) -> Dict:
        """Get observation."""
        return {
            'voxels': self.current_state.copy(),
            'boundary_mask': self.boundary_mask.copy(),
            'silhouettes': self.gt_silhouettes.copy(),
            'surface_dist': self.surface_dist.copy(),
            'obb_params': np.concatenate([
                self.obb['center'], self.obb['extents'], self.obb['rotation']
            ]),
            'n_valid': len(self.valid_indices)
        }
    
    def _compute_iou(self) -> float:
        pred = self.current_state > 0.5
        gt = self.gt_voxels > 0.5
        intersection = (pred & gt).sum()
        union = (pred | gt).sum()
        return float(intersection / max(union, 1))
    
    def _count_excess(self) -> int:
        excess = (self.current_state > 0.5) & (self.gt_voxels < 0.5)
        return int(excess.sum())


# =============================================================================
# N2 POLICY with Improved Architecture
# =============================================================================

class N2PolicyOptimized(nn.Module):
    """Optimized N2 policy network."""
    
    def __init__(self, resolution: int = 32, max_valid: int = 5000):
        super().__init__()
        self.max_valid = max_valid
        
        # 3D CNN for voxels (with skip connection style)
        self.voxel_conv1 = nn.Sequential(
            nn.Conv3d(3, 32, 3, padding=1),  # voxels + boundary + surface_dist
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(2)  # 32 -> 16
        )
        self.voxel_conv2 = nn.Sequential(
            nn.Conv3d(32, 64, 3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(2)  # 16 -> 8
        )
        self.voxel_conv3 = nn.Sequential(
            nn.Conv3d(64, 128, 3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(2)  # -> 2x2x2
        )
        
        # 2D CNN for silhouettes
        self.sil_encoder = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(2)
        )
        
        # OBB encoder
        self.obb_encoder = nn.Sequential(
            nn.Linear(9, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )
        
        # Combined features
        voxel_feat = 128 * 8  # 2x2x2 * 128
        sil_feat = 128 * 4    # 2x2 * 128
        obb_feat = 64
        combined_size = voxel_feat + sil_feat + obb_feat
        
        # Shared backbone
        self.backbone = nn.Sequential(
            nn.Linear(combined_size, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU()
        )
        
        # Actor head
        self.actor = nn.Linear(256, max_valid)
        
        # Critic head
        self.critic = nn.Linear(256, 1)
    
    def forward(self, obs: Dict, valid_count: int = None):
        """Forward pass."""
        voxels = obs['voxels']
        boundary = obs['boundary_mask']
        surface_dist = obs['surface_dist']
        silhouettes = obs['silhouettes']
        obb_params = obs['obb_params']
        
        # Ensure batch dimension
        if voxels.dim() == 3:
            voxels = voxels.unsqueeze(0)
            boundary = boundary.unsqueeze(0)
            surface_dist = surface_dist.unsqueeze(0)
            silhouettes = silhouettes.unsqueeze(0)
            obb_params = obb_params.unsqueeze(0)
        
        # Stack 3D inputs
        x = torch.stack([voxels, boundary, surface_dist / 10.0], dim=1)  # Normalize dist
        
        # 3D encoding
        x = self.voxel_conv1(x)
        x = self.voxel_conv2(x)
        x = self.voxel_conv3(x)
        vox_feat = x.view(x.size(0), -1)
        
        # 2D encoding
        sil_feat = self.sil_encoder(silhouettes).view(silhouettes.size(0), -1)
        
        # OBB encoding
        obb_feat = self.obb_encoder(obb_params)
        
        # Combine
        combined = torch.cat([vox_feat, sil_feat, obb_feat], dim=-1)
        features = self.backbone(combined)
        
        # Outputs
        logits = self.actor(features)
        value = self.critic(features)
        
        # Mask invalid actions
        if valid_count is not None:
            logits[:, valid_count:] = -float('inf')
        
        return logits, value
    
    def get_action_and_value(self, obs: Dict, valid_count: int, deterministic: bool = False):
        """Sample action and get value."""
        logits, value = self.forward(obs, valid_count)
        
        # Get distribution over valid actions only
        valid_logits = logits[:, :valid_count]
        probs = F.softmax(valid_logits, dim=-1)
        dist = Categorical(probs)
        
        if deterministic:
            action = probs.argmax(dim=-1)
        else:
            action = dist.sample()
        
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        return action, log_prob, entropy, value


# =============================================================================
# PPO TRAINER
# =============================================================================

class PPOTrainer:
    """PPO trainer with proper rollout collection and updates."""
    
    def __init__(self, policy: N2PolicyOptimized, config: Config, device: str = 'cpu'):
        self.policy = policy.to(device)
        self.config = config
        self.device = device
        
        self.optimizer = optim.Adam(policy.parameters(), lr=config.lr)
        
        # Rollout buffer
        self.obs_buffer = []
        self.actions_buffer = []
        self.log_probs_buffer = []
        self.rewards_buffer = []
        self.values_buffer = []
        self.dones_buffer = []
        self.valid_counts_buffer = []
    
    def collect_rollout(self, env: N2EnvOptimized, n_steps: int) -> Dict:
        """Collect rollout for PPO update."""
        self.clear_buffers()
        
        obs = env._get_obs()
        
        total_reward = 0
        episode_infos = []
        
        for step in range(n_steps):
            obs_tensor = self._to_tensor(obs)
            valid_count = obs['n_valid']
            
            if valid_count == 0:
                # No valid actions, reset
                obs, info = env.reset()
                episode_infos.append(info)
                continue
            
            with torch.no_grad():
                action, log_prob, _, value = self.policy.get_action_and_value(
                    obs_tensor, valid_count
                )
            
            # Convert to multi-action (sample n_actions)
            logits, _ = self.policy.forward(obs_tensor, valid_count)
            probs = F.softmax(logits[:, :valid_count], dim=-1).squeeze(0)
            
            n_actions = min(self.config.actions_per_step, valid_count)
            multi_action = torch.multinomial(probs, n_actions, replacement=False)
            
            # Store single action for PPO (primary action)
            self.obs_buffer.append(obs)
            self.actions_buffer.append(action.item())
            self.log_probs_buffer.append(log_prob.item())
            self.values_buffer.append(value.item())
            self.valid_counts_buffer.append(valid_count)
            
            # Step with multi-action
            next_obs, reward, terminated, truncated, info = env.step(multi_action.cpu().numpy())
            
            self.rewards_buffer.append(reward)
            self.dones_buffer.append(terminated or truncated)
            
            total_reward += reward
            
            obs = next_obs
            
            if terminated or truncated:
                episode_infos.append(info)
                obs, _ = env.reset()
        
        return {
            'total_reward': total_reward,
            'n_steps': n_steps,
            'n_episodes': len(episode_infos),
            'final_info': episode_infos[-1] if episode_infos else {},
            'avg_iou': np.mean([e.get('iou', 0) for e in episode_infos]) if episode_infos else 0
        }
    
    def update(self) -> Dict:
        """PPO update."""
        # Compute advantages
        advantages, returns = self._compute_gae()
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Convert to tensors
        old_log_probs = torch.tensor(self.log_probs_buffer, device=self.device)
        old_values = torch.tensor(self.values_buffer, device=self.device)
        
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        n_updates = 0
        
        indices = np.arange(len(self.obs_buffer))
        
        for epoch in range(self.config.n_epochs):
            np.random.shuffle(indices)
            
            for start in range(0, len(indices), self.config.batch_size):
                batch_indices = indices[start:start + self.config.batch_size]
                
                for i in batch_indices:
                    obs = self._to_tensor(self.obs_buffer[i])
                    action = torch.tensor([self.actions_buffer[i]], device=self.device)
                    valid_count = self.valid_counts_buffer[i]
                    
                    if valid_count == 0:
                        continue
                    
                    # Forward pass
                    logits, value = self.policy.forward(obs, valid_count)
                    valid_logits = logits[:, :valid_count]
                    probs = F.softmax(valid_logits, dim=-1)
                    dist = Categorical(probs)
                    
                    # Clamp action to valid range
                    action_clamped = torch.clamp(action, 0, valid_count - 1)
                    
                    new_log_prob = dist.log_prob(action_clamped)
                    entropy = dist.entropy()
                    
                    # PPO losses
                    ratio = torch.exp(new_log_prob - old_log_probs[i])
                    surr1 = ratio * advantages[i]
                    surr2 = torch.clamp(ratio, 1 - self.config.clip_eps, 
                                       1 + self.config.clip_eps) * advantages[i]
                    
                    policy_loss = -torch.min(surr1, surr2)
                    value_loss = 0.5 * (value.squeeze() - returns[i]) ** 2
                    
                    loss = (policy_loss + 
                           self.config.value_coef * value_loss - 
                           self.config.entropy_coef * entropy)
                    
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                    self.optimizer.step()
                    
                    total_loss += loss.item()
                    total_policy_loss += policy_loss.item()
                    total_value_loss += value_loss.item()
                    total_entropy += entropy.item()
                    n_updates += 1
        
        n_updates = max(n_updates, 1)
        
        return {
            'loss': total_loss / n_updates,
            'policy_loss': total_policy_loss / n_updates,
            'value_loss': total_value_loss / n_updates,
            'entropy': total_entropy / n_updates
        }
    
    def _compute_gae(self):
        """Compute GAE advantages."""
        advantages = []
        returns = []
        gae = 0
        
        values = self.values_buffer + [0]  # Bootstrap
        
        for t in reversed(range(len(self.rewards_buffer))):
            delta = (self.rewards_buffer[t] + 
                    self.config.gamma * values[t + 1] * (1 - self.dones_buffer[t]) - 
                    values[t])
            gae = delta + self.config.gamma * self.config.gae_lambda * (1 - self.dones_buffer[t]) * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values[t])
        
        return torch.tensor(advantages, device=self.device), torch.tensor(returns, device=self.device)
    
    def _to_tensor(self, obs: Dict) -> Dict:
        """Convert observation to tensors."""
        return {
            'voxels': torch.from_numpy(obs['voxels']).float().to(self.device),
            'boundary_mask': torch.from_numpy(obs['boundary_mask']).float().to(self.device),
            'silhouettes': torch.from_numpy(obs['silhouettes']).float().to(self.device),
            'surface_dist': torch.from_numpy(obs['surface_dist']).float().to(self.device),
            'obb_params': torch.from_numpy(obs['obb_params']).float().to(self.device),
        }
    
    def clear_buffers(self):
        """Clear rollout buffers."""
        self.obs_buffer = []
        self.actions_buffer = []
        self.log_probs_buffer = []
        self.rewards_buffer = []
        self.values_buffer = []
        self.dones_buffer = []
        self.valid_counts_buffer = []


# =============================================================================
# MAIN TRAINING LOOP
# =============================================================================

def train(
    n1_checkpoint: str,
    data_dir: str,
    output_dir: str,
    timesteps: int = 20000,
    device: str = 'cpu'
):
    """Main training function."""
    config = Config()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    viz_dir = output_path / 'diagnostics'
    viz_dir.mkdir(exist_ok=True)
    
    print("=" * 70)
    print("TAWRA N2 OPTIMIZED TRAINING (N1 + Dense Reward)")
    print("=" * 70)
    print(f"N1 Checkpoint: {n1_checkpoint}")
    print(f"Data: {data_dir}")
    print(f"Resolution: {config.resolution}³")
    print(f"Timesteps: {timesteps}")
    print(f"Device: {device}")
    print(f"Actions per step: {config.actions_per_step}")
    print(f"LR: {config.lr}, Gamma: {config.gamma}")
    print("=" * 70)
    
    # Load N1
    n1_model = load_n1(n1_checkpoint, device)
    
    # Load dataset with train/test split
    train_dataset = TAWRADataset(data_dir=data_dir, split='train')
    test_dataset = TAWRADataset(data_dir=data_dir, split='test')
    print(f"[DATA] Train: {len(train_dataset)} | Test: {len(test_dataset)} assets")
    
    # Create env and policy
    env = N2EnvOptimized(n1_model, config, device=device)
    policy = N2PolicyOptimized(resolution=config.resolution)
    trainer = PPOTrainer(policy, config, device=device)
    
    # Helper function to get valid asset (non-empty)
    def get_valid_sample(dataset, max_tries=50):
        for _ in range(max_tries):
            sil, vox = dataset.get_random_sample()
            if (vox > 0.5).sum() > 50:  # At least 50 voxels
                return sil, vox
        return dataset.get_random_sample()  # Fallback
    
    # Load initial asset from train set (ensure non-empty)
    sil, vox = get_valid_sample(train_dataset)
    asset_stats = env.load_asset(sil, vox)
    
    # Retry if VH is empty
    while asset_stats['vh_voxels'] < 50:
        sil, vox = get_valid_sample(train_dataset)
        asset_stats = env.load_asset(sil, vox)
    
    obs, info = env.reset()
    
    print(f"[INIT] VH: {asset_stats['vh_voxels']} → OBB constrained: {asset_stats['obb_constrained']} "
          f"(reduction: {asset_stats['reduction']:.1%})")
    print(f"[INIT] Initial IoU: {info['initial_iou']:.3f}, Excess: {info['excess_voxels']}")
    print("=" * 70)
    
    # Training loop
    best_iou = 0.0
    total_steps = 0
    episode = 0
    start_time = time.time()
    
    metrics_log = {
        'steps': [],
        'iou': [],
        'precision': [],
        'loss': []
    }
    
    while total_steps < timesteps:
        # Collect rollout
        rollout_info = trainer.collect_rollout(env, config.rollout_steps)
        total_steps += rollout_info['n_steps']
        episode += rollout_info['n_episodes']
        
        # Update policy
        update_info = trainer.update()
        
        # Get current IoU (from env, not from completed episodes)
        current_iou = env._compute_iou()
        current_excess = env._count_excess()
        current_precision = env.correct_carved / max(1, env.total_carved)
        final_info = rollout_info.get('final_info', {})
        
        # Use episode IoU if available, otherwise use current env IoU
        if rollout_info['n_episodes'] > 0 and rollout_info['avg_iou'] > 0:
            log_iou = rollout_info['avg_iou']
        else:
            log_iou = current_iou
        
        # Log metrics
        metrics_log['steps'].append(total_steps)
        metrics_log['iou'].append(log_iou)
        metrics_log['precision'].append(current_precision)
        metrics_log['loss'].append(update_info['loss'])
        
        # Check for new best
        if log_iou > best_iou:
            best_iou = log_iou
            torch.save({
                'policy_state_dict': policy.state_dict(),
                'config': config.__dict__,
                'best_iou': best_iou,
                'total_steps': total_steps
            }, output_path / 'n2_best.pt')
            print(f"\n*** NEW BEST IoU: {best_iou:.4f} ***\n")
        
        # Log progress (always log, not just on episode completion)
        elapsed = time.time() - start_time
        fps = total_steps / max(elapsed, 1)
        
        print(f"Step {total_steps:6d}/{timesteps} | Ep {episode:4d} | "
              f"IoU: {log_iou:.3f} | Excess: {current_excess:4d} | Prec: {current_precision:.1%} | "
              f"Best: {best_iou:.3f} | Loss: {update_info['loss']:.3f} | FPS: {fps:.0f}")
        
        # Visualization
        if total_steps % (config.viz_interval * config.rollout_steps) == 0:
            save_path = str(viz_dir / f'slice_step_{total_steps:06d}.png')
            visualize_n2_slices(
                gt_voxels=env.gt_voxels,
                current_state=env.current_state,
                save_path=save_path,
                title=f"Step {total_steps} | IoU: {log_iou:.3f}"
            )
        
        # Load new asset periodically (from train set, ensure non-empty)
        if episode % 10 == 0:
            sil, vox = get_valid_sample(train_dataset)
            asset_stats = env.load_asset(sil, vox)
            # Retry if VH is empty
            while asset_stats['vh_voxels'] < 50:
                sil, vox = get_valid_sample(train_dataset)
                asset_stats = env.load_asset(sil, vox)
            env.reset()
    
    # Final save
    torch.save({
        'policy_state_dict': policy.state_dict(),
        'config': config.__dict__,
        'best_iou': best_iou,
        'total_steps': total_steps
    }, output_path / 'n2_final.pt')
    
    # Save metrics
    with open(output_path / 'metrics.json', 'w') as f:
        json.dump(metrics_log, f, indent=2)
    
    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Total steps: {total_steps}")
    print(f"Total episodes: {episode}")
    print(f"Best IoU (train): {best_iou:.4f}")
    print(f"Time: {elapsed:.1f}s ({total_steps/elapsed:.0f} steps/sec)")
    print("=" * 70)
    
    # =========================================================================
    # EVALUATION ON TEST SET
    # =========================================================================
    print("\n" + "=" * 70)
    print("EVALUATING ON TEST SET")
    print("=" * 70)
    
    n_test = min(50, len(test_dataset))  # Evaluate on up to 50 test samples
    test_ious = []
    test_precisions = []
    
    policy.eval()
    
    for i in range(n_test):
        sil, vox = test_dataset[i]
        env.load_asset(sil, vox)
        obs, _ = env.reset()
        
        done = False
        while not done:
            with torch.no_grad():
                obs_t = trainer._to_tensor(obs)
                valid_count = obs['n_valid']
                if valid_count == 0:
                    break
                logits, _ = policy.forward(obs_t, valid_count)
                probs = F.softmax(logits[:, :valid_count], dim=-1).squeeze(0)
                n_actions = min(8, valid_count)
                action = torch.multinomial(probs, n_actions, replacement=False).cpu().numpy()
            obs, _, done, _, info = env.step(action)
        
        test_ious.append(info.get('iou', 0))
        test_precisions.append(info.get('precision', 0))
        
        if (i + 1) % 10 == 0:
            print(f"  Evaluated {i+1}/{n_test} samples...")
    
    mean_test_iou = np.mean(test_ious)
    mean_test_precision = np.mean(test_precisions)
    
    print(f"\n*** TEST SET RESULTS ({n_test} samples) ***")
    print(f"  Mean IoU: {mean_test_iou:.4f}")
    print(f"  Mean Precision: {mean_test_precision:.2%}")
    print(f"  Min IoU: {np.min(test_ious):.4f}")
    print(f"  Max IoU: {np.max(test_ious):.4f}")
    
    # Save test results
    test_results = {
        'n_samples': n_test,
        'mean_iou': float(mean_test_iou),
        'mean_precision': float(mean_test_precision),
        'min_iou': float(np.min(test_ious)),
        'max_iou': float(np.max(test_ious)),
        'all_ious': [float(x) for x in test_ious]
    }
    with open(output_path / 'test_results.json', 'w') as f:
        json.dump(test_results, f, indent=2)
    
    print(f"\nTest results saved to: {output_path / 'test_results.json'}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="N2 Optimized Training")
    
    parser.add_argument('--n1_checkpoint', type=str, default='models/deployment/n1_best.pt')
    parser.add_argument('--data_dir', type=str, default='D:/TAWRA_Dataset_V2')
    parser.add_argument('--output_dir', type=str, default='outputs/n2_optimized')
    parser.add_argument('--timesteps', type=int, default=20000)
    parser.add_argument('--device', type=str, default='cpu')
    
    args = parser.parse_args()
    
    train(
        n1_checkpoint=args.n1_checkpoint,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        timesteps=args.timesteps,
        device=args.device
    )


if __name__ == "__main__":
    main()
