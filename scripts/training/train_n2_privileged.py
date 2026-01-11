#!/usr/bin/env python
"""
TAWRA N2 Privileged Training - Sim-to-Real Architecture
=========================================================

This is the PRODUCTION implementation of N2 training using "Privileged Learning":

TRAINING (Privileged):
    - Uses GT voxels ONLY for reward signal (the "teacher")
    - Agent sees HONEST boundary mask (NO GT filtering)
    - Learns geometric priors via asymmetric reward

INFERENCE (Real):
    - NO access to GT voxels
    - Relies purely on learned policy from silhouettes → actions

KEY INNOVATION: The reward function encodes 3D knowledge that the agent
internalizes during training, enabling sim-to-real transfer.

Reward Function (Equation 5):
$$R_{total} = R_{semantic} + R_{consistency} + R_{sparsity}$$

Author: TAWRA Team
Date: December 2025
"""

import sys
import argparse
import time
import os
import collections
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import json

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from scipy.ndimage import distance_transform_edt, binary_erosion

from src.data.dataset import TAWRADataset
from src.core.visual_hull import compute_visual_hull


# =============================================================================
# CONFIGURATION
# =============================================================================

class Config:
    """Hyperparameters for Privileged N2 training."""
    
    # Environment
    resolution: int = 32
    max_steps_per_episode: int = 150
    actions_per_step: int = 8
    
    # ==========================================================================
    # PRIVILEGED REWARD FUNCTION (Equation 5)
    # R_total = R_semantic + R_consistency + R_sparsity
    # ==========================================================================
    
    # R_semantic: The Teacher (uses GT - privileged information)
    reward_carve_excess: float = 1.0       # +1.0 for carving background (good!)
    penalty_carve_gt: float = 2.0          # -2.0 for carving object (less punitive to encourage exploration)
    
    # R_consistency: The Constraint (uses Visual Hull surface)
    penalty_break_silhouette: float = 0.5  # -0.5 if voxel is on VH surface
    
    # R_sparsity: Occam's Razor (encourages activity)
    reward_activity: float = 0.3           # +0.3 for every action (encourage more actions/exploration)
    
    # Bonus rewards
    iou_improvement_scale: float = 5.0
    completion_bonus: float = 50.0
    
    # PPO Parameters
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.02
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    
    # Training
    rollout_steps: int = 128
    n_epochs: int = 4
    batch_size: int = 32
    
    # Logging
    log_interval: int = 128
    save_interval: int = 1000
    viz_interval: int = 1000


# =============================================================================
# N1 POLICY (Frozen - for OBB prediction)
# =============================================================================

class N1Policy(nn.Module):
    """N1 Policy matching deployed checkpoint architecture."""
    
    def __init__(self):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2))
        )
        
        self.sil_fc = nn.Sequential(
            nn.Linear(1024, 256),
            nn.LayerNorm(256),
        )
        
        self.obb_encoder = nn.Sequential(
            nn.Linear(9, 64),
            nn.LayerNorm(64),
        )
        
        self.backbone = nn.Sequential(
            nn.Linear(320, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU()
        )
        
        self.actor_mean = nn.Linear(128, 9)
        self.actor_log_std = nn.Parameter(torch.zeros(9))
        self.critic = nn.Linear(128, 1)
    
    def forward(self, silhouettes: torch.Tensor, obb_prev: torch.Tensor = None):
        if silhouettes.dim() == 3:
            silhouettes = silhouettes.unsqueeze(0)
        
        x = self.conv(silhouettes)
        x = x.view(x.size(0), -1)
        sil_feat = self.sil_fc(x)
        
        if obb_prev is None:
            obb_prev = torch.zeros(silhouettes.size(0), 9, device=silhouettes.device)
        obb_feat = self.obb_encoder(obb_prev)
        
        combined = torch.cat([sil_feat, obb_feat], dim=-1)
        features = self.backbone(combined)
        
        return self.actor_mean(features), self.critic(features)


def load_n1(checkpoint_path: str, device: str = 'cpu') -> N1Policy:
    """Load frozen N1 policy."""
    model = N1Policy().to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    if 'policy_state_dict' in ckpt:
        model.load_state_dict(ckpt['policy_state_dict'])
    elif 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    
    return model


# =============================================================================
# N2 POLICY OPTIMIZED (3-channel input)
# =============================================================================

class N2PolicyOptimized(nn.Module):
    """
    Optimized N2 policy network with 3-channel voxel input.
    
    Input channels:
        Channel 0: Current voxel state (binary)
        Channel 1: Boundary mask (where actions are possible)
        Channel 2: Surface distance map (for spatial reasoning)
    
    Auxiliary inputs: OBB params (9D) + Silhouettes (6 views)
    """
    
    def __init__(self, max_valid: int = 5000):
        super().__init__()
        self.max_valid = max_valid
        
        # 3D CNN for voxel processing (3 input channels)
        self.voxel_conv1 = nn.Sequential(
            nn.Conv3d(3, 32, 3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(2)
        )
        self.voxel_conv2 = nn.Sequential(
            nn.Conv3d(32, 64, 3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(2)
        )
        self.voxel_conv3 = nn.Sequential(
            nn.Conv3d(64, 128, 3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(2)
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
        
        # Combined features: 128*8 + 128*4 + 64 = 1600
        self.backbone = nn.Sequential(
            nn.Linear(1600, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU()
        )
        
        self.actor = nn.Linear(256, max_valid)
        self.critic = nn.Linear(256, 1)
    
    def forward(self, obs: Dict, valid_count: int = None):
        voxels = obs['voxels']
        silhouettes = obs['silhouettes']
        obb_params = obs['obb_params']
        
        # Handle batch dimension
        if voxels.dim() == 4:
            voxels = voxels.unsqueeze(0)
        if silhouettes.dim() == 3:
            silhouettes = silhouettes.unsqueeze(0)
        if obb_params.dim() == 1:
            obb_params = obb_params.unsqueeze(0)
        
        # Encode voxels (3D CNN)
        v = self.voxel_conv1(voxels)
        v = self.voxel_conv2(v)
        v = self.voxel_conv3(v)
        vox_feat = v.view(v.size(0), -1)  # [B, 128*8]
        
        # Encode silhouettes (2D CNN)
        s = self.sil_encoder(silhouettes)
        sil_feat = s.view(s.size(0), -1)  # [B, 128*4]
        
        # Encode OBB
        obb_feat = self.obb_encoder(obb_params)  # [B, 64]
        
        # Combine all features
        combined = torch.cat([vox_feat, sil_feat, obb_feat], dim=-1)
        features = self.backbone(combined)
        
        # Output heads
        logits = self.actor(features)
        if valid_count is not None:
            logits[:, valid_count:] = float('-inf')
        
        value = self.critic(features)
        
        return logits, value


# =============================================================================
# PRIVILEGED N2 ENVIRONMENT
# =============================================================================

class N2PrivilegedEnv:
    """
    N2 Environment with PRIVILEGED LEARNING architecture.
    
    KEY DESIGN PRINCIPLES:
    
    1. HONEST OBSERVATION: The boundary mask shows ALL surface voxels from
       the current state. NO GT filtering. The agent must learn what to carve.
    
    2. PRIVILEGED REWARD: Uses GT voxels to compute reward signal. This is
       the "teacher" that provides supervision during training.
    
    3. SIM-TO-REAL TRANSFER: At inference, the policy operates without GT
       because it has learned geometric priors from the reward signal.
    """
    
    def __init__(self, n1_model: N1Policy, config: Config, device: str = 'cpu'):
        self.n1_model = n1_model
        self.config = config
        self.device = device
        self.resolution = config.resolution
        
        # State variables
        self.current_state = None
        self.gt_voxels = None           # PRIVILEGED: Only for reward
        self.gt_silhouettes = None
        self.vh_voxels = None           # Visual Hull (initial state)
        self.vh_surface = None          # VH surface mask (for consistency reward)
        self.obb = None
        
        # Observation components
        self.boundary_mask = None
        self.surface_dist = None
        self.valid_indices = None
        
        # Episode tracking
        self.steps = 0
        self.initial_iou = 0.0
    
    def load_asset(self, silhouettes: np.ndarray, voxels: np.ndarray):
        """Load a new asset for training."""
        self.gt_silhouettes = silhouettes.astype(np.float32)
        
        # Resize voxels to training resolution
        if voxels.shape[0] != self.resolution:
            from scipy.ndimage import zoom
            scale = self.resolution / voxels.shape[0]
            self.gt_voxels = (zoom(voxels, scale, order=0) > 0.5).astype(np.float32)
        else:
            self.gt_voxels = (voxels > 0.5).astype(np.float32)
        
        # Get OBB from N1
        sil_t = torch.from_numpy(self.gt_silhouettes).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            obb_params, _ = self.n1_model(sil_t)
            obb_params = obb_params.squeeze(0).cpu().numpy()
        
        self.obb = {
            'center': obb_params[:3],
            'extents': np.abs(obb_params[3:6]) + 0.1,
            'rotation': obb_params[6:9]
        }
        
        # Compute Visual Hull
        sil_t = torch.from_numpy(self.gt_silhouettes).float()
        vh = compute_visual_hull(sil_t, voxel_resolution=self.resolution)
        self.vh_voxels = vh.numpy()
        
        # Compute VH surface (for consistency reward)
        vh_filled = self.vh_voxels > 0.5
        vh_eroded = binary_erosion(vh_filled)
        self.vh_surface = (vh_filled & ~vh_eroded).astype(np.float32)
    
    def reset(self) -> Tuple[Dict, Dict]:
        """Reset environment to initial VH state."""
        self.current_state = self.vh_voxels.copy()
        self.steps = 0
        
        self._update_boundary()
        self._update_surface_dist()
        
        self.initial_iou = self._compute_iou()
        
        info = {
            'initial_iou': self.initial_iou,
            'vh_voxels': int((self.vh_voxels > 0.5).sum()),
            'gt_voxels': int((self.gt_voxels > 0.5).sum()),
            'excess_voxels': self._count_excess()
        }
        
        return self._get_obs(), info
    
    def _update_boundary(self):
        """
        HONEST boundary computation - NO GT filtering.
        
        The boundary is computed ONLY from self.current_state:
            boundary = (current == 1) & (neighbors < 6)
        
        CRITICAL: Do NOT use gt_voxels to filter this mask.
        The agent must see ALL surface voxels (Good & Bad).
        """
        filled = self.current_state > 0.5
        
        # Interior voxels are those completely surrounded (erosion)
        eroded = binary_erosion(filled)
        
        # Boundary = filled voxels that touch empty space
        boundary = filled & ~eroded
        
        # HONEST: Show ALL boundary voxels (no GT filter!)
        self.boundary_mask = boundary.astype(np.float32)
        
        # Get valid action indices (flattened positions)
        flat_boundary = self.boundary_mask.flatten()
        self.valid_indices = np.where(flat_boundary > 0.5)[0]
    
    def _update_surface_dist(self):
        """Compute distance transform for spatial reasoning."""
        filled = self.current_state > 0.5
        if np.any(filled):
            self.surface_dist = distance_transform_edt(filled).astype(np.float32)
            self.surface_dist = self.surface_dist / (self.surface_dist.max() + 1e-6)
        else:
            self.surface_dist = np.zeros_like(self.current_state)
    
    def _get_obs(self) -> Dict:
        """
        Get 3-channel observation.
        
        Channels:
            0: Current voxel state (what we have now)
            1: Boundary mask (where we CAN act)
            2: Surface distance (spatial context)
        """
        voxels_3ch = np.stack([
            self.current_state,
            self.boundary_mask,
            self.surface_dist
        ], axis=0)
        
        return {
            'voxels': voxels_3ch.astype(np.float32),
            'silhouettes': self.gt_silhouettes.copy(),
            'obb_params': np.concatenate([
                self.obb['center'], self.obb['extents'], self.obb['rotation']
            ]).astype(np.float32),
            'n_valid': len(self.valid_indices)
        }
    
    def step(self, action_indices: np.ndarray) -> Tuple[Dict, float, bool, bool, Dict]:
        """
        Execute carving actions with PRIVILEGED REWARD.
        
        Reward Function (Equation 5):
        $$R_{total} = R_{semantic} + R_{consistency} + R_{sparsity}$$
        
        Where:
            R_semantic  = Uses GT (privileged) - The Teacher
            R_consistency = Uses VH surface - The Constraint
            R_sparsity  = Activity bonus - Occam's Razor
        """
        iou_before = self._compute_iou()
        
        K = len(action_indices)
        if K == 0:
            return self._get_obs(), 0.0, True, False, {'iou': iou_before}
        
        total_reward = 0.0
        n_correct = 0    # Carved excess (good)
        n_critical = 0   # Carved GT (bad!)
        n_consistency = 0  # Broke VH surface
        
        for idx in action_indices:
            if idx >= len(self.valid_indices):
                continue
            
            flat_idx = self.valid_indices[idx]
            pos = np.unravel_index(flat_idx, self.current_state.shape)
            x, y, z = pos
            
            # Get voxel states
            current_val = self.current_state[x, y, z]
            gt_val = self.gt_voxels[x, y, z]
            vh_surface_val = self.vh_surface[x, y, z]
            
            if current_val < 0.5:
                # Already empty, skip
                continue
            
            # =================================================================
            # R_semantic: The Teacher (PRIVILEGED - uses GT)
            # =================================================================
            if gt_val > 0.5:
                # CRITICAL: Carving a GT voxel (object) - SAFETY VIOLATION
                r_semantic = -self.config.penalty_carve_gt
                n_critical += 1
            else:
                # CORRECT: Carving an excess voxel (background)
                r_semantic = self.config.reward_carve_excess
                n_correct += 1
            
            # =================================================================
            # R_consistency: The Constraint (uses VH surface)
            # Discourages breaking the silhouette unless necessary
            # =================================================================
            if vh_surface_val > 0.5:
                r_consistency = -self.config.penalty_break_silhouette
                n_consistency += 1
            else:
                r_consistency = 0.0
            
            # =================================================================
            # R_sparsity: Occam's Razor (encourages activity)
            # =================================================================
            r_sparsity = self.config.reward_activity
            
            # Total reward for this action
            r_total = r_semantic + r_consistency + r_sparsity
            total_reward += r_total
            
            # Execute carving
            self.current_state[x, y, z] = 0.0
        
        # Normalize reward by number of actions
        reward = total_reward / K if K > 0 else 0.0
        
        # Update observation components
        self._update_boundary()
        self._update_surface_dist()
        
        # Compute new IoU
        iou_after = self._compute_iou()
        iou_delta = iou_after - iou_before
        
        # IoU improvement bonus
        if iou_delta > 0:
            reward += self.config.iou_improvement_scale * iou_delta
        
        # Check termination conditions
        self.steps += 1
        excess = self._count_excess()
        
        terminated = (excess == 0) or (iou_after >= 0.98)
        truncated = self.steps >= self.config.max_steps_per_episode
        
        # Completion bonus
        if terminated and iou_after >= 0.95:
            reward += self.config.completion_bonus
        
        info = {
            'iou': iou_after,
            'iou_delta': iou_delta,
            'excess_remaining': excess,
            'n_correct': n_correct,
            'n_critical': n_critical,
            'n_consistency_penalty': n_consistency,
            'precision': n_correct / max(n_correct + n_critical, 1)
        }
        
        return self._get_obs(), reward, terminated, truncated, info
    
    def _compute_iou(self) -> float:
        """Compute IoU with ground truth."""
        pred = self.current_state > 0.5
        gt = self.gt_voxels > 0.5
        intersection = (pred & gt).sum()
        union = (pred | gt).sum()
        return float(intersection / max(union, 1))
    
    def _count_excess(self) -> int:
        """Count excess voxels (filled but not in GT)."""
        excess = (self.current_state > 0.5) & (self.gt_voxels < 0.5)
        return int(excess.sum())


# =============================================================================
# PPO TRAINER
# =============================================================================

class PPOTrainer:
    """PPO trainer for N2 policy."""
    
    def __init__(self, policy: N2PolicyOptimized, config: Config, device: str = 'cpu'):
        self.policy = policy
        self.config = config
        self.device = device
        
        self.optimizer = optim.Adam(policy.parameters(), lr=config.lr)
        
        # Rollout storage
        self.obs_list = []
        self.actions_list = []
        self.rewards_list = []
        self.values_list = []
        self.log_probs_list = []
        self.dones_list = []
    
    def clear_rollouts(self):
        """Clear rollout storage."""
        self.obs_list.clear()
        self.actions_list.clear()
        self.rewards_list.clear()
        self.values_list.clear()
        self.log_probs_list.clear()
        self.dones_list.clear()
    
    def store_transition(self, obs: Dict, action: np.ndarray, reward: float, 
                        value: float, log_prob: float, done: bool):
        """Store a transition."""
        self.obs_list.append({k: v.copy() if isinstance(v, np.ndarray) else v 
                             for k, v in obs.items()})
        self.actions_list.append(action.copy())
        self.rewards_list.append(reward)
        self.values_list.append(value)
        self.log_probs_list.append(log_prob)
        self.dones_list.append(done)
    
    def compute_gae(self, next_value: float) -> Tuple[np.ndarray, np.ndarray]:
        """Compute GAE advantages."""
        rewards = np.array(self.rewards_list)
        values = np.array(self.values_list)
        dones = np.array(self.dones_list, dtype=np.float32)
        
        advantages = np.zeros_like(rewards)
        last_gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
            
            delta = rewards[t] + self.config.gamma * next_val * (1 - dones[t]) - values[t]
            advantages[t] = last_gae = delta + self.config.gamma * self.config.gae_lambda * (1 - dones[t]) * last_gae
        
        returns = advantages + values
        return advantages, returns
    
    def update(self, next_value: float) -> Dict:
        """PPO update."""
        if len(self.rewards_list) == 0:
            return {}
        
        # Compute advantages and returns
        advantages, returns = self.compute_gae(next_value)
        
        # Convert to tensors
        advantages_t = torch.from_numpy(advantages).float().to(self.device)
        returns_t = torch.from_numpy(returns).float().to(self.device)
        old_log_probs = torch.tensor(self.log_probs_list, dtype=torch.float32, device=self.device)
        
        # Normalize advantages
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)
        
        total_loss = 0.0
        n_updates = 0
        
        for _ in range(self.config.n_epochs):
            for i in range(len(self.rewards_list)):
                obs = self.obs_list[i]
                if obs['n_valid'] == 0:
                    continue
                
                obs_t = {
                    'voxels': torch.from_numpy(obs['voxels']).float().unsqueeze(0).to(self.device),
                    'silhouettes': torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(self.device),
                    'obb_params': torch.from_numpy(obs['obb_params']).float().unsqueeze(0).to(self.device)
                }
                
                logits, value = self.policy(obs_t, obs['n_valid'])
                probs = F.softmax(logits[:, :obs['n_valid']], dim=-1).squeeze(0)
                dist = Categorical(probs)
                
                # Recreate action log probs
                actions = torch.from_numpy(self.actions_list[i]).to(self.device)
                actions = actions.clamp(0, obs['n_valid'] - 1)
                new_log_prob = dist.log_prob(actions).mean()
                entropy = dist.entropy()
                
                # PPO loss
                ratio = torch.exp(new_log_prob - old_log_probs[i])
                surr1 = ratio * advantages_t[i]
                surr2 = torch.clamp(ratio, 1 - self.config.clip_eps, 1 + self.config.clip_eps) * advantages_t[i]
                policy_loss = -torch.min(surr1, surr2)
                
                value_loss = F.mse_loss(value.squeeze(), returns_t[i])
                entropy_loss = -entropy.mean()
                
                loss = policy_loss + self.config.value_coef * value_loss + self.config.entropy_coef * entropy_loss
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                
                total_loss += loss.item()
                n_updates += 1
        
        self.clear_rollouts()
        
        return {'loss': total_loss / max(n_updates, 1)}


# =============================================================================
# VISUALIZATION
# =============================================================================

def save_diagnostic_slice(voxels: np.ndarray, gt: np.ndarray, path: str, step: int):
    """Save a diagnostic slice visualization."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    mid = voxels.shape[0] // 2
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    axes[0].imshow(voxels[mid], cmap='Blues', vmin=0, vmax=1)
    axes[0].set_title(f'Prediction (Z={mid})')
    axes[0].axis('off')
    
    axes[1].imshow(gt[mid], cmap='Greens', vmin=0, vmax=1)
    axes[1].set_title(f'Ground Truth (Z={mid})')
    axes[1].axis('off')
    
    # Difference visualization
    diff = np.zeros((*voxels[mid].shape, 3))
    pred_slice = voxels[mid] > 0.5
    gt_slice = gt[mid] > 0.5
    diff[pred_slice & gt_slice] = [0, 1, 0]    # Green: correct
    diff[pred_slice & ~gt_slice] = [1, 0, 0]   # Red: excess
    diff[~pred_slice & gt_slice] = [0, 0, 1]   # Blue: missing
    
    axes[2].imshow(diff)
    axes[2].set_title('Diff (G=OK, R=Excess, B=Missing)')
    axes[2].axis('off')
    
    plt.suptitle(f'Step {step}')
    plt.tight_layout()
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()


# =============================================================================
# MAIN TRAINING LOOP
# =============================================================================

def train(args):
    """Main training function."""
    print("=" * 70)
    print("TAWRA N2 PRIVILEGED TRAINING (Sim-to-Real)")
    print("=" * 70)
    print(f"N1 Checkpoint: {args.n1_checkpoint}")
    print(f"Data: {args.data_dir}")
    print(f"Resolution: 32³")
    print(f"Timesteps: {args.timesteps}")
    print(f"Device: {args.device}")
    print()
    print("PRIVILEGED REWARD FUNCTION (Equation 5):")
    print("  R_total = R_semantic + R_consistency + R_sparsity")
    print()
    print("  R_semantic (Teacher - uses GT):")
    print(f"    Carve Excess:   +{Config.reward_carve_excess}")
    print(f"    Carve GT:       -{Config.penalty_carve_gt} (SAFETY VIOLATION)")
    print()
    print("  R_consistency (Constraint - uses VH surface):")
    print(f"    Break Surface:  -{Config.penalty_break_silhouette}")
    print()
    print("  R_sparsity (Occam's Razor):")
    print(f"    Activity Bonus: +{Config.reward_activity}")
    print("=" * 70)
    
    # Setup
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / 'diagnostics').mkdir(exist_ok=True)
    
    device = args.device
    config = Config()
    
    # Load N1 (frozen)
    n1_model = load_n1(args.n1_checkpoint, device)
    print("[N1] Loaded (frozen)")
    
    # Load datasets
    train_dataset = TAWRADataset(args.data_dir, split='train')
    test_dataset = TAWRADataset(args.data_dir, split='test')
    print(f"[DATA] Train: {len(train_dataset)} | Test: {len(test_dataset)}")
    
    # Create environment
    env = N2PrivilegedEnv(n1_model, config, device)
    
    # Create policy
    policy = N2PolicyOptimized(max_valid=5000).to(device)
    trainer = PPOTrainer(policy, config, device)
    
    # Training state
    total_steps = 0
    episode = 0
    best_iou = 0.0
    
    # Metrics - using deque for moving average
    episode_rewards = collections.deque(maxlen=100)
    episode_ious = collections.deque(maxlen=100)
    last_episode_iou = 0.0  # Track last completed episode IoU
    
    start_time = time.time()
    
    # Initial episode - find a valid asset
    for _ in range(100):  # Try up to 100 assets to find a valid one
        asset_idx = np.random.randint(len(train_dataset))
        sil, vox = train_dataset[asset_idx]
        silhouettes = sil.numpy() if hasattr(sil, 'numpy') else np.array(sil)
        gt_voxels = vox.numpy() if hasattr(vox, 'numpy') else np.array(vox)
        
        # Skip empty assets
        if (gt_voxels > 0.5).sum() < 10:
            continue
        
        env.load_asset(silhouettes, gt_voxels)
        obs, info = env.reset()
        
        # Skip if no excess voxels (nothing to carve)
        if info['excess_voxels'] > 0:
            break
    
    print(f"[INIT] VH IoU: {info['initial_iou']:.3f}, Excess: {info['excess_voxels']}")
    print("=" * 70)
    
    ep_reward = 0
    
    while total_steps < args.timesteps:
        # Collect rollout
        for _ in range(config.rollout_steps):
            n_valid = obs['n_valid']
            
            if n_valid == 0:
                # No valid actions, find a new valid asset and reset
                for _ in range(50):
                    asset_idx = np.random.randint(len(train_dataset))
                    sil, vox = train_dataset[asset_idx]
                    silhouettes = sil.numpy() if hasattr(sil, 'numpy') else np.array(sil)
                    gt_voxels = vox.numpy() if hasattr(vox, 'numpy') else np.array(vox)
                    
                    if (gt_voxels > 0.5).sum() < 10:
                        continue
                    
                    env.load_asset(silhouettes, gt_voxels)
                    obs, info = env.reset()
                    
                    if info.get('excess_voxels', 0) > 0:
                        break
                
                episode += 1
                ep_reward = 0
                continue
            
            # Get action from policy
            obs_t = {
                'voxels': torch.from_numpy(obs['voxels']).float().unsqueeze(0).to(device),
                'silhouettes': torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device),
                'obb_params': torch.from_numpy(obs['obb_params']).float().unsqueeze(0).to(device)
            }
            
            with torch.no_grad():
                logits, value = policy(obs_t, n_valid)
                probs = F.softmax(logits[:, :n_valid], dim=-1).squeeze(0)
                dist = Categorical(probs)
                
                n_actions = min(config.actions_per_step, n_valid)
                actions = torch.multinomial(probs, n_actions, replacement=False)
                
                log_prob = sum(dist.log_prob(a) for a in actions) / n_actions
            
            actions_np = actions.cpu().numpy()
            
            # Step environment
            next_obs, reward, terminated, truncated, info = env.step(actions_np)
            done = terminated or truncated
            
            # Store transition
            trainer.store_transition(obs, actions_np, reward, value.item(), log_prob.item(), done)
            
            ep_reward += reward
            obs = next_obs
            total_steps += 1
            
            if done:
                # Get episode IoU from step info (safe access)
                episode_iou = info.get('iou', 0.0)
                last_episode_iou = episode_iou
                
                episode_rewards.append(ep_reward)
                episode_ious.append(episode_iou)
                
                # Track best based on moving average
                current_avg_iou = np.mean(episode_ious) if episode_ious else 0.0
                if current_avg_iou > best_iou:
                    best_iou = current_avg_iou
                    print(f"\n*** NEW BEST Avg IoU: {best_iou:.4f} (Episode IoU: {episode_iou:.4f}) ***\n")
                    torch.save({
                        'policy_state_dict': policy.state_dict(),
                        'best_iou': best_iou,
                        'total_steps': total_steps,
                        'config': {
                            'reward_carve_excess': config.reward_carve_excess,
                            'penalty_carve_gt': config.penalty_carve_gt,
                            'penalty_break_silhouette': config.penalty_break_silhouette,
                            'reward_activity': config.reward_activity
                        }
                    }, output_path / 'n2_privileged_best.pt')
                
                # New episode - find a valid asset
                for _ in range(50):
                    asset_idx = np.random.randint(len(train_dataset))
                    sil, vox = train_dataset[asset_idx]
                    silhouettes = sil.numpy() if hasattr(sil, 'numpy') else np.array(sil)
                    gt_voxels = vox.numpy() if hasattr(vox, 'numpy') else np.array(vox)
                    
                    # Skip empty assets
                    if (gt_voxels > 0.5).sum() < 10:
                        continue
                    
                    env.load_asset(silhouettes, gt_voxels)
                    obs, reset_info = env.reset()
                    
                    if reset_info.get('excess_voxels', 0) > 0:
                        break
                
                episode += 1
                ep_reward = 0
        
        # PPO update
        with torch.no_grad():
            obs_t = {
                'voxels': torch.from_numpy(obs['voxels']).float().unsqueeze(0).to(device),
                'silhouettes': torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device),
                'obb_params': torch.from_numpy(obs['obb_params']).float().unsqueeze(0).to(device)
            }
            _, next_value = policy(obs_t, obs['n_valid'])
        
        update_info = trainer.update(next_value.item())
        
        # Logging
        if total_steps % config.log_interval == 0:
            elapsed = time.time() - start_time
            fps = total_steps / elapsed if elapsed > 0 else 0
            
            # Convert deque to list for slicing (get last 10 items)
            recent_iou = np.mean(list(episode_ious)[-10:]) if episode_ious else 0.0
            recent_reward = np.mean(list(episode_rewards)[-10:]) if episode_rewards else 0.0
            
            loss = update_info.get('loss', 0)
            
            print(f"Step {total_steps:6d}/{args.timesteps} | Ep {episode:4d} | "
                  f"IoU: {recent_iou:.3f} | Reward: {recent_reward:+.1f} | "
                  f"Best: {best_iou:.3f} | Loss: {loss:.3f} | FPS: {fps:.0f}")
        
        # Visualization
        if total_steps % config.viz_interval == 0:
            save_diagnostic_slice(
                env.current_state,
                env.gt_voxels,
                str(output_path / 'diagnostics' / f'slice_step_{total_steps:06d}.png'),
                total_steps
            )
        
        # Save checkpoint
        if total_steps % config.save_interval == 0:
            torch.save({
                'policy_state_dict': policy.state_dict(),
                'optimizer_state_dict': trainer.optimizer.state_dict(),
                'total_steps': total_steps,
                'episode': episode,
                'best_iou': best_iou
            }, output_path / 'n2_privileged_checkpoint.pt')
    
    # Final save
    torch.save({
        'policy_state_dict': policy.state_dict(),
        'total_steps': total_steps,
        'episode': episode,
        'best_iou': best_iou
    }, output_path / 'n2_privileged_final.pt')
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Total steps: {total_steps}")
    print(f"Total episodes: {episode}")
    print(f"Best IoU: {best_iou:.4f}")
    print(f"Time: {time.time() - start_time:.1f}s")
    print("=" * 70)
    
    # Save metrics
    with open(output_path / 'metrics.json', 'w') as f:
        json.dump({
            'best_iou': best_iou,
            'total_steps': total_steps,
            'total_episodes': episode,
            'final_ious': list(episode_ious),  # deque -> list for JSON serialization
            'architecture': 'privileged_learning',
            'reward_function': {
                'R_semantic': 'GT-based teacher (privileged)',
                'R_consistency': 'VH surface penalty',
                'R_sparsity': 'Activity bonus'
            }
        }, f, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='TAWRA N2 Privileged Training')
    parser.add_argument('--n1_checkpoint', type=str, required=True,
                        help='Path to N1 checkpoint')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to TAWRA dataset')
    parser.add_argument('--timesteps', type=int, default=30000,
                        help='Total training timesteps')
    parser.add_argument('--output_dir', type=str, default='checkpoints/n2_privileged_run',
                        help='Output directory')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device (cpu or cuda)')
    
    args = parser.parse_args()
    train(args)
