"""
TAWRA N1 Hyperparameter Search
===============================

Systematically tests different hyperparameter combinations to find
the best configuration for N1 training.

Key insights:
1. Phase transitions are difficult - need smoother curriculum
2. Scale actions can explode the OBB - need tighter constraints
3. Need separate action scales for translation vs scale vs rotation

Usage:
    python scripts/hyperparam_search.py --quick  # Fast test
    python scripts/hyperparam_search.py --full   # Full search
"""

import sys
import os
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import itertools
import traceback

# Add project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from PIL import Image


# =============================================================================
# HYPERPARAMETER CONFIGURATIONS
# =============================================================================

@dataclass
class HyperParams:
    """Complete hyperparameter configuration."""
    # Network architecture
    feature_dim: int = 256
    hidden_dim: int = 128
    
    # PPO parameters
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    n_epochs: int = 4
    batch_size: int = 64
    
    # Action parameters (KEY for stability!)
    action_scale_translation: float = 0.05  # How much OBB can move per step
    action_scale_scale: float = 0.02        # How much OBB can resize per step
    action_scale_rotation: float = 0.02     # How much OBB can rotate per step
    log_std_init: float = -2.0              # Initial log_std for exploration
    
    # Environment parameters
    max_steps: int = 50
    
    # Reward parameters
    coverage_bonus: float = 1.0
    lambda_safety: float = 2.0
    containment_threshold: float = 0.05
    
    # Training parameters
    n_steps_per_update: int = 256
    
    def __str__(self):
        return (f"lr={self.lr:.0e}, "
                f"trans={self.action_scale_translation:.3f}, "
                f"scale={self.action_scale_scale:.3f}, "
                f"logstd={self.log_std_init:.1f}, "
                f"ent={self.ent_coef:.3f}")


# Hyperparameter search space
SEARCH_SPACE = {
    'lr': [1e-4, 3e-4, 1e-3],
    'action_scale_translation': [0.03, 0.05, 0.1],
    'action_scale_scale': [0.01, 0.02, 0.05],
    'log_std_init': [-3.0, -2.0, -1.5],
    'ent_coef': [0.001, 0.01, 0.05],
    'n_epochs': [4, 10],
}

# Quick search (fewer combinations)
QUICK_SEARCH_SPACE = {
    'lr': [3e-4, 1e-3],
    'action_scale_translation': [0.03, 0.05],
    'action_scale_scale': [0.01, 0.02],
    'log_std_init': [-3.0, -2.0],
    'ent_coef': [0.01],
    'n_epochs': [4],
}


# =============================================================================
# IMPROVED NEURAL NETWORK
# =============================================================================

class ImprovedN1Policy(nn.Module):
    """
    Improved N1 Policy with:
    - Separate action scales per action type
    - Better initialization
    - Layer normalization for stability
    """
    
    def __init__(
        self,
        feature_dim: int = 256,
        hidden_dim: int = 128,
        hp: HyperParams = None
    ):
        super().__init__()
        self.hp = hp or HyperParams()
        
        # Silhouette encoder with layer norm
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2))
        )
        
        self.sil_fc = nn.Sequential(
            nn.Linear(256 * 4, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU()
        )
        
        # OBB encoder
        self.obb_encoder = nn.Sequential(
            nn.Linear(9, 64),
            nn.LayerNorm(64),
            nn.ReLU()
        )
        
        # Backbone
        self.backbone = nn.Sequential(
            nn.Linear(feature_dim + 64, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        # Actor head (9 actions max: 3 translation + 3 scale + 3 rotation)
        self.actor_mean = nn.Linear(hidden_dim, 9)
        # Separate log_std per action type for better control
        self.actor_log_std = nn.Parameter(
            torch.tensor([self.hp.log_std_init] * 9)
        )
        
        # Critic head
        self.critic = nn.Linear(hidden_dim, 1)
        
        # Current action dimension
        self.current_action_dim = 3
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize with small weights for stability."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def set_action_dim(self, dim: int):
        self.current_action_dim = dim
    
    def get_action_scales(self) -> torch.Tensor:
        """Get action scale for each action dimension."""
        scales = torch.tensor([
            # Translation (cx, cy, cz)
            self.hp.action_scale_translation,
            self.hp.action_scale_translation,
            self.hp.action_scale_translation,
            # Scale (w, h, d)
            self.hp.action_scale_scale,
            self.hp.action_scale_scale,
            self.hp.action_scale_scale,
            # Rotation (rx, ry, rz)
            self.hp.action_scale_rotation,
            self.hp.action_scale_rotation,
            self.hp.action_scale_rotation,
        ])
        return scales[:self.current_action_dim]
    
    def forward(self, silhouettes: torch.Tensor, obb_params: torch.Tensor):
        # Encode silhouettes
        batch_size = silhouettes.shape[0]
        conv_out = self.conv(silhouettes)
        conv_out = conv_out.view(batch_size, -1)
        sil_features = self.sil_fc(conv_out)
        
        # Encode OBB
        obb_features = self.obb_encoder(obb_params)
        
        # Combine
        combined = torch.cat([sil_features, obb_features], dim=-1)
        features = self.backbone(combined)
        
        # Actor
        mean = self.actor_mean(features)[:, :self.current_action_dim]
        log_std = self.actor_log_std[:self.current_action_dim]
        std = torch.exp(log_std)
        
        # Critic
        value = self.critic(features)
        
        return mean, std, value
    
    def get_action(self, silhouettes: torch.Tensor, obb_params: torch.Tensor):
        mean, std, value = self.forward(silhouettes, obb_params)
        
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        
        # Apply per-action-type scaling
        scales = self.get_action_scales().to(action.device)
        action = torch.tanh(action) * scales
        
        return action, log_prob, value.squeeze(-1)
    
    def evaluate_actions(self, silhouettes, obb_params, actions):
        mean, std, value = self.forward(silhouettes, obb_params)
        
        # Reverse the scaling to get normalized actions
        scales = self.get_action_scales().to(actions.device)
        # Clamp to avoid atanh of ±1
        normalized = (actions / (scales + 1e-8)).clamp(-0.999, 0.999)
        # Inverse tanh
        action_unbounded = 0.5 * torch.log((1 + normalized) / (1 - normalized + 1e-8))
        
        dist = Normal(mean, std)
        log_prob = dist.log_prob(action_unbounded).sum(-1)
        entropy = dist.entropy().sum(-1)
        
        return log_prob, entropy, value.squeeze(-1)


# =============================================================================
# SIMPLIFIED TRAINER
# =============================================================================

class SimplePPOTrainer:
    """Simplified PPO trainer for hyperparameter search."""
    
    def __init__(self, policy: ImprovedN1Policy, hp: HyperParams, device: str = 'cpu'):
        self.policy = policy
        self.hp = hp
        self.device = device
        self.optimizer = optim.Adam(policy.parameters(), lr=hp.lr)
    
    def compute_gae(self, rewards, values, dones, next_value):
        """Compute GAE advantages."""
        advantages = np.zeros_like(rewards)
        last_gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
            
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.hp.gamma * next_val * next_non_terminal - values[t]
            advantages[t] = last_gae = delta + self.hp.gamma * self.hp.gae_lambda * next_non_terminal * last_gae
        
        returns = advantages + values
        return advantages, returns
    
    def update(self, buffer):
        """PPO update step."""
        # Convert to tensors
        silhouettes = torch.from_numpy(buffer['silhouettes']).float().to(self.device)
        obb_params = torch.from_numpy(buffer['obb_params']).float().to(self.device)
        actions = torch.from_numpy(buffer['actions']).float().to(self.device)
        old_log_probs = torch.from_numpy(buffer['log_probs']).float().to(self.device)
        advantages = torch.from_numpy(buffer['advantages']).float().to(self.device)
        returns = torch.from_numpy(buffer['returns']).float().to(self.device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        total_loss = 0
        n_updates = 0
        
        for _ in range(self.hp.n_epochs):
            # Shuffle indices
            indices = torch.randperm(len(silhouettes))
            
            for start in range(0, len(silhouettes), self.hp.batch_size):
                end = start + self.hp.batch_size
                batch_idx = indices[start:end]
                
                # Get current policy outputs
                log_probs, entropy, values = self.policy.evaluate_actions(
                    silhouettes[batch_idx],
                    obb_params[batch_idx],
                    actions[batch_idx]
                )
                
                # PPO clipped objective
                ratio = torch.exp(log_probs - old_log_probs[batch_idx])
                surr1 = ratio * advantages[batch_idx]
                surr2 = torch.clamp(ratio, 1 - self.hp.clip_epsilon, 1 + self.hp.clip_epsilon) * advantages[batch_idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = 0.5 * (values - returns[batch_idx]).pow(2).mean()
                
                # Entropy loss
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = policy_loss + self.hp.vf_coef * value_loss + self.hp.ent_coef * entropy_loss
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.hp.max_grad_norm)
                self.optimizer.step()
                
                total_loss += loss.item()
                n_updates += 1
        
        return {'loss': total_loss / max(1, n_updates)}


# =============================================================================
# IMPROVED ENVIRONMENT
# =============================================================================

class SimpleN1Env:
    """
    Simplified N1 environment for hyperparameter search.
    Uses numpy-only computations for speed.
    """
    
    def __init__(self, hp: HyperParams, resolution: int = 64):
        self.hp = hp
        self.resolution = resolution
        self.max_steps = hp.max_steps
        
        # Current state
        self.silhouettes = None  # (6, H, W)
        self.voxels = None       # (H, W, D)
        self.center = None       # (3,)
        self.extents = None      # (3,)
        self.rotation = None     # (3,)
        
        self.current_step = 0
        self.action_dim = 3
    
    def set_curriculum_phase(self, phase: str):
        """Set action dimension based on phase."""
        if phase == 'A':
            self.action_dim = 3  # Translation only
        elif phase == 'B':
            self.action_dim = 6  # + Scale
        else:
            self.action_dim = 9  # + Rotation
        print(f"[N1] Switched to Phase {phase}: action_dim={self.action_dim}")
    
    def load_asset(self, silhouettes: np.ndarray, voxels: np.ndarray):
        """Load a new asset."""
        self.silhouettes = silhouettes.astype(np.float32)
        self.voxels = voxels.astype(np.float32)
        
        # Compute initial OBB from voxels
        self._compute_initial_obb()
    
    def _compute_initial_obb(self):
        """Compute initial OBB from voxel grid."""
        occupied = np.where(self.voxels > 0.5)
        
        if len(occupied[0]) == 0:
            # Empty voxels - center of grid
            self.center = np.array([0.5, 0.5, 0.5], dtype=np.float32)
            self.extents = np.array([0.2, 0.2, 0.2], dtype=np.float32)
        else:
            # Bounding box of occupied voxels
            min_coords = np.array([occupied[i].min() for i in range(3)])
            max_coords = np.array([occupied[i].max() for i in range(3)])
            
            # Normalize to [0, 1]
            self.center = ((min_coords + max_coords) / 2.0 / self.resolution).astype(np.float32)
            self.extents = ((max_coords - min_coords + 1) / 2.0 / self.resolution).astype(np.float32)
            
            # Clamp extents to reasonable range
            self.extents = np.clip(self.extents, 0.05, 0.5)
        
        self.rotation = np.zeros(3, dtype=np.float32)
    
    def reset(self):
        """Reset environment."""
        self.current_step = 0
        self._compute_initial_obb()
        return self._get_obs(), {}
    
    def _get_obs(self):
        """Get current observation."""
        obb_params = np.concatenate([
            self.center, self.extents, self.rotation
        ])
        return {
            'silhouettes': self.silhouettes,
            'obb_params': obb_params
        }
    
    def step(self, action: np.ndarray):
        """Execute action."""
        self.current_step += 1
        
        # Apply action (action is already scaled by policy)
        if len(action) >= 3:
            self.center = np.clip(self.center + action[:3], 0.05, 0.95)
        
        if len(action) >= 6:
            # Scale changes - be more careful
            scale_delta = action[3:6]
            self.extents = np.clip(self.extents + scale_delta, 0.05, 0.5)
        
        if len(action) >= 9:
            self.rotation = np.clip(self.rotation + action[6:9], -np.pi/4, np.pi/4)
        
        # Compute reward
        reward, metrics = self._compute_reward()
        
        # Check termination
        done = self.current_step >= self.max_steps
        
        return self._get_obs(), reward, done, False, metrics
    
    def _compute_reward(self):
        """Compute reward based on OBB-silhouette coverage."""
        # Project OBB to 2D for each view
        coverage_scores = []
        p_out_scores = []
        
        # For each orthographic view
        view_axes = [
            (0, 1, 2),  # front: XY plane, looking along Z
            (0, 1, 2),  # back: same
            (1, 2, 0),  # left: YZ plane, looking along X
            (1, 2, 0),  # right: same
            (0, 2, 1),  # top: XZ plane, looking along Y
            (0, 2, 1),  # bottom: same
        ]
        
        for v, (ax1, ax2, _) in enumerate(view_axes):
            gt_sil = self.silhouettes[v]
            
            # Project OBB to 2D rectangle
            c1, c2 = self.center[ax1], self.center[ax2]
            e1, e2 = self.extents[ax1], self.extents[ax2]
            
            # Convert to pixel coordinates
            y1 = int((c1 - e1) * self.resolution)
            y2 = int((c1 + e1) * self.resolution)
            x1 = int((c2 - e2) * self.resolution)
            x2 = int((c2 + e2) * self.resolution)
            
            # Clamp to image bounds
            y1, y2 = max(0, y1), min(self.resolution, y2)
            x1, x2 = max(0, x1), min(self.resolution, x2)
            
            if y2 <= y1 or x2 <= x1:
                coverage_scores.append(0.0)
                p_out_scores.append(1.0)
                continue
            
            # Create projected silhouette
            proj_sil = np.zeros_like(gt_sil)
            proj_sil[y1:y2, x1:x2] = 1.0
            
            # Coverage: how much of GT is covered by OBB
            gt_area = (gt_sil > 0.5).sum()
            if gt_area > 0:
                intersection = ((gt_sil > 0.5) & (proj_sil > 0.5)).sum()
                coverage = intersection / gt_area
            else:
                coverage = 0.0
            
            # P_out: how much of OBB is outside GT
            obb_area = (proj_sil > 0.5).sum()
            if obb_area > 0:
                outside = ((proj_sil > 0.5) & (gt_sil <= 0.5)).sum()
                p_out = outside / obb_area
            else:
                p_out = 1.0
            
            coverage_scores.append(coverage)
            p_out_scores.append(p_out)
        
        # Average across views
        coverage = np.mean(coverage_scores)
        p_out = np.mean(p_out_scores)
        
        # Reward formula: coverage bonus - safety penalty
        reward = self.hp.coverage_bonus * coverage - self.hp.lambda_safety * (p_out ** 2)
        
        # Scale reward for RL
        reward = reward * 100  # Scale to roughly [-200, 100] range
        
        return reward, {
            'coverage': coverage,
            'p_out': p_out,
            'reward': reward
        }


# =============================================================================
# ASSET LOADING
# =============================================================================

class AssetLoader:
    """Load assets for training."""
    
    def __init__(self, data_dir: str, max_assets: int = 500):
        self.data_dir = Path(data_dir)
        self.assets = self._find_assets()[:max_assets]  # Limit for speed
        self.idx = 0
        print(f"Loaded {len(self.assets)} assets from {data_dir}")
    
    def _find_assets(self):
        assets = [p for p in self.data_dir.iterdir() if p.is_dir()]
        return sorted(assets)
    
    def load_batch(self, batch_size: int = 1):
        sils, voxs = [], []
        for _ in range(batch_size):
            path = self.assets[self.idx % len(self.assets)]
            self.idx += 1
            sil, vox = self._load_asset(path)
            sils.append(sil)
            voxs.append(vox)
        return np.stack(sils), np.stack(voxs)
    
    def _load_asset(self, path: Path):
        # Load voxels
        npz_path = path / 'rl_data.npz'
        if npz_path.exists():
            data = np.load(npz_path)
            voxels = data.get('voxel_grid', data.get('voxels', np.zeros((64, 64, 64))))
        else:
            voxels = np.zeros((64, 64, 64))
        voxels = voxels.astype(np.float32)
        
        # Load silhouettes
        sil_dir = path / 'silhouettes'
        silhouettes = np.zeros((6, 64, 64), dtype=np.float32)
        
        view_names = ['front', 'back', 'left', 'right', 'top', 'bottom']
        for i, name in enumerate(view_names):
            sil_path = sil_dir / f'{name}.png'
            if sil_path.exists():
                img = Image.open(sil_path).convert('L').resize((64, 64))
                silhouettes[i] = np.array(img) / 255.0
        
        return silhouettes, voxels


# =============================================================================
# TRAINING FUNCTION
# =============================================================================

def train_with_hyperparams(
    hp: HyperParams,
    data_dir: str,
    n_timesteps: int = 5000,
    device: str = 'cpu'
) -> Dict:
    """
    Train with given hyperparameters and return metrics.
    """
    results = {
        'hyperparams': str(hp),
        'phases': {},
        'final_coverage': 0.0,
        'success': False,
        'error': None
    }
    
    try:
        # Create components
        loader = AssetLoader(data_dir, max_assets=200)  # Subset for speed
        env = SimpleN1Env(hp)
        policy = ImprovedN1Policy(hp=hp).to(device)
        trainer = SimplePPOTrainer(policy, hp, device)
        
        # Train each phase
        for phase in ['A', 'B', 'C']:
            phase_results = train_phase(
                policy=policy,
                trainer=trainer,
                env=env,
                loader=loader,
                phase=phase,
                n_timesteps=n_timesteps // 3,  # Split across phases
                hp=hp,
                device=device
            )
            results['phases'][phase] = phase_results
            
            # Check if phase failed completely
            if phase_results['best_coverage'] < 0.05:
                print(f"  ⚠ Phase {phase} failed (coverage < 5%)")
                # Don't continue to next phase
                break
        
        # Final metrics
        final_phase = list(results['phases'].keys())[-1]
        results['final_coverage'] = results['phases'][final_phase]['best_coverage']
        results['success'] = results['final_coverage'] > 0.3
        
    except Exception as e:
        results['error'] = str(e)
        traceback.print_exc()
    
    return results


def train_phase(
    policy: ImprovedN1Policy,
    trainer: SimplePPOTrainer,
    env: SimpleN1Env,
    loader: AssetLoader,
    phase: str,
    n_timesteps: int,
    hp: HyperParams,
    device: str
) -> Dict:
    """Train one curriculum phase."""
    
    print(f"\n  Phase {phase} ({n_timesteps} steps)")
    
    env.set_curriculum_phase(phase)
    policy.set_action_dim(env.action_dim)
    
    metrics = {
        'rewards': [],
        'coverage': [],
        'best_coverage': 0.0
    }
    
    n_steps_per_update = hp.n_steps_per_update
    total_steps = 0
    
    while total_steps < n_timesteps:
        # Load asset
        sils, voxs = loader.load_batch(1)
        env.load_asset(sils[0], voxs[0])
        obs, _ = env.reset()
        
        # Collect rollout
        rollout = {
            'silhouettes': [], 'obb_params': [], 'actions': [],
            'log_probs': [], 'rewards': [], 'values': [], 'dones': []
        }
        
        episode_reward = 0
        
        for step in range(n_steps_per_update):
            sil_t = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device)
            obb_t = torch.from_numpy(obs['obb_params']).float().unsqueeze(0).to(device)
            
            with torch.no_grad():
                action, log_prob, value = policy.get_action(sil_t, obb_t)
            
            action_np = action.cpu().numpy().squeeze()
            next_obs, reward, done, _, info = env.step(action_np)
            
            rollout['silhouettes'].append(obs['silhouettes'])
            rollout['obb_params'].append(obs['obb_params'])
            rollout['actions'].append(action_np)
            rollout['log_probs'].append(log_prob.item())
            rollout['rewards'].append(reward)
            rollout['values'].append(value.item())
            rollout['dones'].append(done)
            
            episode_reward += reward
            total_steps += 1
            
            if done:
                metrics['rewards'].append(episode_reward)
                metrics['coverage'].append(info.get('coverage', 0))
                metrics['best_coverage'] = max(metrics['best_coverage'], info.get('coverage', 0))
                
                sils, voxs = loader.load_batch(1)
                env.load_asset(sils[0], voxs[0])
                obs, _ = env.reset()
                episode_reward = 0
            else:
                obs = next_obs
        
        # Compute GAE
        with torch.no_grad():
            sil_t = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device)
            obb_t = torch.from_numpy(obs['obb_params']).float().unsqueeze(0).to(device)
            _, _, next_value = policy.get_action(sil_t, obb_t)
        
        advantages, returns = trainer.compute_gae(
            np.array(rollout['rewards']),
            np.array(rollout['values']),
            np.array(rollout['dones']),
            next_value.item()
        )
        
        buffer = {
            'silhouettes': np.array(rollout['silhouettes']),
            'obb_params': np.array(rollout['obb_params']),
            'actions': np.array(rollout['actions']),
            'log_probs': np.array(rollout['log_probs']),
            'advantages': advantages,
            'returns': returns
        }
        
        trainer.update(buffer)
    
    # Summary
    if metrics['coverage']:
        avg_coverage = np.mean(metrics['coverage'][-20:]) if len(metrics['coverage']) >= 20 else np.mean(metrics['coverage'])
        print(f"    → Avg coverage: {avg_coverage:.1%}, Best: {metrics['best_coverage']:.1%}")
    
    return metrics


# =============================================================================
# HYPERPARAMETER SEARCH
# =============================================================================

def run_hyperparam_search(
    data_dir: str,
    output_dir: str,
    search_space: Dict,
    n_timesteps: int = 5000,
    device: str = 'cpu'
):
    """Run hyperparameter grid search."""
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Generate all combinations
    keys = list(search_space.keys())
    values = [search_space[k] for k in keys]
    combinations = list(itertools.product(*values))
    
    print(f"\n{'='*70}")
    print(f"TAWRA N1 Hyperparameter Search")
    print(f"{'='*70}")
    print(f"Search space: {len(combinations)} combinations")
    print(f"Timesteps per config: {n_timesteps}")
    print(f"Device: {device}")
    print(f"{'='*70}\n")
    
    all_results = []
    best_result = None
    best_coverage = 0.0
    
    for i, combo in enumerate(combinations):
        # Create hyperparams
        hp = HyperParams()
        for k, v in zip(keys, combo):
            setattr(hp, k, v)
        
        print(f"\n[{i+1}/{len(combinations)}] Testing: {hp}")
        
        start_time = time.time()
        result = train_with_hyperparams(hp, data_dir, n_timesteps, device)
        elapsed = time.time() - start_time
        
        result['elapsed_seconds'] = elapsed
        result['config'] = {k: v for k, v in zip(keys, combo)}
        all_results.append(result)
        
        # Track best
        if result['final_coverage'] > best_coverage:
            best_coverage = result['final_coverage']
            best_result = result
            print(f"  ★ New best! Coverage: {best_coverage:.1%}")
        
        # Save intermediate results
        results_file = output_path / 'search_results.json'
        with open(results_file, 'w') as f:
            json.dump({
                'all_results': all_results,
                'best_result': best_result,
                'best_coverage': best_coverage
            }, f, indent=2, default=str)
    
    # Final summary
    print(f"\n{'='*70}")
    print("SEARCH COMPLETE")
    print(f"{'='*70}")
    print(f"Best configuration:")
    print(f"  Coverage: {best_coverage:.1%}")
    print(f"  Params: {best_result['hyperparams']}")
    print(f"\nResults saved to: {results_file}")
    
    return all_results, best_result


# =============================================================================
# MAIN
# =============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='N1 Hyperparameter Search')
    parser.add_argument('--data_dir', type=str, default='D:/TAWRA_Dataset_V2')
    parser.add_argument('--output_dir', type=str, default='outputs/hyperparam_search')
    parser.add_argument('--quick', action='store_true', help='Quick search with fewer combinations')
    parser.add_argument('--full', action='store_true', help='Full search')
    parser.add_argument('--timesteps', type=int, default=5000, help='Timesteps per config')
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()
    
    search_space = QUICK_SEARCH_SPACE if args.quick else SEARCH_SPACE
    
    run_hyperparam_search(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        search_space=search_space,
        n_timesteps=args.timesteps,
        device=args.device
    )


if __name__ == '__main__':
    main()
