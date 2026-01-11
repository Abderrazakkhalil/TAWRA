"""
TAWRA N1 Progressive Curriculum Training
==========================================

This script implements a more robust curriculum learning strategy:
1. Phase A: Learn translation with 40% of timesteps
2. Phase A→B: Gradual introduction of scale (freeze translation weights)
3. Phase B: Full scale learning with 35% of timesteps
4. Phase B→C: Gradual introduction of rotation
5. Phase C: Full training with 25% of timesteps

Key improvements:
- Lower learning rate for curriculum transitions
- Action masking to prevent scale/rotation from exploding
- Gradual unfreezing of dimensions
- Smaller batch size for stability

Best hyperparameters from grid search (Config 7):
- lr: 3e-4 (CRITICAL - lr=1e-3 causes catastrophic collapse)
- action_scale_translation: 0.05
- action_scale_scale: 0.02
- action_scale_rotation: 0.02
- log_std_init: -3.0
- ent_coef: 0.01

Usage:
    python scripts/train_n1_progressive.py --data_dir D:/TAWRA_Dataset_V2 --timesteps 50000
    python scripts/train_n1_progressive.py --data_dir D:/TAWRA_Dataset_V2 --timesteps 100000 --device cuda
"""

import sys
import os
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from PIL import Image


# =============================================================================
# HYPERPARAMETERS
# =============================================================================

@dataclass
class HyperParams:
    """Optimal hyperparameters with progressive curriculum support."""
    # Network
    feature_dim: int = 256
    hidden_dim: int = 128
    
    # PPO - Conservative settings for stability
    lr: float = 3e-4
    lr_transition: float = 1e-4  # Lower LR during phase transitions
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    n_epochs: int = 4
    batch_size: int = 64
    
    # Action scales - from Config 7
    action_scale_translation: float = 0.05
    action_scale_scale: float = 0.02
    action_scale_rotation: float = 0.02
    log_std_init: float = -3.0
    
    # CRITICAL: Action clipping for new dimensions
    # When introducing scale, start with tiny actions
    scale_action_warmup: float = 0.005  # Start scale actions at 0.5% of full range
    rotation_action_warmup: float = 0.005  # Same for rotation
    warmup_steps: int = 500  # Steps to reach full action range
    
    # Environment
    max_steps: int = 50
    
    # Reward
    coverage_bonus: float = 1.0
    lambda_safety: float = 2.0
    
    # Training
    n_steps_per_update: int = 256
    log_interval: int = 10


# =============================================================================
# POLICY NETWORK
# =============================================================================

class ProgressiveN1Policy(nn.Module):
    """
    N1 Policy with progressive curriculum support.
    
    Key features:
    - Separate log_std for each action type
    - Action masking for gradual introduction
    - Per-dimension learning rate support
    """
    
    def __init__(self, hp: HyperParams):
        super().__init__()
        self.hp = hp
        
        # Silhouette encoder
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4)
        )
        
        self.sil_fc = nn.Sequential(
            nn.Linear(128 * 4 * 4, hp.feature_dim),
            nn.LayerNorm(hp.feature_dim),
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
            nn.Linear(hp.feature_dim + 64, hp.hidden_dim),
            nn.LayerNorm(hp.hidden_dim),
            nn.ReLU(),
            nn.Linear(hp.hidden_dim, hp.hidden_dim),
            nn.LayerNorm(hp.hidden_dim),
            nn.ReLU()
        )
        
        # Separate actor heads for each action type
        # This allows independent control during curriculum
        self.actor_translation = nn.Linear(hp.hidden_dim, 3)
        self.actor_scale = nn.Linear(hp.hidden_dim, 3)
        self.actor_rotation = nn.Linear(hp.hidden_dim, 3)
        
        # Separate log_std for each type - initialize scale/rotation more conservatively
        self.log_std_translation = nn.Parameter(torch.full((3,), hp.log_std_init))
        self.log_std_scale = nn.Parameter(torch.full((3,), hp.log_std_init - 1.0))  # Even smaller variance
        self.log_std_rotation = nn.Parameter(torch.full((3,), hp.log_std_init - 1.0))
        
        # Critic
        self.critic = nn.Linear(hp.hidden_dim, 1)
        
        # Curriculum state
        self.current_phase = 'A'
        self.warmup_progress = 0.0  # 0 to 1 during warmup
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # Extra conservative init for scale and rotation
        nn.init.orthogonal_(self.actor_scale.weight, gain=0.001)
        nn.init.orthogonal_(self.actor_rotation.weight, gain=0.001)
    
    def set_phase(self, phase: str, warmup_progress: float = 0.0):
        """Set curriculum phase with optional warmup progress."""
        self.current_phase = phase
        self.warmup_progress = warmup_progress
    
    def get_action_scales(self) -> torch.Tensor:
        """Get per-action scales with warmup blending."""
        base_scales = torch.tensor([
            self.hp.action_scale_translation,
            self.hp.action_scale_translation,
            self.hp.action_scale_translation,
            self.hp.action_scale_scale,
            self.hp.action_scale_scale,
            self.hp.action_scale_scale,
            self.hp.action_scale_rotation,
            self.hp.action_scale_rotation,
            self.hp.action_scale_rotation,
        ])
        
        # During warmup, blend from tiny to full scale
        if self.current_phase == 'B' and self.warmup_progress < 1.0:
            # Scale dimensions are being warmed up
            scale_mult = self.hp.scale_action_warmup + (1 - self.hp.scale_action_warmup) * self.warmup_progress
            base_scales[3:6] = base_scales[3:6] * scale_mult
        
        if self.current_phase == 'C' and self.warmup_progress < 1.0:
            # Rotation dimensions are being warmed up
            rot_mult = self.hp.rotation_action_warmup + (1 - self.hp.rotation_action_warmup) * self.warmup_progress
            base_scales[6:9] = base_scales[6:9] * rot_mult
        
        return base_scales
    
    def forward(self, silhouettes: torch.Tensor, obb_params: torch.Tensor):
        batch_size = silhouettes.shape[0]
        conv_out = self.conv(silhouettes)
        conv_out = conv_out.view(batch_size, -1)
        sil_features = self.sil_fc(conv_out)
        
        obb_features = self.obb_encoder(obb_params)
        combined = torch.cat([sil_features, obb_features], dim=-1)
        features = self.backbone(combined)
        
        # Get action means from separate heads
        mean_trans = self.actor_translation(features)
        mean_scale = self.actor_scale(features)
        mean_rot = self.actor_rotation(features)
        
        # Combine based on phase
        if self.current_phase == 'A':
            mean = mean_trans
            log_std = self.log_std_translation
        elif self.current_phase == 'B':
            mean = torch.cat([mean_trans, mean_scale], dim=-1)
            log_std = torch.cat([self.log_std_translation, self.log_std_scale])
        else:
            mean = torch.cat([mean_trans, mean_scale, mean_rot], dim=-1)
            log_std = torch.cat([self.log_std_translation, self.log_std_scale, self.log_std_rotation])
        
        std = torch.exp(log_std)
        value = self.critic(features)
        
        return mean, std, value
    
    def get_action(self, silhouettes: torch.Tensor, obb_params: torch.Tensor):
        mean, std, value = self.forward(silhouettes, obb_params)
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        
        # Get current scales and apply
        scales = self.get_action_scales()[:len(action[0])].to(action.device)
        action = torch.tanh(action) * scales
        
        return action, log_prob, value.squeeze(-1)
    
    def evaluate_actions(self, silhouettes, obb_params, actions):
        mean, std, value = self.forward(silhouettes, obb_params)
        
        # Inverse transform
        action_dim = actions.shape[-1]
        scales = self.get_action_scales()[:action_dim].to(actions.device)
        normalized = (actions / (scales + 1e-8)).clamp(-0.999, 0.999)
        action_unbounded = 0.5 * torch.log((1 + normalized) / (1 - normalized + 1e-8))
        
        dist = Normal(mean, std)
        log_prob = dist.log_prob(action_unbounded).sum(-1)
        entropy = dist.entropy().sum(-1)
        
        return log_prob, entropy, value.squeeze(-1)
    
    def get_translation_params(self):
        """Get parameters related to translation (for freezing)."""
        return list(self.actor_translation.parameters()) + [self.log_std_translation]
    
    def get_scale_params(self):
        """Get parameters related to scale."""
        return list(self.actor_scale.parameters()) + [self.log_std_scale]
    
    def get_rotation_params(self):
        """Get parameters related to rotation."""
        return list(self.actor_rotation.parameters()) + [self.log_std_rotation]


# =============================================================================
# ENVIRONMENT
# =============================================================================

class N1Environment:
    def __init__(self, hp: HyperParams, resolution: int = 64):
        self.hp = hp
        self.resolution = resolution
        self.max_steps = hp.max_steps
        
        self.silhouettes = None
        self.voxels = None
        self.center = None
        self.extents = None
        self.rotation = None
        
        self.current_step = 0
        self.action_dim = 3
    
    def set_phase(self, phase: str):
        if phase == 'A':
            self.action_dim = 3
        elif phase == 'B':
            self.action_dim = 6
        else:
            self.action_dim = 9
        print(f"[Env] Phase {phase}: action_dim={self.action_dim}")
    
    def load_asset(self, silhouettes: np.ndarray, voxels: np.ndarray):
        self.silhouettes = silhouettes.astype(np.float32)
        self.voxels = voxels.astype(np.float32)
        self._compute_initial_obb()
    
    def _compute_initial_obb(self):
        occupied = np.where(self.voxels > 0.5)
        
        if len(occupied[0]) == 0:
            self.center = np.array([0.5, 0.5, 0.5], dtype=np.float32)
            self.extents = np.array([0.2, 0.2, 0.2], dtype=np.float32)
        else:
            min_coords = np.array([occupied[i].min() for i in range(3)])
            max_coords = np.array([occupied[i].max() for i in range(3)])
            
            self.center = ((min_coords + max_coords) / 2.0 / self.resolution).astype(np.float32)
            self.extents = ((max_coords - min_coords + 1) / 2.0 / self.resolution).astype(np.float32)
            self.extents = np.clip(self.extents, 0.05, 0.5)
        
        self.rotation = np.zeros(3, dtype=np.float32)
        
        # Store initial state for reference
        self.initial_center = self.center.copy()
        self.initial_extents = self.extents.copy()
    
    def reset(self):
        self.current_step = 0
        self._compute_initial_obb()
        return self._get_obs(), {}
    
    def _get_obs(self):
        obb_params = np.concatenate([self.center, self.extents, self.rotation])
        return {'silhouettes': self.silhouettes, 'obb_params': obb_params}
    
    def step(self, action: np.ndarray):
        self.current_step += 1
        
        # Translation (always applied)
        if len(action) >= 3:
            self.center = np.clip(self.center + action[:3], 0.05, 0.95)
        
        # Scale (only in Phase B+)
        if len(action) >= 6:
            # Clip scale deltas to prevent explosion
            scale_delta = np.clip(action[3:6], -0.03, 0.03)
            self.extents = np.clip(self.extents + scale_delta, 0.05, 0.5)
        
        # Rotation (only in Phase C)
        if len(action) >= 9:
            rot_delta = np.clip(action[6:9], -0.05, 0.05)
            self.rotation = np.clip(self.rotation + rot_delta, -np.pi/4, np.pi/4)
        
        reward, metrics = self._compute_reward()
        done = self.current_step >= self.max_steps
        
        return self._get_obs(), reward, done, False, metrics
    
    def _compute_reward(self):
        coverage_scores = []
        p_out_scores = []
        
        view_axes = [
            (0, 1, 2), (0, 1, 2),
            (1, 2, 0), (1, 2, 0),
            (0, 2, 1), (0, 2, 1),
        ]
        
        for v, (ax1, ax2, _) in enumerate(view_axes):
            gt_sil = self.silhouettes[v]
            
            c1, c2 = self.center[ax1], self.center[ax2]
            e1, e2 = self.extents[ax1], self.extents[ax2]
            
            y1 = int((c1 - e1) * self.resolution)
            y2 = int((c1 + e1) * self.resolution)
            x1 = int((c2 - e2) * self.resolution)
            x2 = int((c2 + e2) * self.resolution)
            
            y1, y2 = max(0, y1), min(self.resolution, y2)
            x1, x2 = max(0, x1), min(self.resolution, x2)
            
            if y2 <= y1 or x2 <= x1:
                coverage_scores.append(0.0)
                p_out_scores.append(1.0)
                continue
            
            proj_sil = np.zeros_like(gt_sil)
            proj_sil[y1:y2, x1:x2] = 1.0
            
            gt_area = (gt_sil > 0.5).sum()
            if gt_area > 0:
                intersection = ((gt_sil > 0.5) & (proj_sil > 0.5)).sum()
                coverage = intersection / gt_area
            else:
                coverage = 0.0
            
            proj_area = proj_sil.sum()
            if proj_area > 0:
                outside = ((proj_sil > 0.5) & (gt_sil <= 0.5)).sum()
                p_out = outside / proj_area
            else:
                p_out = 0.0
            
            coverage_scores.append(coverage)
            p_out_scores.append(p_out)
        
        avg_coverage = np.mean(coverage_scores)
        avg_p_out = np.mean(p_out_scores)
        
        coverage_reward = self.hp.coverage_bonus * avg_coverage * 100
        safety_penalty = -self.hp.lambda_safety * avg_p_out * 100
        
        reward = coverage_reward + safety_penalty
        
        return reward, {'coverage': avg_coverage * 100, 'p_out': avg_p_out * 100}


# =============================================================================
# TRAINER
# =============================================================================

class ProgressiveTrainer:
    """
    Trainer with phase-aware optimizer configuration.
    """
    
    def __init__(self, policy: ProgressiveN1Policy, hp: HyperParams, device: str):
        self.policy = policy
        self.hp = hp
        self.device = device
        self.optimizer = None
        self._create_optimizer('A')
    
    def _create_optimizer(self, phase: str, transition: bool = False):
        """Create optimizer with phase-specific learning rates."""
        lr = self.hp.lr_transition if transition else self.hp.lr
        
        param_groups = []
        
        # Shared parameters (conv, backbone, critic)
        shared_params = []
        for name, param in self.policy.named_parameters():
            if 'actor_translation' not in name and 'actor_scale' not in name and \
               'actor_rotation' not in name and 'log_std' not in name:
                shared_params.append(param)
        param_groups.append({'params': shared_params, 'lr': lr})
        
        # Translation parameters
        trans_params = list(self.policy.actor_translation.parameters()) + [self.policy.log_std_translation]
        if phase == 'A':
            # Full learning rate
            param_groups.append({'params': trans_params, 'lr': lr})
        else:
            # Reduced learning rate after Phase A (preserve what was learned)
            param_groups.append({'params': trans_params, 'lr': lr * 0.1})
        
        # Scale parameters
        scale_params = list(self.policy.actor_scale.parameters()) + [self.policy.log_std_scale]
        if phase in ['B', 'C']:
            param_groups.append({'params': scale_params, 'lr': lr})
        else:
            # Not training yet
            param_groups.append({'params': scale_params, 'lr': 0.0})
        
        # Rotation parameters
        rot_params = list(self.policy.actor_rotation.parameters()) + [self.policy.log_std_rotation]
        if phase == 'C':
            param_groups.append({'params': rot_params, 'lr': lr})
        else:
            # Not training yet
            param_groups.append({'params': rot_params, 'lr': 0.0})
        
        self.optimizer = optim.Adam(param_groups)
    
    def set_phase(self, phase: str, transition: bool = False):
        """Switch to new phase with appropriate optimizer."""
        self._create_optimizer(phase, transition)
    
    def compute_gae(self, rewards, values, dones, next_value):
        advantages = np.zeros_like(rewards)
        last_gae = 0
        
        for t in reversed(range(len(rewards))):
            next_val = next_value if t == len(rewards) - 1 else values[t + 1]
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.hp.gamma * next_val * next_non_terminal - values[t]
            advantages[t] = last_gae = delta + self.hp.gamma * self.hp.gae_lambda * next_non_terminal * last_gae
        
        returns = advantages + values
        return advantages, returns
    
    def update(self, buffer):
        silhouettes = torch.from_numpy(buffer['silhouettes']).float().to(self.device)
        obb_params = torch.from_numpy(buffer['obb_params']).float().to(self.device)
        actions = torch.from_numpy(buffer['actions']).float().to(self.device)
        old_log_probs = torch.from_numpy(buffer['log_probs']).float().to(self.device)
        advantages = torch.from_numpy(buffer['advantages']).float().to(self.device)
        returns = torch.from_numpy(buffer['returns']).float().to(self.device)
        
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        total_loss = 0
        n_updates = 0
        
        for _ in range(self.hp.n_epochs):
            indices = torch.randperm(len(silhouettes))
            
            for start in range(0, len(silhouettes), self.hp.batch_size):
                end = start + self.hp.batch_size
                batch_idx = indices[start:end]
                
                log_probs, entropy, values = self.policy.evaluate_actions(
                    silhouettes[batch_idx],
                    obb_params[batch_idx],
                    actions[batch_idx]
                )
                
                ratio = torch.exp(log_probs - old_log_probs[batch_idx])
                surr1 = ratio * advantages[batch_idx]
                surr2 = torch.clamp(ratio, 1 - self.hp.clip_epsilon, 1 + self.hp.clip_epsilon) * advantages[batch_idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                
                value_loss = 0.5 * (values - returns[batch_idx]).pow(2).mean()
                entropy_loss = -entropy.mean()
                
                loss = policy_loss + self.hp.vf_coef * value_loss + self.hp.ent_coef * entropy_loss
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.hp.max_grad_norm)
                self.optimizer.step()
                
                total_loss += loss.item()
                n_updates += 1
        
        return {'loss': total_loss / max(1, n_updates)}


# =============================================================================
# DATA LOADER
# =============================================================================

class AssetLoader:
    def __init__(self, data_dir: str, max_assets: int = None, shuffle: bool = True):
        self.data_dir = Path(data_dir)
        self.assets = self._find_assets()
        if shuffle:
            np.random.shuffle(self.assets)
        if max_assets:
            self.assets = self.assets[:max_assets]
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
        npz_path = path / 'rl_data.npz'
        if npz_path.exists():
            data = np.load(npz_path)
            voxels = data.get('voxel_grid', data.get('voxels', np.zeros((64, 64, 64))))
        else:
            voxels = np.zeros((64, 64, 64))
        voxels = voxels.astype(np.float32)
        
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
# TRAINING FUNCTIONS
# =============================================================================

def train_phase(
    phase: str,
    policy: ProgressiveN1Policy,
    trainer: ProgressiveTrainer,
    env: N1Environment,
    loader: AssetLoader,
    hp: HyperParams,
    n_timesteps: int,
    device: str,
    warmup: bool = False
) -> Dict:
    """Train one curriculum phase."""
    
    print(f"\n{'='*60}")
    if warmup:
        print(f"Phase {phase} WARMUP: {n_timesteps} timesteps")
    else:
        print(f"Phase {phase}: {n_timesteps} timesteps")
    print(f"{'='*60}")
    
    env.set_phase(phase)
    policy.set_phase(phase, warmup_progress=0.0 if warmup else 1.0)
    trainer.set_phase(phase, transition=warmup)
    
    metrics = {
        'rewards': [],
        'coverage': [],
        'best_coverage': 0.0,
        'avg_coverage_final': 0.0
    }
    
    total_steps = 0
    n_episodes = 0
    warmup_steps = hp.warmup_steps if warmup else 0
    
    while total_steps < n_timesteps:
        # Update warmup progress
        if warmup and warmup_steps > 0:
            progress = min(1.0, total_steps / warmup_steps)
            policy.set_phase(phase, warmup_progress=progress)
        
        sils, voxs = loader.load_batch(1)
        env.load_asset(sils[0], voxs[0])
        obs, _ = env.reset()
        
        rollout = {
            'silhouettes': [], 'obb_params': [], 'actions': [],
            'log_probs': [], 'rewards': [], 'values': [], 'dones': []
        }
        
        episode_reward = 0
        last_coverage = 0
        
        for step in range(hp.max_steps):
            sil_t = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device)
            obb_t = torch.from_numpy(obs['obb_params']).float().unsqueeze(0).to(device)
            
            with torch.no_grad():
                action, log_prob, value = policy.get_action(sil_t, obb_t)
            
            action_np = action.cpu().numpy()[0]
            next_obs, reward, done, _, info = env.step(action_np)
            
            rollout['silhouettes'].append(obs['silhouettes'])
            rollout['obb_params'].append(obs['obb_params'])
            rollout['actions'].append(action_np)
            rollout['log_probs'].append(log_prob.item())
            rollout['rewards'].append(reward)
            rollout['values'].append(value.item())
            rollout['dones'].append(float(done))
            
            episode_reward += reward
            last_coverage = info['coverage']
            obs = next_obs
            total_steps += 1
            
            if done or total_steps >= n_timesteps:
                break
        
        # Compute advantages
        with torch.no_grad():
            sil_t = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device)
            obb_t = torch.from_numpy(obs['obb_params']).float().unsqueeze(0).to(device)
            _, _, next_value = policy.get_action(sil_t, obb_t)
            next_value = next_value.item()
        
        buffer = {
            'silhouettes': np.array(rollout['silhouettes']),
            'obb_params': np.array(rollout['obb_params']),
            'actions': np.array(rollout['actions']),
            'log_probs': np.array(rollout['log_probs']),
        }
        
        advantages, returns = trainer.compute_gae(
            np.array(rollout['rewards']),
            np.array(rollout['values']),
            np.array(rollout['dones']),
            next_value
        )
        buffer['advantages'] = advantages
        buffer['returns'] = returns
        
        update_info = trainer.update(buffer)
        
        metrics['rewards'].append(episode_reward)
        metrics['coverage'].append(last_coverage)
        metrics['best_coverage'] = max(metrics['best_coverage'], last_coverage)
        
        n_episodes += 1
        
        if n_episodes % hp.log_interval == 0:
            avg_r = np.mean(metrics['rewards'][-hp.log_interval:])
            avg_c = np.mean(metrics['coverage'][-hp.log_interval:])
            wp = "" if not warmup else f" (warmup: {policy.warmup_progress:.1%})"
            print(f"Step {total_steps:5d} | Eps: {n_episodes:4d} | "
                  f"Reward: {avg_r:+8.1f} | Coverage: {avg_c:5.1f}% | "
                  f"Loss: {update_info['loss']:.4f}{wp}")
    
    metrics['avg_coverage_final'] = np.mean(metrics['coverage'][-50:]) if len(metrics['coverage']) >= 50 else np.mean(metrics['coverage'])
    
    print(f"\n✓ Phase {phase} complete: Avg={metrics['avg_coverage_final']:.1f}%, Best={metrics['best_coverage']:.1f}%")
    
    return metrics


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='D:/TAWRA_Dataset_V2')
    parser.add_argument('--timesteps', type=int, default=50000)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--output', type=str, default='outputs/n1_progressive')
    parser.add_argument('--max_assets', type=int, default=None)
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("TAWRA N1 Progressive Curriculum Training")
    print("="*60)
    print(f"Device: {args.device}")
    print(f"Data: {args.data_dir}")
    print(f"Output: {args.output}")
    print(f"Total timesteps: {args.timesteps}")
    
    hp = HyperParams()
    loader = AssetLoader(args.data_dir, max_assets=args.max_assets, shuffle=True)
    env = N1Environment(hp)
    policy = ProgressiveN1Policy(hp).to(args.device)
    trainer = ProgressiveTrainer(policy, hp, args.device)
    
    # Timestep distribution:
    # Phase A: 40% (translation mastery)
    # Phase B warmup: 5%
    # Phase B: 30%
    # Phase C warmup: 5%
    # Phase C: 20%
    
    ts = args.timesteps
    phase_steps = {
        'A': int(ts * 0.40),
        'B_warmup': int(ts * 0.05),
        'B': int(ts * 0.30),
        'C_warmup': int(ts * 0.05),
        'C': int(ts * 0.20)
    }
    
    all_metrics = {}
    
    # Phase A
    metrics_a = train_phase('A', policy, trainer, env, loader, hp, 
                           phase_steps['A'], args.device, warmup=False)
    all_metrics['A'] = metrics_a
    torch.save(policy.state_dict(), output_dir / 'n1_phase_A.pt')
    
    # Phase B warmup
    metrics_b_warmup = train_phase('B', policy, trainer, env, loader, hp,
                                   phase_steps['B_warmup'], args.device, warmup=True)
    all_metrics['B_warmup'] = metrics_b_warmup
    
    # Phase B
    metrics_b = train_phase('B', policy, trainer, env, loader, hp,
                           phase_steps['B'], args.device, warmup=False)
    all_metrics['B'] = metrics_b
    torch.save(policy.state_dict(), output_dir / 'n1_phase_B.pt')
    
    # Phase C warmup
    metrics_c_warmup = train_phase('C', policy, trainer, env, loader, hp,
                                   phase_steps['C_warmup'], args.device, warmup=True)
    all_metrics['C_warmup'] = metrics_c_warmup
    
    # Phase C
    metrics_c = train_phase('C', policy, trainer, env, loader, hp,
                           phase_steps['C'], args.device, warmup=False)
    all_metrics['C'] = metrics_c
    torch.save(policy.state_dict(), output_dir / 'n1_final.pt')
    
    # Summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    for phase, m in all_metrics.items():
        print(f"Phase {phase}: Avg={m['avg_coverage_final']:.1f}%, Best={m['best_coverage']:.1f}%")
    
    # Save metrics
    with open(output_dir / 'training_metrics.json', 'w') as f:
        json.dump({
            phase: {
                'avg_coverage': m['avg_coverage_final'],
                'best_coverage': m['best_coverage'],
                'n_episodes': len(m['rewards'])
            }
            for phase, m in all_metrics.items()
        }, f, indent=2)
    
    print(f"\nCheckpoints saved to {output_dir}")


if __name__ == '__main__':
    main()
