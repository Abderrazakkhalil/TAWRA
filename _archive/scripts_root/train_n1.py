"""
TAWRA N1 Training - No Curriculum (Direct Phase C)
====================================================

Instead of curriculum learning (A→B→C), this script starts directly
with all 9 action dimensions (translation + scale + rotation).

This avoids the phase transition collapse problem.

Usage:
    python scripts/train_n1_direct.py --data_dir D:/TAWRA_Dataset_V2 --timesteps 30000
"""

import sys
import os
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import traceback

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from PIL import Image


# =============================================================================
# HYPERPARAMETERS - Config 7 (best from search)
# =============================================================================

@dataclass
class HyperParams:
    """Config 7 hyperparameters - Stabilized."""
    # Network
    feature_dim: int = 256
    hidden_dim: int = 128
    
    # PPO - Reduced LR for stability
    lr: float = 1e-4  # Reduced from 3e-4
    lr_min: float = 1e-5  # Minimum LR
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    n_epochs: int = 4
    batch_size: int = 64
    
    # Action scales - CRITICAL for stability
    action_scale_translation: float = 0.05
    action_scale_scale: float = 0.02
    action_scale_rotation: float = 0.02
    log_std_init: float = -3.0  # Low exploration for stability
    
    # Environment
    max_steps: int = 50
    
    # Reward
    coverage_bonus: float = 1.0
    lambda_safety: float = 2.0
    
    # Training
    n_steps_per_update: int = 256
    
    # Stability - Early stopping
    patience: int = 10  # Episodes without improvement before LR decay
    lr_decay_factor: float = 0.5  # LR multiplier on plateau
    restore_best_threshold: float = 0.2  # Restore if coverage drops this much


# =============================================================================
# POLICY - Start with all 9 dimensions
# =============================================================================

class N1Policy(nn.Module):
    def __init__(self, hp: HyperParams, action_dim: int = 9):
        super().__init__()
        self.hp = hp
        self.action_dim = action_dim
        
        # Silhouette encoder (4 conv layers like hyperparam_search.py)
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
            nn.Linear(256 * 4, hp.feature_dim),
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
        
        # Actor - all 9 dimensions
        self.actor_mean = nn.Linear(hp.hidden_dim, action_dim)
        self.actor_log_std = nn.Parameter(
            torch.tensor([hp.log_std_init] * action_dim)
        )
        
        # Critic
        self.critic = nn.Linear(hp.hidden_dim, 1)
        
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
    
    def get_action_scales(self) -> torch.Tensor:
        return torch.tensor([
            self.hp.action_scale_translation,
            self.hp.action_scale_translation,
            self.hp.action_scale_translation,
            self.hp.action_scale_scale,
            self.hp.action_scale_scale,
            self.hp.action_scale_scale,
            self.hp.action_scale_rotation,
            self.hp.action_scale_rotation,
            self.hp.action_scale_rotation,
        ][:self.action_dim])
    
    def forward(self, silhouettes: torch.Tensor, obb_params: torch.Tensor):
        batch_size = silhouettes.shape[0]
        conv_out = self.conv(silhouettes)
        conv_out = conv_out.view(batch_size, -1)
        sil_features = self.sil_fc(conv_out)
        
        obb_features = self.obb_encoder(obb_params)
        combined = torch.cat([sil_features, obb_features], dim=-1)
        features = self.backbone(combined)
        
        mean = self.actor_mean(features)
        log_std = self.actor_log_std
        std = torch.exp(log_std)
        value = self.critic(features)
        
        return mean, std, value
    
    def get_action(self, silhouettes: torch.Tensor, obb_params: torch.Tensor):
        mean, std, value = self.forward(silhouettes, obb_params)
        
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        
        scales = self.get_action_scales().to(action.device)
        action = torch.tanh(action) * scales
        
        return action, log_prob, value.squeeze(-1)
    
    def evaluate_actions(self, silhouettes, obb_params, actions):
        mean, std, value = self.forward(silhouettes, obb_params)
        
        scales = self.get_action_scales().to(actions.device)
        normalized = (actions / (scales + 1e-8)).clamp(-0.999, 0.999)
        action_unbounded = 0.5 * torch.log((1 + normalized) / (1 - normalized + 1e-8))
        
        dist = Normal(mean, std)
        log_prob = dist.log_prob(action_unbounded).sum(-1)
        entropy = dist.entropy().sum(-1)
        
        return log_prob, entropy, value.squeeze(-1)


# =============================================================================
# TRAINER
# =============================================================================

class PPOTrainer:
    def __init__(self, policy: N1Policy, hp: HyperParams, device: str):
        self.policy = policy
        self.hp = hp
        self.device = device
        self.optimizer = optim.Adam(policy.parameters(), lr=hp.lr)
        
        # Learning rate scheduler
        self.current_lr = hp.lr
        
        # Best model tracking
        self.best_coverage = 0.0
        self.best_state_dict = None
        self.episodes_without_improvement = 0
    
    def update_best(self, coverage: float):
        """Track best model and handle plateau detection."""
        improved = False
        
        if coverage > self.best_coverage:
            self.best_coverage = coverage
            self.best_state_dict = {k: v.cpu().clone() for k, v in self.policy.state_dict().items()}
            self.episodes_without_improvement = 0
            improved = True
        else:
            self.episodes_without_improvement += 1
        
        # Decay LR if no improvement for patience episodes
        if self.episodes_without_improvement >= self.hp.patience:
            self.decay_lr()
            self.episodes_without_improvement = 0
        
        return improved
    
    def decay_lr(self):
        """Reduce learning rate."""
        new_lr = max(self.current_lr * self.hp.lr_decay_factor, self.hp.lr_min)
        if new_lr < self.current_lr:
            self.current_lr = new_lr
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = new_lr
            print(f"  [LR Decay] New LR: {new_lr:.2e}")
    
    def restore_best(self):
        """Restore best model weights."""
        if self.best_state_dict is not None:
            self.policy.load_state_dict({k: v.to(self.device) for k, v in self.best_state_dict.items()})
            print(f"  [Restored] Best model (coverage: {self.best_coverage:.1%})")
            return True
        return False
    
    def check_degradation(self, current_coverage: float):
        """Check if model has degraded significantly."""
        if self.best_coverage > 0.5:  # Only check after some training
            drop = self.best_coverage - current_coverage
            if drop > self.hp.restore_best_threshold:
                return True
        return False
    
    def compute_gae(self, rewards, values, dones, next_value):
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
# ENVIRONMENT - Full 9D from start
# =============================================================================

class N1Env:
    def __init__(self, hp: HyperParams, action_dim: int = 9, resolution: int = 64):
        self.hp = hp
        self.resolution = resolution
        self.max_steps = hp.max_steps
        self.action_dim = action_dim
        
        self.silhouettes = None
        self.voxels = None
        self.center = None
        self.extents = None
        self.rotation = None
        self.current_step = 0
    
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
    
    def reset(self):
        self.current_step = 0
        self._compute_initial_obb()
        return self._get_obs(), {}
    
    def _get_obs(self):
        obb_params = np.concatenate([self.center, self.extents, self.rotation])
        return {'silhouettes': self.silhouettes, 'obb_params': obb_params}
    
    def step(self, action: np.ndarray):
        self.current_step += 1
        
        # Apply all action dimensions
        if len(action) >= 3:
            self.center = np.clip(self.center + action[:3], 0.05, 0.95)
        
        if len(action) >= 6:
            self.extents = np.clip(self.extents + action[3:6], 0.05, 0.5)
        
        if len(action) >= 9:
            self.rotation = np.clip(self.rotation + action[6:9], -np.pi/4, np.pi/4)
        
        reward, metrics = self._compute_reward()
        done = self.current_step >= self.max_steps
        
        return self._get_obs(), reward, done, False, metrics
    
    def _compute_reward(self):
        coverage_scores = []
        p_out_scores = []
        
        # Convention EXACTE du dataset (voir prepare_dataset_abc.py)
        # (axis_to_project, flip_h, flip_v, ax1, ax2) 
        # ax1, ax2 = axes restants après projection qui définissent le rectangle 2D
        view_projections = [
            (2, False, False, 0, 1),  # front:  proj axis=2, affiche (x,y)
            (2, True, False, 0, 1),   # back:   proj axis=2, flip H
            (0, False, False, 1, 2),  # left:   proj axis=0, affiche (y,z)
            (0, True, False, 1, 2),   # right:  proj axis=0, flip H
            (1, False, False, 0, 2),  # top:    proj axis=1, affiche (x,z)
            (1, False, True, 0, 2),   # bottom: proj axis=1, flip V
        ]
        
        for v, (proj_axis, flip_h, flip_v, ax1, ax2) in enumerate(view_projections):
            gt_sil = self.silhouettes[v]
            
            # Calculer les coordonnées 2D de la boîte projetée
            c1, c2 = self.center[ax1], self.center[ax2]
            e1, e2 = self.extents[ax1], self.extents[ax2]
            
            # Bornes en coordonnées normalisées [0, 1]
            r1_min, r1_max = c1 - e1, c1 + e1
            r2_min, r2_max = c2 - e2, c2 + e2
            
            # Appliquer les flips selon la convention du dataset
            if flip_h:
                r2_min, r2_max = 1 - r2_max, 1 - r2_min
            if flip_v:
                r1_min, r1_max = 1 - r1_max, 1 - r1_min
            
            # Convertir en pixels (row = ax1, col = ax2)
            row1 = int(r1_min * self.resolution)
            row2 = int(r1_max * self.resolution)
            col1 = int(r2_min * self.resolution)
            col2 = int(r2_max * self.resolution)
            
            row1, row2 = max(0, row1), min(self.resolution, row2)
            col1, col2 = max(0, col1), min(self.resolution, col2)
            
            if row2 <= row1 or col2 <= col1:
                coverage_scores.append(0.0)
                p_out_scores.append(1.0)
                continue
            
            proj_sil = np.zeros_like(gt_sil)
            proj_sil[row1:row2, col1:col2] = 1.0
            
            gt_area = (gt_sil > 0.5).sum()
            if gt_area > 0:
                intersection = ((gt_sil > 0.5) & (proj_sil > 0.5)).sum()
                coverage = intersection / gt_area
            else:
                coverage = 0.0
            
            obb_area = (proj_sil > 0.5).sum()
            if obb_area > 0:
                outside = ((proj_sil > 0.5) & (gt_sil <= 0.5)).sum()
                p_out = outside / obb_area
            else:
                p_out = 1.0
            
            coverage_scores.append(coverage)
            p_out_scores.append(p_out)
        
        coverage = np.mean(coverage_scores)
        p_out = np.mean(p_out_scores)
        
        reward = self.hp.coverage_bonus * coverage - self.hp.lambda_safety * (p_out ** 2)
        reward = reward * 100
        
        return reward, {'coverage': coverage, 'p_out': p_out, 'reward': reward}


# =============================================================================
# ASSET LOADER
# =============================================================================

class AssetLoader:
    def __init__(self, data_dir: str, max_assets: int = 500):
        self.data_dir = Path(data_dir)
        self.assets = self._find_assets()[:max_assets]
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
# TRAINING
# =============================================================================

def train(
    hp: HyperParams,
    data_dir: str,
    n_timesteps: int,
    device: str,
    output_dir: str,
    action_dim: int = 9  # Full action space from start
):
    """Train without curriculum - all dimensions from start."""
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Components
    loader = AssetLoader(data_dir, max_assets=200)
    env = N1Env(hp, action_dim=action_dim)
    policy = N1Policy(hp, action_dim=action_dim).to(device)
    trainer = PPOTrainer(policy, hp, device)
    
    print(f"\n{'='*70}")
    print(f"Training with {action_dim}D action space (no curriculum)")
    print(f"{'='*70}")
    
    metrics = {
        'rewards': [],
        'coverage': [],
        'best_coverage': 0.0
    }
    
    total_steps = 0
    n_episodes = 0
    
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
        
        for step in range(hp.n_steps_per_update):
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
                n_episodes += 1
                ep_coverage = info.get('coverage', 0)
                metrics['rewards'].append(episode_reward)
                metrics['coverage'].append(ep_coverage)
                
                # Track best model and handle LR decay
                improved = trainer.update_best(ep_coverage)
                if improved:
                    metrics['best_coverage'] = trainer.best_coverage
                
                # Check for catastrophic degradation
                recent_cov = np.mean(metrics['coverage'][-5:]) if len(metrics['coverage']) >= 5 else ep_coverage
                if trainer.check_degradation(recent_cov):
                    print(f"\n  [WARNING] Coverage dropped to {recent_cov:.1%} (best: {trainer.best_coverage:.1%})")
                    trainer.restore_best()
                    trainer.decay_lr()
                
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
        
        update_info = trainer.update(buffer)
        
        # Progress
        if total_steps % 512 == 0:
            recent_cov = np.mean(metrics['coverage'][-5:]) if metrics['coverage'] else 0
            print(f"Step {total_steps:6d} | Eps: {n_episodes:4d} | "
                  f"Cov: {recent_cov:.1%} | Best: {metrics['best_coverage']:.1%} | "
                  f"Loss: {update_info['loss']:.1f}")
        
        # Save checkpoint periodically
        if total_steps % 5000 == 0:
            checkpoint_path = output_path / f'n1_step_{total_steps}.pt'
            torch.save({
                'policy_state_dict': policy.state_dict(),
                'step': total_steps,
                'best_coverage': metrics['best_coverage']
            }, checkpoint_path)
    
    # Final summary
    avg_coverage = np.mean(metrics['coverage'][-50:]) if len(metrics['coverage']) >= 50 else np.mean(metrics['coverage'])
    
    print(f"\n{'='*70}")
    print(f"TRAINING COMPLETE")
    print(f"{'='*70}")
    print(f"Total steps: {total_steps}")
    print(f"Total episodes: {n_episodes}")
    print(f"Average coverage (last 50): {avg_coverage:.1%}")
    print(f"Best coverage: {trainer.best_coverage:.1%}")
    print(f"Final LR: {trainer.current_lr:.2e}")
    print(f"{'='*70}")
    
    # Restore best model before saving
    if trainer.best_state_dict is not None:
        trainer.restore_best()
        print("Saving BEST model (not final)")
    
    # Save final checkpoint (with best weights)
    final_path = output_path / 'n1_final.pt'
    torch.save({
        'policy_state_dict': policy.state_dict(),
        'avg_coverage': avg_coverage,
        'best_coverage': trainer.best_coverage
    }, final_path)
    print(f"Saved: {final_path}")
    
    return metrics


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='N1 Direct Training (no curriculum)')
    # Default: local data folder, can override with D:/TAWRA_Dataset_V2
    parser.add_argument('--data_dir', type=str, default='data/processed')
    parser.add_argument('--output_dir', type=str, default='outputs/n1_direct')
    parser.add_argument('--timesteps', type=int, default=30000)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--action_dim', type=int, default=9, choices=[3, 6, 9],
                       help='Action dimensions: 3=trans only, 6=trans+scale, 9=all')
    args = parser.parse_args()
    
    print("="*70)
    print("TAWRA N1 Training - Direct (No Curriculum)")
    print("="*70)
    print(f"Device: {args.device}")
    print(f"Data: {args.data_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Timesteps: {args.timesteps}")
    print(f"Action dimensions: {args.action_dim}")
    print("="*70)
    
    hp = HyperParams()
    print(f"\nConfig 7 hyperparams:")
    print(f"  lr: {hp.lr}")
    print(f"  trans_scale: {hp.action_scale_translation}")
    print(f"  scale_scale: {hp.action_scale_scale}")
    print(f"  log_std_init: {hp.log_std_init}")
    
    train(
        hp=hp,
        data_dir=args.data_dir,
        n_timesteps=args.timesteps,
        device=args.device,
        output_dir=args.output_dir,
        action_dim=args.action_dim
    )


if __name__ == '__main__':
    main()
