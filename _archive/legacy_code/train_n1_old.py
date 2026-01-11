"""
TAWRA Step 2: Train N1 (Smart Packer) with Curriculum Learning
================================================================

Training script for N1 OBB prediction with 3-phase curriculum:
    Phase A: Translation only (cx, cy, cz)
    Phase B: Translation + Scale (w, h, d)
    Phase C: Full optimization (+ rotation θ)

This staged approach stabilizes learning by reducing the search space
at each phase.

Usage:
    python scripts/step2_train_n1.py --config configs/n1_config.yaml
    python scripts/step2_train_n1.py --phase A --timesteps 10000  # Quick test

Author: TAWRA Team
Date: December 2025
"""

import sys
import os
import argparse
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import json

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

# Import TAWRA modules
from core.envs.n1_smart_packer import N1SmartPackerEnv, N1VecEnvWrapper, CURRICULUM_PHASES
from core.rewards import N1RewardConfig


# =============================================================================
# NEURAL NETWORK ARCHITECTURE
# =============================================================================

class SilhouetteEncoder(nn.Module):
    """
    CNN encoder for 6-view silhouettes.
    
    Input: (B, 6, H, W)
    Output: (B, feature_dim)
    """
    
    def __init__(
        self,
        input_channels: int = 6,
        feature_dim: int = 256
    ):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2))
        )
        
        self.fc = nn.Sequential(
            nn.Linear(256 * 2 * 2, feature_dim),
            nn.ReLU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv(x)
        features = features.view(features.size(0), -1)
        return self.fc(features)


class N1Policy(nn.Module):
    """
    Actor-Critic policy for N1 Smart Packer.
    
    Supports curriculum learning by adjusting action dimension.
    """
    
    def __init__(
        self,
        silhouette_size: int = 64,
        feature_dim: int = 256,
        hidden_dim: int = 128,
        max_action_dim: int = 9  # cx,cy,cz + w,h,d + rx,ry,rz
    ):
        super().__init__()
        
        # Silhouette encoder
        self.encoder = SilhouetteEncoder(
            input_channels=6,
            feature_dim=feature_dim
        )
        
        # OBB params encoder
        self.obb_encoder = nn.Sequential(
            nn.Linear(9, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU()
        )
        
        # Combined features
        combined_dim = feature_dim + 64
        
        # Shared backbone
        self.backbone = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Actor head (outputs mean and log_std for Gaussian policy)
        self.actor_mean = nn.Linear(hidden_dim, max_action_dim)
        # Initialize log_std to give std ≈ 0.05 (actions in [-0.1, 0.1])
        # log(0.05) ≈ -3.0
        self.actor_log_std = nn.Parameter(torch.full((max_action_dim,), -3.0))
        
        # Critic head
        self.critic = nn.Linear(hidden_dim, 1)
        
        # Current action dimension (updated by curriculum)
        self.current_action_dim = 3  # Start with translation only
    
    def set_action_dim(self, dim: int):
        """Set current action dimension for curriculum learning."""
        self.current_action_dim = dim
    
    def forward(
        self,
        silhouettes: torch.Tensor,
        obb_params: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            silhouettes: (B, 6, H, W)
            obb_params: (B, 9)
        
        Returns:
            action_mean: (B, action_dim)
            action_log_std: (action_dim,)
            value: (B, 1)
        """
        # Encode observations
        sil_features = self.encoder(silhouettes)
        obb_features = self.obb_encoder(obb_params)
        
        # Combine
        combined = torch.cat([sil_features, obb_features], dim=1)
        
        # Backbone
        features = self.backbone(combined)
        
        # Actor output (only use current_action_dim)
        action_mean = self.actor_mean(features)[:, :self.current_action_dim]
        action_log_std = self.actor_log_std[:self.current_action_dim]
        
        # Critic output
        value = self.critic(features)
        
        return action_mean, action_log_std, value
    
    def get_action(
        self,
        silhouettes: torch.Tensor,
        obb_params: torch.Tensor,
        deterministic: bool = False,
        action_scale: float = 0.1  # Match environment's action_space bounds
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample action from policy.
        
        Returns:
            action: Sampled action, clamped to [-action_scale, action_scale]
            log_prob: Log probability of action
            value: Value estimate
        """
        action_mean, action_log_std, value = self(silhouettes, obb_params)
        
        if deterministic:
            action = action_mean
            log_prob = torch.zeros(action_mean.size(0), device=action_mean.device)
        else:
            std = torch.exp(action_log_std)
            dist = Normal(action_mean, std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
        
        # CRITICAL: Clamp actions to valid range
        # The environment expects actions in [-0.1, 0.1]
        action = torch.clamp(action, -action_scale, action_scale)
        
        return action, log_prob, value
    
    def evaluate_actions(
        self,
        silhouettes: torch.Tensor,
        obb_params: torch.Tensor,
        actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions for PPO update.
        
        Returns:
            log_prob: Log probability of actions
            entropy: Policy entropy
            value: Value estimates
        """
        action_mean, action_log_std, value = self(silhouettes, obb_params)
        
        std = torch.exp(action_log_std)
        dist = Normal(action_mean, std)
        
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        
        return log_prob, entropy, value


# =============================================================================
# PPO TRAINER
# =============================================================================

class PPOTrainer:
    """
    PPO trainer for N1 Smart Packer.
    """
    
    def __init__(
        self,
        policy: N1Policy,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        n_epochs: int = 4,
        batch_size: int = 64,
        device: str = 'cpu'
    ):
        self.policy = policy
        self.device = torch.device(device)
        self.policy.to(self.device)
        
        self.optimizer = optim.Adam(policy.parameters(), lr=lr)
        
        # PPO hyperparameters
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.batch_size = batch_size
    
    def compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        next_value: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute GAE advantages and returns."""
        n_steps = len(rewards)
        advantages = np.zeros(n_steps)
        returns = np.zeros(n_steps)
        
        last_gae = 0
        last_value = next_value
        
        for t in reversed(range(n_steps)):
            if dones[t]:
                delta = rewards[t] - values[t]
                last_gae = delta
            else:
                delta = rewards[t] + self.gamma * last_value - values[t]
                last_gae = delta + self.gamma * self.gae_lambda * last_gae
            
            advantages[t] = last_gae
            returns[t] = advantages[t] + values[t]
            last_value = values[t]
        
        return advantages, returns
    
    def update(
        self,
        rollout_buffer: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        Perform PPO update.
        
        Args:
            rollout_buffer: Dict with collected experience
        
        Returns:
            metrics: Training metrics
        """
        # Convert to tensors
        silhouettes = torch.from_numpy(rollout_buffer['silhouettes']).float().to(self.device)
        obb_params = torch.from_numpy(rollout_buffer['obb_params']).float().to(self.device)
        actions = torch.from_numpy(rollout_buffer['actions']).float().to(self.device)
        old_log_probs = torch.from_numpy(rollout_buffer['log_probs']).float().to(self.device)
        advantages = torch.from_numpy(rollout_buffer['advantages']).float().to(self.device)
        returns = torch.from_numpy(rollout_buffer['returns']).float().to(self.device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Training metrics
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        n_updates = 0
        
        # PPO epochs
        n_samples = len(silhouettes)
        indices = np.arange(n_samples)
        
        for epoch in range(self.n_epochs):
            np.random.shuffle(indices)
            
            for start in range(0, n_samples, self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]
                
                # Get batch
                batch_sil = silhouettes[batch_indices]
                batch_obb = obb_params[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Evaluate actions
                log_probs, entropy, values = self.policy.evaluate_actions(
                    batch_sil, batch_obb, batch_actions
                )
                
                # Policy loss (PPO clipped objective)
                ratio = torch.exp(log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = nn.functional.mse_loss(values.squeeze(), batch_returns)
                
                # Entropy bonus
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = (
                    policy_loss +
                    self.value_coef * value_loss +
                    self.entropy_coef * entropy_loss
                )
                
                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                # Track metrics
                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.mean().item()
                n_updates += 1
        
        return {
            'loss': total_loss / n_updates,
            'policy_loss': total_policy_loss / n_updates,
            'value_loss': total_value_loss / n_updates,
            'entropy': total_entropy / n_updates
        }


# =============================================================================
# DATA LOADING
# =============================================================================

class AssetLoader:
    """Load training assets from data/rl_assets/"""
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.asset_paths = self._find_assets()
        self.current_idx = 0
    
    def _find_assets(self) -> List[Path]:
        """Find all asset directories."""
        if not self.data_dir.exists():
            print(f"Warning: Data directory not found: {self.data_dir}")
            return []
        
        assets = [p for p in self.data_dir.iterdir() if p.is_dir()]
        assets = sorted(assets)
        print(f"Found {len(assets)} assets in {self.data_dir}")
        return assets
    
    def load_batch(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load a batch of assets.
        
        Returns:
            silhouettes: (B, 6, 64, 64)
            voxels: (B, 64, 64, 64)
        """
        if not self.asset_paths:
            # Return synthetic data if no assets
            return self._generate_synthetic_batch(batch_size)
        
        silhouettes_list = []
        voxels_list = []
        
        for _ in range(batch_size):
            asset_path = self.asset_paths[self.current_idx % len(self.asset_paths)]
            self.current_idx += 1
            
            sil, vox = self._load_single_asset(asset_path)
            silhouettes_list.append(sil)
            voxels_list.append(vox)
        
        return np.stack(silhouettes_list), np.stack(voxels_list)
    
    def _load_single_asset(self, path: Path) -> Tuple[np.ndarray, np.ndarray]:
        """Load a single asset."""
        # Load from rl_data.npz (primary format)
        npz_path = path / 'rl_data.npz'
        if npz_path.exists():
            data = np.load(npz_path)
            # Try different key names
            if 'voxel_grid' in data:
                voxels = data['voxel_grid'].astype(np.float32)
            elif 'voxels' in data:
                voxels = data['voxels'].astype(np.float32)
            else:
                voxels = np.zeros((64, 64, 64), dtype=np.float32)
        else:
            # Fallback to voxel_64.npy
            voxel_path = path / 'voxel_64.npy'
            if voxel_path.exists():
                voxels = np.load(voxel_path).astype(np.float32)
            else:
                voxels = np.zeros((64, 64, 64), dtype=np.float32)
        
        # Load silhouettes
        sil_dir = path / 'silhouettes'
        silhouettes = np.zeros((6, 64, 64), dtype=np.float32)
        
        if sil_dir.exists():
            from PIL import Image
            # Named format: front, back, left, right, top, bottom
            view_names = ['front', 'back', 'left', 'right', 'top', 'bottom']
            
            for i, name in enumerate(view_names):
                # Try named format first
                sil_path = sil_dir / f'{name}.png'
                if not sil_path.exists():
                    # Fallback to indexed format
                    sil_path = sil_dir / f'view_{i}.png'
                
                if sil_path.exists():
                    img = Image.open(sil_path).convert('L').resize((64, 64))
                    # Our silhouettes: WHITE = object, BLACK = background
                    # No inversion needed
                    silhouettes[i] = np.array(img) / 255.0
        
        return silhouettes, voxels
    
    def _generate_synthetic_batch(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """Generate synthetic training data."""
        silhouettes = np.zeros((batch_size, 6, 64, 64), dtype=np.float32)
        voxels = np.zeros((batch_size, 64, 64, 64), dtype=np.float32)
        
        for b in range(batch_size):
            # Random box parameters
            cx, cy, cz = np.random.randint(20, 44, 3)
            w, h, d = np.random.randint(8, 20, 3)
            
            x1, x2 = max(0, cx - w), min(64, cx + w)
            y1, y2 = max(0, cy - h), min(64, cy + h)
            z1, z2 = max(0, cz - d), min(64, cz + d)
            
            # Voxels
            voxels[b, x1:x2, y1:y2, z1:z2] = 1.0
            
            # Silhouettes (simplified)
            silhouettes[b, :, y1:y2, x1:x2] = 1.0
        
        return silhouettes, voxels


# =============================================================================
# TRAINING LOOP
# =============================================================================

def train_phase(
    policy: N1Policy,
    trainer: PPOTrainer,
    env: N1SmartPackerEnv,
    loader: AssetLoader,
    phase: str,
    n_timesteps: int,
    n_steps_per_update: int = 256,
    device: str = 'cpu',
    log_interval: int = 10
) -> Dict[str, List[float]]:
    """
    Train for one curriculum phase.
    
    Args:
        policy: N1 policy network
        trainer: PPO trainer
        env: N1 environment
        loader: Asset loader
        phase: Curriculum phase ('A', 'B', or 'C')
        n_timesteps: Total timesteps for this phase
        n_steps_per_update: Steps between PPO updates
    
    Returns:
        metrics: Training metrics history
    """
    phase_config = CURRICULUM_PHASES[phase]
    
    print(f"\n{'='*60}")
    print(f"Training Phase {phase}: {phase_config.name}")
    print(f"{'='*60}")
    
    # Configure environment and policy for this phase
    env.set_curriculum_phase(phase)
    policy.set_action_dim(env.action_dim)
    
    metrics_history = {
        'rewards': [],
        'coverage': [],
        'p_out': [],
        'loss': []
    }
    
    total_steps = 0
    n_episodes = 0
    
    while total_steps < n_timesteps:
        # Load new asset
        silhouettes, voxels = loader.load_batch(1)
        env.load_asset(silhouettes[0], voxels[0])
        
        # Reset environment
        obs, _ = env.reset()
        
        # Collect rollout
        rollout = {
            'silhouettes': [],
            'obb_params': [],
            'actions': [],
            'log_probs': [],
            'rewards': [],
            'values': [],
            'dones': []
        }
        
        episode_reward = 0
        
        for step in range(n_steps_per_update):
            # Convert observation to tensors
            sil_tensor = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device)
            obb_tensor = torch.from_numpy(obs['obb_params']).float().unsqueeze(0).to(device)
            
            # Get action
            with torch.no_grad():
                action, log_prob, value = policy.get_action(sil_tensor, obb_tensor)
            
            action_np = action.cpu().numpy().squeeze()
            
            # Step environment
            next_obs, reward, terminated, truncated, info = env.step(action_np)
            done = terminated or truncated
            
            # Store transition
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
                # Log episode
                metrics_history['rewards'].append(episode_reward)
                metrics_history['coverage'].append(info.get('coverage', 0))
                metrics_history['p_out'].append(info.get('p_out', 1))
                n_episodes += 1
                
                # Reset
                silhouettes, voxels = loader.load_batch(1)
                env.load_asset(silhouettes[0], voxels[0])
                obs, _ = env.reset()
                episode_reward = 0
            else:
                obs = next_obs
        
        # Compute advantages
        with torch.no_grad():
            sil_tensor = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device)
            obb_tensor = torch.from_numpy(obs['obb_params']).float().unsqueeze(0).to(device)
            _, _, next_value = policy.get_action(sil_tensor, obb_tensor)
            next_value = next_value.item()
        
        advantages, returns = trainer.compute_gae(
            np.array(rollout['rewards']),
            np.array(rollout['values']),
            np.array(rollout['dones']),
            next_value
        )
        
        # Prepare buffer
        rollout_buffer = {
            'silhouettes': np.array(rollout['silhouettes']),
            'obb_params': np.array(rollout['obb_params']),
            'actions': np.array(rollout['actions']),
            'log_probs': np.array(rollout['log_probs']),
            'advantages': advantages,
            'returns': returns
        }
        
        # PPO update
        update_metrics = trainer.update(rollout_buffer)
        metrics_history['loss'].append(update_metrics['loss'])
        
        # Log progress
        if len(metrics_history['rewards']) >= log_interval and len(metrics_history['rewards']) % log_interval == 0:
            recent_rewards = metrics_history['rewards'][-log_interval:]
            recent_coverage = metrics_history['coverage'][-log_interval:]
            
            print(f"Step {total_steps:6d} | "
                  f"Episodes: {n_episodes:4d} | "
                  f"Reward: {np.mean(recent_rewards):+.3f} | "
                  f"Coverage: {np.mean(recent_coverage):.2%} | "
                  f"Loss: {update_metrics['loss']:.4f}")
        
        # Check phase advancement
        if len(metrics_history['coverage']) >= 20:
            recent_coverage = np.mean(metrics_history['coverage'][-20:])
            if recent_coverage >= phase_config.target_coverage:
                print(f"\n✓ Phase {phase} target reached! Coverage: {recent_coverage:.2%}")
                break
    
    return metrics_history


def train_n1(
    data_dir: str = 'data/rl_assets',
    output_dir: str = 'outputs/n1_training',
    timesteps_per_phase: Dict[str, int] = None,
    device: str = 'auto',
    seed: int = 42
):
    """
    Full N1 training with curriculum learning.
    
    Args:
        data_dir: Path to training assets
        output_dir: Path for outputs
        timesteps_per_phase: Timesteps for each phase
        device: 'cpu', 'cuda', or 'auto'
        seed: Random seed
    """
    # Setup
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"\n{'='*60}")
    print("TAWRA N1 Smart Packer Training")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Data: {data_dir}")
    print(f"Output: {output_dir}")
    
    # Set seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Default timesteps
    if timesteps_per_phase is None:
        timesteps_per_phase = {
            'A': 50000,   # Translation
            'B': 75000,   # + Scale
            'C': 100000   # + Rotation
        }
    
    # Initialize
    loader = AssetLoader(data_dir)
    env = N1SmartPackerEnv(silhouette_size=64, device=device)
    policy = N1Policy(silhouette_size=64)
    trainer = PPOTrainer(policy, device=device)
    
    # Training loop
    all_metrics = {}
    start_time = time.time()
    
    for phase in ['A', 'B', 'C']:
        phase_metrics = train_phase(
            policy=policy,
            trainer=trainer,
            env=env,
            loader=loader,
            phase=phase,
            n_timesteps=timesteps_per_phase[phase],
            device=device
        )
        
        all_metrics[phase] = phase_metrics
        
        # Save checkpoint
        checkpoint_path = output_path / f'n1_phase_{phase}.pt'
        torch.save({
            'phase': phase,
            'policy_state_dict': policy.state_dict(),
            'optimizer_state_dict': trainer.optimizer.state_dict(),
            'metrics': phase_metrics
        }, checkpoint_path)
        print(f"Saved checkpoint: {checkpoint_path}")
    
    # Final summary
    total_time = time.time() - start_time
    
    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"{'='*60}")
    print(f"Total time: {total_time/60:.1f} minutes")
    
    for phase in ['A', 'B', 'C']:
        if all_metrics[phase]['coverage']:
            final_coverage = np.mean(all_metrics[phase]['coverage'][-20:])
            print(f"Phase {phase} final coverage: {final_coverage:.2%}")
    
    # Save final model
    final_path = output_path / 'n1_final.pt'
    torch.save({
        'policy_state_dict': policy.state_dict(),
        'all_metrics': all_metrics
    }, final_path)
    print(f"\nFinal model saved: {final_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="TAWRA N1 Smart Packer Training with Curriculum Learning"
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default='data/rl_assets',
        help='Path to training assets'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='outputs/n1_training',
        help='Output directory for checkpoints'
    )
    parser.add_argument(
        '--phase',
        type=str,
        choices=['A', 'B', 'C', 'all'],
        default='all',
        help='Curriculum phase to train (or "all")'
    )
    parser.add_argument(
        '--timesteps',
        type=int,
        default=None,
        help='Total timesteps (overrides per-phase defaults)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['cpu', 'cuda', 'auto'],
        help='Device to use'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Quick debug run (1000 timesteps)'
    )
    
    args = parser.parse_args()
    
    # Determine timesteps
    if args.debug:
        timesteps_per_phase = {'A': 1000, 'B': 1000, 'C': 1000}
    elif args.timesteps:
        per_phase = args.timesteps // 3
        timesteps_per_phase = {'A': per_phase, 'B': per_phase, 'C': per_phase}
    else:
        timesteps_per_phase = None  # Use defaults
    
    # Train
    train_n1(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        timesteps_per_phase=timesteps_per_phase,
        device=args.device,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
