"""
TAWRA Step 2b: Improved N1 Training
====================================

Improvements over step2_train_n1.py:
1. Better reward shaping (progressive lambda_safety)
2. More timesteps for Phase C
3. Action scaling per phase
4. Better initialization from silhouettes

Usage:
    python scripts/step2b_train_n1_improved.py --timesteps 50000

Author: TAWRA Team
Date: December 2025
"""

import sys
import os
import argparse
import time
from pathlib import Path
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

from core.envs.n1_smart_packer import N1SmartPackerEnv, N1VecEnvWrapper, CURRICULUM_PHASES
from core.rewards import N1RewardConfig


# =============================================================================
# IMPROVED HYPERPARAMETERS PER PHASE
# =============================================================================

PHASE_HYPERPARAMS = {
    'A': {
        'timesteps': 15000,
        'lr': 3e-4,
        'lambda_safety': 5.0,      # Lower penalty at start
        'action_scale': 0.15,       # Larger steps for translation
        'max_steps': 30,
    },
    'B': {
        'timesteps': 15000,
        'lr': 2e-4,
        'lambda_safety': 7.0,
        'action_scale': 0.1,
        'max_steps': 40,
    },
    'C': {
        'timesteps': 20000,         # More time for rotation
        'lr': 1e-4,                 # Slower learning
        'lambda_safety': 10.0,
        'action_scale': 0.08,       # Smaller rotation steps
        'max_steps': 50,
    }
}


# =============================================================================
# NEURAL NETWORK (same architecture)
# =============================================================================

class SilhouetteEncoder(nn.Module):
    """CNN encoder for 6-view silhouettes."""
    
    def __init__(self, input_channels: int = 6, feature_dim: int = 256):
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
    """Actor-Critic policy for N1."""
    
    def __init__(
        self,
        silhouette_size: int = 64,
        feature_dim: int = 256,
        hidden_dim: int = 128,
        max_action_dim: int = 9
    ):
        super().__init__()
        
        self.encoder = SilhouetteEncoder(6, feature_dim)
        
        # OBB params embedding
        self.obb_embed = nn.Sequential(
            nn.Linear(9, 32),
            nn.ReLU()
        )
        
        # Combined features
        combined_dim = feature_dim + 32
        
        # Actor head (outputs mean and log_std)
        self.actor = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.actor_mean = nn.Linear(hidden_dim, max_action_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(max_action_dim))
        
        # Critic head
        self.critic = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.max_action_dim = max_action_dim
        self.current_action_dim = 3
    
    def set_action_dim(self, dim: int):
        self.current_action_dim = dim
    
    def forward(
        self,
        silhouettes: torch.Tensor,
        obb_params: torch.Tensor,
        action_scale: float = 0.1
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass."""
        sil_features = self.encoder(silhouettes)
        obb_features = self.obb_embed(obb_params)
        combined = torch.cat([sil_features, obb_features], dim=-1)
        
        # Actor
        actor_hidden = self.actor(combined)
        mean = self.actor_mean(actor_hidden)[:, :self.current_action_dim]
        mean = torch.tanh(mean) * action_scale  # Scale actions
        
        log_std = self.actor_log_std[:self.current_action_dim]
        std = torch.exp(log_std.clamp(-5, 2))
        
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        
        # Critic
        value = self.critic(combined).squeeze(-1)
        
        return action, log_prob, value
    
    def evaluate_actions(
        self,
        silhouettes: torch.Tensor,
        obb_params: torch.Tensor,
        actions: torch.Tensor,
        action_scale: float = 0.1
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate actions for PPO update."""
        sil_features = self.encoder(silhouettes)
        obb_features = self.obb_embed(obb_params)
        combined = torch.cat([sil_features, obb_features], dim=-1)
        
        actor_hidden = self.actor(combined)
        mean = self.actor_mean(actor_hidden)[:, :self.current_action_dim]
        mean = torch.tanh(mean) * action_scale
        
        log_std = self.actor_log_std[:self.current_action_dim]
        std = torch.exp(log_std.clamp(-5, 2))
        
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        
        value = self.critic(combined).squeeze(-1)
        
        return log_prob, entropy, value


# =============================================================================
# ASSET LOADER
# =============================================================================

class AssetLoader:
    """Load training assets."""
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.asset_paths = sorted([
            p for p in self.data_dir.iterdir() 
            if p.is_dir() and not p.name.startswith('.')
        ])
        self.current_idx = 0
        
    def __len__(self):
        return len(self.asset_paths)
    
    def load_batch(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """Load a batch of assets."""
        silhouettes_list = []
        voxels_list = []
        
        for _ in range(batch_size):
            sils, voxels = self._load_single_asset(self.asset_paths[self.current_idx])
            silhouettes_list.append(sils)
            if voxels is not None:
                voxels_list.append(voxels)
            self.current_idx = (self.current_idx + 1) % len(self.asset_paths)
        
        silhouettes = np.stack(silhouettes_list)
        voxels = np.stack(voxels_list) if voxels_list else None
        
        return silhouettes, voxels
    
    def _load_single_asset(self, asset_path: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Load single asset with silhouettes and voxels."""
        from PIL import Image
        
        # Load silhouettes
        sil_dir = asset_path / 'silhouettes'
        view_names = ['front', 'back', 'left', 'right', 'top', 'bottom']
        
        silhouettes = []
        for view in view_names:
            img_path = sil_dir / f'{view}.png'
            if img_path.exists():
                img = Image.open(img_path).convert('L')
                img = img.resize((64, 64), Image.LANCZOS)
                # INVERT: black object on white bg -> white object on black bg
                arr = 1.0 - (np.array(img) / 255.0)
                silhouettes.append(arr)
            else:
                silhouettes.append(np.zeros((64, 64)))
        
        silhouettes = np.stack(silhouettes).astype(np.float32)
        
        # Load voxels
        voxels = None
        npz_path = asset_path / 'rl_data.npz'
        if npz_path.exists():
            data = np.load(npz_path)
            if 'voxel_grid' in data:
                voxels = data['voxel_grid']
            elif 'voxels' in data:
                voxels = data['voxels']
        
        return silhouettes, voxels


# =============================================================================
# PPO TRAINER
# =============================================================================

class PPOTrainer:
    """PPO trainer with phase-specific hyperparameters."""
    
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
        
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        
        self.action_scale = 0.1
    
    def set_learning_rate(self, lr: float):
        """Update learning rate."""
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
    
    def set_action_scale(self, scale: float):
        """Set action scaling."""
        self.action_scale = scale
    
    def compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        next_value: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute GAE advantages."""
        n_steps = len(rewards)
        advantages = np.zeros(n_steps)
        returns = np.zeros(n_steps)
        
        gae = 0
        for t in reversed(range(n_steps)):
            if t == n_steps - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_val * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]
        
        return advantages, returns
    
    def update(
        self,
        obs_silhouettes: np.ndarray,
        obs_obb: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        returns: np.ndarray,
        advantages: np.ndarray
    ) -> float:
        """PPO update."""
        # Convert to tensors
        obs_sil = torch.FloatTensor(obs_silhouettes).to(self.device)
        obs_obb_t = torch.FloatTensor(obs_obb).to(self.device)
        actions_t = torch.FloatTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(log_probs).to(self.device)
        returns_t = torch.FloatTensor(returns).to(self.device)
        advantages_t = torch.FloatTensor(advantages).to(self.device)
        
        # Normalize advantages
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)
        
        n_samples = len(obs_silhouettes)
        total_loss = 0
        
        for _ in range(self.n_epochs):
            indices = np.random.permutation(n_samples)
            
            for start in range(0, n_samples, self.batch_size):
                end = start + self.batch_size
                idx = indices[start:end]
                
                new_log_probs, entropy, values = self.policy.evaluate_actions(
                    obs_sil[idx], obs_obb_t[idx], actions_t[idx], self.action_scale
                )
                
                # Ratio
                ratio = torch.exp(new_log_probs - old_log_probs[idx])
                
                # Clipped objective
                surr1 = ratio * advantages_t[idx]
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages_t[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = F.mse_loss(values, returns_t[idx])
                
                # Entropy bonus
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                total_loss += loss.item()
        
        return total_loss / (self.n_epochs * (n_samples // self.batch_size + 1))


# Missing import
import torch.nn.functional as F


# =============================================================================
# TRAINING LOOP
# =============================================================================

def train_phase(
    phase: str,
    env: N1SmartPackerEnv,
    policy: N1Policy,
    trainer: PPOTrainer,
    asset_loader: AssetLoader,
    device: str,
    output_dir: Path,
    total_timesteps: int = 10000
):
    """Train a single curriculum phase."""
    
    # Phase-specific setup
    hp = PHASE_HYPERPARAMS[phase]
    trainer.set_learning_rate(hp['lr'])
    trainer.set_action_scale(hp['action_scale'])
    
    env.set_curriculum_phase(phase)
    env.max_steps = hp['max_steps']
    policy.set_action_dim(env.action_dim)
    
    # Update reward config
    env.reward_config.lambda_safety = hp['lambda_safety']
    
    print(f"Phase {phase} config: LR={hp['lr']}, λ_safety={hp['lambda_safety']}, action_scale={hp['action_scale']}")
    
    # Training
    timesteps = 0
    episode = 0
    rollout_size = 512  # Larger rollouts for stability
    
    # Buffers
    all_obs_sil = []
    all_obs_obb = []
    all_actions = []
    all_log_probs = []
    all_rewards = []
    all_dones = []
    all_values = []
    
    best_coverage = 0
    recent_coverages = []
    
    while timesteps < total_timesteps:
        # Load new asset
        silhouettes, voxels = asset_loader.load_batch(1)
        env.load_asset(silhouettes[0], voxels[0] if voxels is not None else None)
        
        obs, info = env.reset()
        episode_reward = 0
        episode_coverage = 0
        
        for step in range(env.max_steps):
            # Get action
            sil_t = torch.FloatTensor(obs['silhouettes']).unsqueeze(0).to(device)
            obb_t = torch.FloatTensor(obs['obb_params']).unsqueeze(0).to(device)
            
            with torch.no_grad():
                action, log_prob, value = policy(sil_t, obb_t, trainer.action_scale)
            
            action_np = action.cpu().numpy()[0]
            
            # Step environment
            next_obs, reward, terminated, truncated, info = env.step(action_np)
            done = terminated or truncated
            
            # Store experience
            all_obs_sil.append(obs['silhouettes'])
            all_obs_obb.append(obs['obb_params'])
            all_actions.append(action_np)
            all_log_probs.append(log_prob.item())
            all_rewards.append(reward)
            all_dones.append(float(done))
            all_values.append(value.item())
            
            episode_reward += reward
            episode_coverage = max(episode_coverage, info.get('coverage', 0))
            
            timesteps += 1
            obs = next_obs
            
            if done:
                break
        
        episode += 1
        recent_coverages.append(episode_coverage)
        if len(recent_coverages) > 30:
            recent_coverages.pop(0)
        
        best_coverage = max(best_coverage, episode_coverage)
        
        # PPO Update when buffer is full
        if len(all_rewards) >= rollout_size:
            # Compute GAE
            with torch.no_grad():
                sil_t = torch.FloatTensor(obs['silhouettes']).unsqueeze(0).to(device)
                obb_t = torch.FloatTensor(obs['obb_params']).unsqueeze(0).to(device)
                _, _, next_value = policy(sil_t, obb_t, trainer.action_scale)
                next_value = next_value.item()
            
            advantages, returns = trainer.compute_gae(
                np.array(all_rewards),
                np.array(all_values),
                np.array(all_dones),
                next_value
            )
            
            # Update
            loss = trainer.update(
                np.stack(all_obs_sil),
                np.stack(all_obs_obb),
                np.stack(all_actions),
                np.array(all_log_probs),
                returns,
                advantages
            )
            
            avg_coverage = np.mean(recent_coverages) * 100
            print(f"Step {timesteps:6d} | Ep {episode:4d} | "
                  f"R: {episode_reward:8.2f} | Cov: {avg_coverage:5.1f}% | "
                  f"Best: {best_coverage*100:.1f}% | Loss: {loss:.4f}")
            
            # Clear buffers
            all_obs_sil.clear()
            all_obs_obb.clear()
            all_actions.clear()
            all_log_probs.clear()
            all_rewards.clear()
            all_dones.clear()
            all_values.clear()
    
    # Save checkpoint
    ckpt_path = output_dir / f'n1_phase_{phase}.pt'
    torch.save({
        'policy_state_dict': policy.state_dict(),
        'optimizer_state_dict': trainer.optimizer.state_dict(),
        'phase': phase,
        'best_coverage': best_coverage
    }, ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}")
    
    return best_coverage


def main():
    parser = argparse.ArgumentParser(description='Improved N1 Training')
    parser.add_argument('--timesteps', type=int, default=50000, help='Total timesteps')
    parser.add_argument('--data', type=str, default='data/rl_assets', help='Data directory')
    parser.add_argument('--output', type=str, default='outputs/n1_training_v2', help='Output directory')
    parser.add_argument('--device', type=str, default='cpu', help='Device')
    args = parser.parse_args()
    
    print("=" * 60)
    print("TAWRA N1 Smart Packer - Improved Training")
    print("=" * 60)
    
    # Setup
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    device = args.device
    print(f"Device: {device}")
    print(f"Data: {args.data}")
    print(f"Output: {args.output}")
    
    # Load assets
    asset_loader = AssetLoader(args.data)
    print(f"Found {len(asset_loader)} assets")
    
    # Create environment
    env = N1SmartPackerEnv(
        silhouette_size=64,
        curriculum_phase='A',
        device=device
    )
    
    # Create policy
    policy = N1Policy(
        silhouette_size=64,
        feature_dim=256,
        hidden_dim=128,
        max_action_dim=9
    )
    
    # Create trainer
    trainer = PPOTrainer(
        policy=policy,
        lr=3e-4,
        n_epochs=4,
        batch_size=64,
        device=device
    )
    
    # Calculate timesteps per phase
    total = args.timesteps
    phase_timesteps = {
        'A': int(total * 0.3),   # 30% for translation
        'B': int(total * 0.3),   # 30% for scale
        'C': int(total * 0.4)    # 40% for full (hardest)
    }
    
    start_time = time.time()
    results = {}
    
    for phase in ['A', 'B', 'C']:
        print("\n" + "=" * 60)
        print(f"Training Phase {phase}: {CURRICULUM_PHASES[phase].name}")
        print("=" * 60)
        
        best_cov = train_phase(
            phase=phase,
            env=env,
            policy=policy,
            trainer=trainer,
            asset_loader=asset_loader,
            device=device,
            output_dir=output_dir,
            total_timesteps=phase_timesteps[phase]
        )
        results[phase] = best_cov
    
    # Save final model
    final_path = output_dir / 'n1_final.pt'
    torch.save({
        'policy_state_dict': policy.state_dict(),
        'results': results
    }, final_path)
    
    elapsed = (time.time() - start_time) / 60
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Total time: {elapsed:.1f} minutes")
    for phase, cov in results.items():
        print(f"Phase {phase} best coverage: {cov*100:.1f}%")
    print(f"\nFinal model: {final_path}")


if __name__ == '__main__':
    main()
