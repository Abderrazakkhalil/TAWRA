#!/usr/bin/env python
"""
N2 Dense Reward Training Script
================================

Train N2 Sculptor with the new Dense Voxel-Wise Reward function.
Includes diagnostic slice visualization every N steps.

Usage:
    python scripts/train_n2_dense.py --data_dir "D:/TAWRA_Dataset_V2" --timesteps 5000

Author: TAWRA Team
Date: December 2025
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.envs.n2_sculptor import N2SculptorEnv, SculptorConfig
from core.rewards import N2RewardConfig
from utils.visualization import visualize_n2_slices


# =============================================================================
# N2 POLICY NETWORK
# =============================================================================

class N2DensePolicy(nn.Module):
    """
    N2 Policy for dense reward training.
    
    Architecture:
        - 3D CNN for voxel processing
        - 2D CNN for silhouette context
        - MLP head for action logits
    """
    
    def __init__(self, voxel_res: int = 64, max_actions: int = 5000):
        super().__init__()
        
        self.voxel_res = voxel_res
        self.max_actions = max_actions
        
        # 3D CNN for voxels (downsamples 64 -> 8)
        self.voxel_encoder = nn.Sequential(
            nn.Conv3d(2, 32, kernel_size=4, stride=2, padding=1),  # 64 -> 32
            nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=4, stride=2, padding=1),  # 32 -> 16
            nn.ReLU(),
            nn.Conv3d(64, 128, kernel_size=4, stride=2, padding=1),  # 16 -> 8
            nn.ReLU(),
            nn.Flatten(),
        )
        
        # 2D CNN for silhouettes (6 views)
        self.sil_encoder = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=4, stride=2, padding=1),  # 64 -> 32
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 32 -> 16
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # 16 -> 8
            nn.ReLU(),
            nn.Flatten(),
        )
        
        # Combined features: 128 * 8^3 + 128 * 8^2 = 65536 + 8192 = 73728
        voxel_feat_size = 128 * 8 * 8 * 8  # 65536
        sil_feat_size = 128 * 8 * 8        # 8192
        combined_size = voxel_feat_size + sil_feat_size
        
        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(combined_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, max_actions),
        )
        
        # Critic head (value)
        self.critic = nn.Sequential(
            nn.Linear(combined_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
    
    def forward(self, obs: dict):
        """Forward pass."""
        voxels = obs['voxels']
        boundary = obs['boundary_mask']
        silhouettes = obs['silhouettes']
        
        # Ensure batch dimension
        if voxels.dim() == 3:
            voxels = voxels.unsqueeze(0)
            boundary = boundary.unsqueeze(0)
            silhouettes = silhouettes.unsqueeze(0)
        
        # Stack voxels and boundary as channels
        voxel_input = torch.stack([voxels, boundary], dim=1)  # (B, 2, D, H, W)
        
        # Encode
        voxel_features = self.voxel_encoder(voxel_input)
        sil_features = self.sil_encoder(silhouettes)
        
        # Combine
        combined = torch.cat([voxel_features, sil_features], dim=-1)
        
        # Outputs
        action_logits = self.actor(combined)
        value = self.critic(combined)
        
        return action_logits, value
    
    def get_action(self, obs: dict, num_valid: int, n_actions: int = 8, 
                   deterministic: bool = False):
        """Sample actions from policy."""
        action_logits, value = self.forward(obs)
        
        # Mask invalid actions
        mask = torch.zeros(action_logits.shape[-1], device=action_logits.device)
        mask[:num_valid] = 1.0
        
        # Apply mask (set invalid to -inf)
        masked_logits = action_logits.squeeze(0)
        masked_logits = masked_logits + (1 - mask) * (-1e9)
        
        # Sample or argmax
        probs = F.softmax(masked_logits, dim=-1)
        
        if deterministic:
            actions = torch.topk(probs, n_actions).indices
        else:
            # Sample without replacement
            actions = torch.multinomial(probs, n_actions, replacement=False)
        
        log_probs = torch.log(probs[actions] + 1e-8).sum()
        
        return actions.cpu().numpy(), log_probs, value.squeeze()


# =============================================================================
# SIMPLE PPO TRAINER
# =============================================================================

class SimplePPOTrainer:
    """Simplified PPO trainer for N2 dense reward."""
    
    def __init__(
        self,
        policy: N2DensePolicy,
        env: N2SculptorEnv,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        device: str = 'cpu'
    ):
        self.policy = policy.to(device)
        self.env = env
        self.device = device
        
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
        
        # Running stats
        self.total_steps = 0
    
    def run_episode(self, max_steps: int = 100):
        """Run single episode and update policy after each step."""
        obs = self.env._get_observation()
        
        episode_reward = 0
        episode_steps = 0
        final_info = {}
        
        for step in range(max_steps):
            # Convert to tensors
            obs_tensor = {
                'voxels': torch.from_numpy(obs['voxels']).float().to(self.device),
                'boundary_mask': torch.from_numpy(obs['boundary_mask']).float().to(self.device),
                'silhouettes': torch.from_numpy(obs['silhouettes']).float().to(self.device),
            }
            
            num_valid = obs['num_valid'][0]
            
            # Get action and value
            action_logits, value = self.policy(obs_tensor)
            
            # Mask invalid actions
            mask = torch.zeros(action_logits.shape[-1], device=self.device)
            mask[:num_valid] = 1.0
            masked_logits = action_logits.squeeze(0) + (1 - mask) * (-1e9)
            
            # Sample actions
            probs = F.softmax(masked_logits, dim=-1)
            n_actions = self.env.config.actions_per_step
            
            if num_valid > 0:
                actions = torch.multinomial(probs, min(n_actions, num_valid), replacement=False)
                log_probs = torch.log(probs[actions] + 1e-8).sum()
            else:
                actions = torch.zeros(n_actions, dtype=torch.long, device=self.device)
                log_probs = torch.tensor(0.0, device=self.device)
            
            # Step environment
            next_obs, reward, terminated, truncated, info = self.env.step(actions.cpu().numpy())
            
            episode_reward += reward
            episode_steps += 1
            self.total_steps += 1
            final_info = info
            
            # Simple REINFORCE-style update (for simplicity)
            # Advantage = reward (no baseline for now, value would be better)
            advantage = reward - value.squeeze()
            
            policy_loss = -log_probs * advantage.detach()
            value_loss = 0.5 * (value.squeeze() - reward) ** 2
            
            loss = policy_loss + 0.5 * value_loss
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()
            
            obs = next_obs
            
            if terminated or truncated:
                break
        
        return episode_reward, episode_steps, final_info


# =============================================================================
# TRAINING LOOP
# =============================================================================

def load_assets(data_dir: str, n_assets: int = 5):
    """Load a batch of assets for training."""
    data_path = Path(data_dir)
    assets = []
    
    # Find asset folders
    asset_folders = [f for f in data_path.iterdir() if f.is_dir() and not f.name.startswith('.')]
    asset_folders = sorted(asset_folders)[:n_assets]
    
    for folder in asset_folders:
        try:
            # Try different naming conventions
            sil_path = folder / 'silhouettes'
            if sil_path.exists():
                # Nested structure
                sil_files = sorted(sil_path.glob('*.png')) + sorted(sil_path.glob('*.npy'))
                if len(sil_files) >= 6:
                    silhouettes = []
                    for sf in sil_files[:6]:
                        if sf.suffix == '.npy':
                            silhouettes.append(np.load(sf))
                        else:
                            from PIL import Image
                            img = Image.open(sf).convert('L')
                            silhouettes.append(np.array(img) / 255.0)
                    silhouettes = np.stack(silhouettes).astype(np.float32)
            else:
                # Flat structure
                sil_path = folder / 'silhouettes.npy'
                if sil_path.exists():
                    silhouettes = np.load(sil_path).astype(np.float32)
                else:
                    continue
            
            # Load voxels
            vox_path = folder / 'voxels_64.npy'
            if not vox_path.exists():
                vox_path = folder / 'voxels.npy'
            if vox_path.exists():
                voxels = np.load(vox_path).astype(np.float32)
            else:
                continue
            
            assets.append({
                'name': folder.name,
                'silhouettes': silhouettes,
                'voxels': voxels
            })
            
        except Exception as e:
            print(f"Failed to load {folder.name}: {e}")
            continue
    
    print(f"Loaded {len(assets)} assets from {data_dir}")
    return assets


def train_n2_dense(
    data_dir: str,
    output_dir: str,
    timesteps: int = 5000,
    n_assets: int = 5,
    viz_interval: int = 50,
    device: str = 'auto'
):
    """Main training function."""
    
    # Auto device selection
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("=" * 60)
    print("N2 Dense Reward Training")
    print("=" * 60)
    print(f"Data dir: {data_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Timesteps: {timesteps}")
    print(f"Device: {device}")
    print(f"Viz interval: {viz_interval}")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    viz_dir = os.path.join(output_dir, 'diagnostics')
    os.makedirs(viz_dir, exist_ok=True)
    
    # Load assets
    assets = load_assets(data_dir, n_assets)
    if not assets:
        print("ERROR: No assets loaded!")
        return
    
    # Create environment with DENSE REWARD enabled
    config = SculptorConfig(
        voxel_resolution=64,
        max_steps_per_episode=200,
        actions_per_step=8,
        use_dense_reward=True  # Enable dense reward
    )
    
    reward_config = N2RewardConfig()
    
    env = N2SculptorEnv(config=config, device=device, reward_config=reward_config)
    
    # Create policy
    policy = N2DensePolicy(voxel_res=64, max_actions=5000)
    
    # Create trainer
    trainer = SimplePPOTrainer(
        policy=policy,
        env=env,
        lr=3e-4,
        device=device
    )
    
    # Training metrics
    best_iou = 0.0
    episode_count = 0
    
    metrics_log = {
        'step': [],
        'iou': [],
        'precision': [],
        'reward': []
    }
    
    print("\n[TRAINING START]")
    start_time = time.time()
    
    while trainer.total_steps < timesteps:
        # Select random asset
        asset = np.random.choice(assets)
        
        # Load and reset
        env.load_asset(asset['silhouettes'], asset['voxels'])
        obs, info = env.reset()
        
        episode_count += 1
        
        # Run episode (with updates)
        episode_reward, episode_steps, final_info = trainer.run_episode(max_steps=100)
        
        step_count = trainer.total_steps
        
        # Log metrics
        current_iou = final_info.get('iou', 0)
        precision = final_info.get('precision', 0)
        
        metrics_log['step'].append(step_count)
        metrics_log['iou'].append(current_iou)
        metrics_log['precision'].append(precision)
        metrics_log['reward'].append(episode_reward)
        
        # Check for new best
        if current_iou > best_iou:
            best_iou = current_iou
            torch.save(policy.state_dict(), os.path.join(output_dir, 'n2_best.pt'))
            print(f"\n*** New Best IoU: {best_iou:.4f} ***")
        
        # Print progress
        elapsed = time.time() - start_time
        fps = step_count / max(elapsed, 0.01)
        
        print(f"Ep {episode_count} | Step {step_count}/{timesteps} | "
              f"IoU: {current_iou:.3f} | Prec: {precision:.1%} | "
              f"Best: {best_iou:.3f} | Reward: {episode_reward:.1f} | FPS: {fps:.1f}")
        
        # Diagnostic visualization
        if episode_count % viz_interval == 0 or step_count >= timesteps:
            save_path = os.path.join(viz_dir, f'slice_ep_{episode_count:04d}.png')
            visualize_n2_slices(
                gt_voxels=env.gt_voxels.cpu().numpy(),
                current_state=env.current_state.cpu().numpy(),
                save_path=save_path,
                title=f"Ep {episode_count} | IoU: {current_iou:.3f} | Asset: {asset['name']}"
            )
    
    # Final save
    torch.save(policy.state_dict(), os.path.join(output_dir, 'n2_final.pt'))
    
    # Save metrics
    import json
    with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics_log, f, indent=2)
    
    elapsed = time.time() - start_time
    step_count = trainer.total_steps
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Total steps: {step_count}")
    print(f"Total episodes: {episode_count}")
    print(f"Best IoU: {best_iou:.4f}")
    print(f"Time elapsed: {elapsed:.1f}s")
    print(f"Saved to: {output_dir}")
    print("=" * 60)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train N2 with Dense Reward")
    
    parser.add_argument('--data_dir', type=str, default='D:/TAWRA_Dataset_V2',
                        help='Path to dataset')
    parser.add_argument('--output_dir', type=str, default='outputs/n2_dense',
                        help='Output directory')
    parser.add_argument('--timesteps', type=int, default=5000,
                        help='Total training timesteps')
    parser.add_argument('--n_assets', type=int, default=5,
                        help='Number of assets to use')
    parser.add_argument('--viz_interval', type=int, default=10,
                        help='Episodes between diagnostic visualizations')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (auto/cpu/cuda)')
    
    args = parser.parse_args()
    
    train_n2_dense(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        timesteps=args.timesteps,
        n_assets=args.n_assets,
        viz_interval=args.viz_interval,
        device=args.device
    )
