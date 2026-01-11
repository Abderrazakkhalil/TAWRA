"""
TAWRA Step 3: Train N2 (Sculptor) with Smart Masking
=====================================================

Training script for N2 voxel sculpting with:
1. Coarse-to-Fine: Start at 16³, refine to 64³
2. Boundary Masking: Only act on silhouette edges
3. Priority-based action selection

The agent starts from the Visual Hull (NOT a full box!) and learns
to carve away background voxels while preserving the object.

Usage:
    python scripts/step3_train_n2.py --config configs/n2_config.yaml
    python scripts/step3_train_n2.py --timesteps 50000 --debug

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
from torch.distributions import Categorical

# Import TAWRA modules
from core.envs.n2_sculptor import (
    N2SculptorEnv, 
    SculptorConfig, 
    CoarseToFineScheduler,
    PrioritizedActionSelector
)
from core.rewards import N2RewardConfig


# =============================================================================
# NEURAL NETWORK ARCHITECTURE (Lightweight for CPU)
# =============================================================================

class VoxelEncoder(nn.Module):
    """
    3D CNN encoder for voxel state + boundary mask.
    LIGHTWEIGHT VERSION for CPU training.
    
    Input: (B, 2, D, H, W) - [state, boundary_mask]
    Output: (B, feature_dim)
    """
    
    def __init__(
        self,
        input_channels: int = 2,
        feature_dim: int = 128  # Reduced from 256
    ):
        super().__init__()
        
        # Lighter architecture - fewer channels
        self.conv3d = nn.Sequential(
            nn.Conv3d(input_channels, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((2, 2, 2))
        )
        
        self.fc = nn.Sequential(
            nn.Linear(64 * 2 * 2 * 2, feature_dim),
            nn.ReLU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv3d(x)
        features = features.view(features.size(0), -1)
        return self.fc(features)


class SilhouetteContextEncoder(nn.Module):
    """
    CNN encoder for 6-view silhouettes (context).
    """
    
    def __init__(self, feature_dim: int = 64):  # Reduced from 128
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2))
        )
        
        self.fc = nn.Linear(128 * 2 * 2, feature_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv(x)
        features = features.view(features.size(0), -1)
        return self.fc(features)


class N2Policy(nn.Module):
    """
    Actor-Critic policy for N2 Sculptor.
    LIGHTWEIGHT VERSION for CPU training.
    
    Uses masked action selection - only valid boundary voxels can be selected.
    """
    
    def __init__(
        self,
        voxel_feature_dim: int = 128,   # Reduced from 256
        silhouette_feature_dim: int = 64,  # Reduced from 128
        hidden_dim: int = 128,  # Reduced from 256
        max_valid_voxels: int = 5000,
        actions_per_step: int = 8
    ):
        super().__init__()
        
        # Encoders (use reduced dimensions)
        self.voxel_encoder = VoxelEncoder(
            input_channels=2,
            feature_dim=voxel_feature_dim
        )
        
        self.sil_encoder = SilhouetteContextEncoder(
            feature_dim=silhouette_feature_dim
        )
        
        # Combined features
        combined_dim = voxel_feature_dim + silhouette_feature_dim
        
        # Shared backbone (lighter)
        self.backbone = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Actor head - scores for each possible voxel
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, max_valid_voxels)
        )
        
        # Critic head
        self.critic = nn.Linear(hidden_dim, 1)
        
        self.max_valid_voxels = max_valid_voxels
        self.actions_per_step = actions_per_step
    
    def forward(
        self,
        voxels: torch.Tensor,
        boundary_mask: torch.Tensor,
        silhouettes: torch.Tensor,
        action_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            voxels: (B, D, H, W) current state
            boundary_mask: (B, D, H, W) valid action locations
            silhouettes: (B, 6, H, W) context
            action_mask: (B, max_valid_voxels) boolean mask
        
        Returns:
            action_logits: (B, max_valid_voxels) RAW logits (not masked)
            value: (B, 1)
        """
        B = voxels.size(0)
        
        # Stack voxels and boundary mask as channels
        voxel_input = torch.stack([voxels, boundary_mask], dim=1)
        
        # Encode
        voxel_features = self.voxel_encoder(voxel_input)
        sil_features = self.sil_encoder(silhouettes)
        
        # Combine
        combined = torch.cat([voxel_features, sil_features], dim=1)
        
        # Backbone
        features = self.backbone(combined)
        
        # Actor (RAW logits - masking done externally)
        logits = self.actor(features)
        
        # Critic
        value = self.critic(features)
        
        return logits, value
    
    def get_action(
        self,
        voxels: torch.Tensor,
        boundary_mask: torch.Tensor,
        silhouettes: torch.Tensor,
        action_mask: torch.Tensor,
        num_valid: int,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample actions from policy.
        
        Returns:
            actions: (actions_per_step,) selected voxel indices
            log_probs: (actions_per_step,) log probabilities
            value: Scalar value estimate
        """
        # Handle edge case: no valid actions
        if num_valid == 0:
            device = voxels.device
            actions = torch.zeros(self.actions_per_step, dtype=torch.long, device=device)
            log_probs = torch.zeros(self.actions_per_step, device=device)
            # Still compute value
            with torch.no_grad():
                _, value = self(voxels, boundary_mask, silhouettes, action_mask)
            return actions, log_probs, value
        
        logits, value = self(voxels, boundary_mask, silhouettes, action_mask)
        
        # Only use valid logits to avoid NaN from softmax on all -inf
        valid_logits = logits[:, :num_valid]
        probs_valid = torch.softmax(valid_logits, dim=-1).squeeze(0)
        
        # Clamp to prevent NaN
        probs_valid = torch.clamp(probs_valid, min=1e-8)
        probs_valid = probs_valid / probs_valid.sum()
        
        n_actions = min(self.actions_per_step, num_valid)
        
        if deterministic:
            # Select top-k actions
            _, actions = torch.topk(probs_valid, n_actions)
            log_probs = torch.log(probs_valid[actions] + 1e-8)
        else:
            # Sample without replacement
            actions = []
            log_probs = []
            
            current_probs = probs_valid.clone()
            
            for _ in range(n_actions):
                # Ensure no zeros or NaNs, add small epsilon
                current_probs = current_probs.clamp(min=1e-8)
                
                # Renormalize to valid probability distribution (must sum to exactly 1.0)
                prob_sum = current_probs.sum()
                if prob_sum < 1e-6:
                    # Fallback: uniform distribution
                    current_probs = torch.ones_like(current_probs) / len(current_probs)
                else:
                    current_probs = current_probs / prob_sum
                
                # Double-check normalization for numerical stability
                current_probs = current_probs / current_probs.sum()
                
                # Sample one action (disable validation to avoid strict simplex check)
                action_dist = Categorical(probs=current_probs, validate_args=False)
                action = action_dist.sample()
                log_prob = action_dist.log_prob(action)
                
                actions.append(action)
                log_probs.append(log_prob)
                
                # Zero out selected action for next sample (will be clamped next iteration)
                current_probs[action] = 0
            
            actions = torch.stack(actions)
            log_probs = torch.stack(log_probs)
        
        # Pad if fewer valid actions than requested
        if n_actions < self.actions_per_step:
            device = actions.device
            pad_actions = torch.zeros(self.actions_per_step - n_actions, dtype=torch.long, device=device)
            pad_log_probs = torch.zeros(self.actions_per_step - n_actions, device=device)
            actions = torch.cat([actions, pad_actions])
            log_probs = torch.cat([log_probs, pad_log_probs])
        
        return actions, log_probs, value
    
    def evaluate_actions(
        self,
        voxels: torch.Tensor,
        boundary_mask: torch.Tensor,
        silhouettes: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions for PPO update.
        
        Returns:
            log_probs: Log probabilities of actions
            entropy: Policy entropy
            values: Value estimates
        """
        logits, values = self(voxels, boundary_mask, silhouettes, action_mask)
        
        B = logits.size(0)
        
        # Compute log probs and entropy for each sample
        log_probs_list = []
        entropy_list = []
        
        for b in range(B):
            # Count valid actions for this sample
            num_valid = int(action_mask[b].sum().item())
            
            if num_valid == 0:
                # No valid actions - use zero with gradient
                zero_lp = logits[b, 0] * 0.0  # Maintains computation graph
                log_probs_list.append(zero_lp)
                entropy_list.append(zero_lp)
                continue
            
            # Only use valid logits
            valid_logits = logits[b, :num_valid]
            probs = torch.softmax(valid_logits, dim=-1)
            probs = torch.clamp(probs, min=1e-8)
            probs = probs / probs.sum()
            
            dist = Categorical(probs)
            
            # Sum log probs over all actions
            sample_log_prob = logits[b, 0] * 0.0  # Maintains computation graph
            for a in range(self.actions_per_step):
                action_idx = actions[b, a].long()
                if action_idx < num_valid:
                    sample_log_prob = sample_log_prob + torch.log(probs[action_idx] + 1e-8)
            
            log_probs_list.append(sample_log_prob)
            entropy_list.append(dist.entropy())
        
        log_probs = torch.stack(log_probs_list)
        entropy = torch.stack(entropy_list)
        
        return log_probs, entropy, values


# =============================================================================
# PPO TRAINER
# =============================================================================

class N2PPOTrainer:
    """
    PPO trainer for N2 Sculptor with improved hyperparameters for IoU optimization.
    """
    
    def __init__(
        self,
        policy: N2Policy,
        lr: float = 1e-4,           # Reduced for stability with IoU rewards
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.05,  # Higher for more exploration
        max_grad_norm: float = 0.5,
        n_epochs: int = 6,           # More epochs for better learning
        batch_size: int = 64,        # Larger batches for stability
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
        """Perform PPO update."""
        # Convert to tensors
        voxels = torch.from_numpy(rollout_buffer['voxels']).float().to(self.device)
        boundary_masks = torch.from_numpy(rollout_buffer['boundary_masks']).float().to(self.device)
        silhouettes = torch.from_numpy(rollout_buffer['silhouettes']).float().to(self.device)
        action_masks = torch.from_numpy(rollout_buffer['action_masks']).bool().to(self.device)
        actions = torch.from_numpy(rollout_buffer['actions']).long().to(self.device)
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
        n_samples = len(voxels)
        indices = np.arange(n_samples)
        
        for epoch in range(self.n_epochs):
            np.random.shuffle(indices)
            
            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                batch_indices = indices[start:end]
                
                # Get batch
                batch_voxels = voxels[batch_indices]
                batch_masks = boundary_masks[batch_indices]
                batch_sils = silhouettes[batch_indices]
                batch_action_masks = action_masks[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Evaluate actions
                log_probs, entropy, values = self.policy.evaluate_actions(
                    batch_voxels, batch_masks, batch_sils, 
                    batch_action_masks, batch_actions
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
            'loss': total_loss / max(1, n_updates),
            'policy_loss': total_policy_loss / max(1, n_updates),
            'value_loss': total_value_loss / max(1, n_updates),
            'entropy': total_entropy / max(1, n_updates)
        }


# =============================================================================
# DATA LOADING
# =============================================================================

class N2AssetLoader:
    """Load training assets for N2."""
    
    # Silhouette view order matching visual_hull.py VIEW_ORDER
    VIEW_NAMES = ['front', 'back', 'left', 'right', 'top', 'bottom']
    
    def __init__(self, data_dir: Optional[str], voxel_resolution: int = 32):
        self.data_dir = Path(data_dir) if data_dir else None
        self.voxel_resolution = voxel_resolution
        self.asset_paths = self._find_assets()
        self.current_idx = 0
    
    def _find_assets(self) -> List[Path]:
        """Find all asset directories."""
        if self.data_dir is None or not self.data_dir.exists():
            if self.data_dir is not None:
                print(f"Warning: Data directory not found: {self.data_dir}")
            return []
        
        assets = [p for p in self.data_dir.iterdir() if p.is_dir()]
        assets = sorted(assets)
        print(f"Found {len(assets)} assets in {self.data_dir}")
        return assets
    
    def load_single(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load a single asset and generate aligned silhouettes from voxels.
        
        IMPORTANT: We generate silhouettes directly from voxels GT to ensure
        perfect alignment with the Visual Hull computation. The original
        PNG silhouettes have coordinate system misalignment.
        """
        if not self.asset_paths:
            return self._generate_synthetic()
        
        asset_path = self.asset_paths[self.current_idx % len(self.asset_paths)]
        self.current_idx += 1
        
        res = self.voxel_resolution
        
        # Load voxels from rl_data.npz (primary) or voxel_64.npy (fallback)
        npz_path = asset_path / 'rl_data.npz'
        voxel_path = asset_path / 'voxel_64.npy'
        
        voxels = None
        if npz_path.exists():
            try:
                data = np.load(npz_path, allow_pickle=True)
                if 'voxel_grid' in data:
                    voxels = data['voxel_grid'].astype(np.float32)
            except Exception as e:
                print(f"  Warning: Failed to load {npz_path}: {e}")
        
        if voxels is None and voxel_path.exists():
            voxels = np.load(voxel_path).astype(np.float32)
        
        if voxels is None:
            print(f"  Warning: No voxel data found for {asset_path.name}")
            return self._generate_synthetic()
        
        # Resize voxels to target resolution if needed
        if voxels.shape[0] != res:
            import torch
            import torch.nn.functional as F
            voxels_t = torch.from_numpy(voxels).unsqueeze(0).unsqueeze(0)
            voxels_t = F.interpolate(voxels_t, size=(res, res, res), mode='nearest')
            voxels = voxels_t.squeeze().numpy()
        
        # === CRITICAL FIX: Generate silhouettes FROM voxels GT ===
        # This ensures perfect alignment with Visual Hull computation.
        # The silhouette PNG files have coordinate system misalignment.
        #
        # Projection convention (matching visual_hull.py VIEW_CONFIG):
        # - front/back: max along Z (axis=2), image is X-Y
        # - left/right: max along X (axis=0), image is Y-Z  
        # - top/bottom: max along Y (axis=1), image is X-Z
        
        silhouettes = np.zeros((6, res, res), dtype=np.float32)
        
        # front/back: max projection along Z -> X-Y image
        silhouettes[0] = silhouettes[1] = voxels.max(axis=2)
        # left/right: max projection along X -> Y-Z image
        silhouettes[2] = silhouettes[3] = voxels.max(axis=0)
        # top/bottom: max projection along Y -> X-Z image
        silhouettes[4] = silhouettes[5] = voxels.max(axis=1)
        
        # === DILATE SILHOUETTES to create VH > GT ===
        # This simulates real-world silhouette errors and creates excess voxels to carve
        from scipy.ndimage import binary_dilation
        struct = np.ones((3, 3))  # 3x3 dilation kernel
        for i in range(6):
            silhouettes[i] = binary_dilation(silhouettes[i] > 0.5, structure=struct, iterations=1).astype(np.float32)
        
        return silhouettes, voxels
    
    def _generate_synthetic(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic data with guaranteed VH/GT alignment.
        
        Creates spheres and ellipsoids where VH > GT (due to curved surfaces),
        giving the agent excess voxels to carve.
        """
        res = self.voxel_resolution
        
        # Create coordinate grid
        x = np.linspace(-1, 1, res)
        y = np.linspace(-1, 1, res)
        z = np.linspace(-1, 1, res)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        # Only use sphere and ellipsoid - they always have VH > GT
        # (cylinder along axis has VH = GT, no excess to carve)
        shape_type = np.random.choice(['sphere', 'ellipsoid'])
        
        # Random position offset
        ox = np.random.uniform(-0.2, 0.2)
        oy = np.random.uniform(-0.2, 0.2)
        oz = np.random.uniform(-0.2, 0.2)
        
        if shape_type == 'sphere':
            # Sphere: VH = bounding box, excess = corners
            radius = np.random.uniform(0.3, 0.5)
            dist = np.sqrt((X-ox)**2 + (Y-oy)**2 + (Z-oz)**2)
            voxels = (dist < radius).astype(np.float32)
            
        else:  # ellipsoid
            # Ellipsoid: different radii create more interesting excess
            rx = np.random.uniform(0.25, 0.45)
            ry = np.random.uniform(0.25, 0.45)
            rz = np.random.uniform(0.25, 0.45)
            dist = ((X-ox)/rx)**2 + ((Y-oy)/ry)**2 + ((Z-oz)/rz)**2
            voxels = (dist < 1.0).astype(np.float32)
        
        # Generate silhouettes matching VIEW_CONFIG in visual_hull.py
        silhouettes = np.zeros((6, res, res), dtype=np.float32)
        
        # front/back: max projection along Z -> X-Y image
        silhouettes[0] = silhouettes[1] = voxels.max(axis=2)
        # left/right: max projection along X -> Y-Z image
        silhouettes[2] = silhouettes[3] = voxels.max(axis=0)
        # top/bottom: max projection along Y -> X-Z image
        silhouettes[4] = silhouettes[5] = voxels.max(axis=1)
        
        return silhouettes, voxels


# =============================================================================
# TRAINING LOOP
# =============================================================================

def train_n2(
    data_dir: str = 'data/rl_assets',
    output_dir: str = 'outputs/n2_training',
    n_timesteps: int = 100000,
    n_steps_per_update: int = 64,  # Reduced for faster updates
    device: str = 'auto',
    seed: int = 42,
    use_coarse_to_fine: bool = True,
    use_synthetic: bool = False,
    log_interval: int = 5  # Log more frequently
):
    """
    Train N2 Sculptor.
    
    Args:
        data_dir: Path to training assets
        output_dir: Output directory
        n_timesteps: Total training timesteps
        device: 'cpu', 'cuda', or 'auto'
        seed: Random seed
        use_coarse_to_fine: Whether to use coarse-to-fine scheduling
        use_synthetic: Use synthetic data (guaranteed alignment)
    """
    # Setup
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"\n{'='*60}")
    print("TAWRA N2 Sculptor Training")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Data: {'SYNTHETIC' if use_synthetic else data_dir}")
    print(f"Timesteps: {n_timesteps}")
    print(f"Coarse-to-Fine: {use_coarse_to_fine}")
    
    # Set seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Initialize with REDUCED resolution for CPU training
    voxel_res = 32  # Reduced from 64 for faster CPU training
    config = SculptorConfig(
        voxel_resolution=voxel_res,
        coarse_resolution=16,
        use_coarse_to_fine=use_coarse_to_fine,
        use_boundary_mask=True,
        max_steps_per_episode=200,  # More steps to allow complete carving
        actions_per_step=16         # Carve more voxels per step for efficiency
    )
    
    print(f"Voxel Resolution: {voxel_res}³ (reduced for CPU)")
    print(f"Actions per step: {config.actions_per_step}")
    print(f"Max steps per episode: {config.max_steps_per_episode}")
    
    # Use synthetic data if specified (for guaranteed VH/GT alignment)
    if use_synthetic:
        loader = N2AssetLoader(None, voxel_resolution=voxel_res)  # None data_dir -> synthetic
        loader.asset_paths = []  # Force synthetic mode
    else:
        loader = N2AssetLoader(data_dir, voxel_resolution=voxel_res)
    
    env = N2SculptorEnv(config=config, device=device)
    
    policy = N2Policy(
        max_valid_voxels=voxel_res ** 2 * 10,  # Conservative estimate
        actions_per_step=config.actions_per_step
    )
    
    # Use better hyperparameters for IoU optimization
    trainer = N2PPOTrainer(
        policy, 
        device=device, 
        entropy_coef=0.05,  # More exploration
        lr=1e-4,            # Stable learning rate
        n_epochs=6          # More epochs per update
    )
    
    # Optional: coarse-to-fine scheduler
    c2f_scheduler = CoarseToFineScheduler() if use_coarse_to_fine else None
    
    # Metrics
    metrics_history = {
        'rewards': [],
        'iou': [],
        'precision': [],
        'delta_iou': [],
        'loss': []
    }
    
    total_steps = 0
    n_episodes = 0
    start_time = time.time()
    last_log_time = time.time()
    
    # Load first asset
    print("Loading first asset...")
    silhouettes, voxels = loader.load_single()
    env.load_asset(silhouettes, voxels)
    
    print(f"\nStarting training...")
    print(f"(Logging every 5 seconds or every episode)")
    
    while total_steps < n_timesteps:
        # Reset environment
        obs, info = env.reset()
        if total_steps == 0:
            print(f"Environment reset. VH occupancy: {info.get('initial_iou', 0):.3f}")
        
        # Collect rollout
        rollout = {
            'voxels': [],
            'boundary_masks': [],
            'silhouettes': [],
            'action_masks': [],
            'actions': [],
            'log_probs': [],
            'rewards': [],
            'values': [],
            'dones': []
        }
        
        episode_reward = 0
        
        for step in range(n_steps_per_update):
            # Prepare tensors
            voxels_t = torch.from_numpy(obs['voxels']).float().unsqueeze(0).to(device)
            mask_t = torch.from_numpy(obs['boundary_mask']).float().unsqueeze(0).to(device)
            sil_t = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device)
            
            # Action mask
            action_mask = np.zeros(policy.max_valid_voxels, dtype=bool)
            num_valid = obs['num_valid'][0]
            action_mask[:num_valid] = True
            action_mask_t = torch.from_numpy(action_mask).unsqueeze(0).to(device)
            
            # Get action
            with torch.no_grad():
                actions, log_probs, value = policy.get_action(
                    voxels_t, mask_t, sil_t, action_mask_t, num_valid
                )
            
            actions_np = actions.cpu().numpy()
            
            # Step environment
            next_obs, reward, terminated, truncated, step_info = env.step(actions_np)
            done = terminated or truncated
            
            # Store transition
            rollout['voxels'].append(obs['voxels'])
            rollout['boundary_masks'].append(obs['boundary_mask'])
            rollout['silhouettes'].append(obs['silhouettes'])
            rollout['action_masks'].append(action_mask)
            rollout['actions'].append(actions_np)
            rollout['log_probs'].append(log_probs.sum().item())
            rollout['rewards'].append(reward)
            rollout['values'].append(value.item())
            rollout['dones'].append(done)
            
            episode_reward += reward
            total_steps += 1
            
            # Periodic logging during episode (every 5 seconds)
            if time.time() - last_log_time > 5:
                print(f"  Step {total_steps}: ep_step={step}, reward={reward:.2f}, iou={step_info.get('iou', 0):.3f}")
                last_log_time = time.time()
            
            if done:
                # Log episode with detailed metrics
                final_iou = step_info.get('iou', 0)
                metrics_history['rewards'].append(episode_reward)
                metrics_history['iou'].append(final_iou)
                metrics_history['precision'].append(step_info.get('precision', 0))
                metrics_history['delta_iou'].append(step_info.get('delta_iou', 0))
                n_episodes += 1
                
                # Track best IoU
                if not hasattr(train_n2, 'best_iou'):
                    train_n2.best_iou = 0
                if final_iou > train_n2.best_iou:
                    train_n2.best_iou = final_iou
                    # Save best model
                    best_path = output_path / 'n2_best.pt'
                    torch.save({
                        'policy_state_dict': policy.state_dict(),
                        'best_iou': final_iou,
                        'episode': n_episodes
                    }, best_path)
                    print(f"\n*** New Best IoU: {final_iou:.4f} at Episode {n_episodes} ***")
                
                # Check coarse-to-fine advancement
                if c2f_scheduler and c2f_scheduler.should_advance(step_info.get('iou', 0)):
                    new_res = c2f_scheduler.advance()
                    print(f"\n[C2F] Advancing to {new_res}³ resolution")
                
                # Load new asset
                silhouettes, voxels = loader.load_single()
                env.load_asset(silhouettes, voxels)
                obs, _ = env.reset()
                episode_reward = 0
            else:
                obs = next_obs
        
        # Compute advantages
        with torch.no_grad():
            voxels_t = torch.from_numpy(obs['voxels']).float().unsqueeze(0).to(device)
            mask_t = torch.from_numpy(obs['boundary_mask']).float().unsqueeze(0).to(device)
            sil_t = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device)
            action_mask = np.zeros(policy.max_valid_voxels, dtype=bool)
            action_mask[:obs['num_valid'][0]] = True
            action_mask_t = torch.from_numpy(action_mask).unsqueeze(0).to(device)
            
            _, next_value = policy(voxels_t, mask_t, sil_t, action_mask_t)
            next_value = next_value.item()
        
        advantages, returns = trainer.compute_gae(
            np.array(rollout['rewards']),
            np.array(rollout['values']),
            np.array(rollout['dones']),
            next_value
        )
        
        # Prepare buffer
        rollout_buffer = {
            'voxels': np.array(rollout['voxels']),
            'boundary_masks': np.array(rollout['boundary_masks']),
            'silhouettes': np.array(rollout['silhouettes']),
            'action_masks': np.array(rollout['action_masks']),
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
            recent_iou = metrics_history['iou'][-log_interval:]
            recent_precision = metrics_history['precision'][-log_interval:]
            
            elapsed = time.time() - start_time
            fps = total_steps / elapsed
            
            print(f"Step {total_steps:6d} | "
                  f"Ep: {n_episodes:4d} | "
                  f"Reward: {np.mean(recent_rewards):+.2f} | "
                  f"IoU: {np.mean(recent_iou):.3f} | "
                  f"Prec: {np.mean(recent_precision):.2%} | "
                  f"FPS: {fps:.0f}")
    
    # Final summary
    total_time = time.time() - start_time
    
    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"{'='*60}")
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"Total episodes: {n_episodes}")
    
    if metrics_history['iou']:
        final_iou = np.mean(metrics_history['iou'][-50:])
        print(f"Final IoU (last 50 eps): {final_iou:.4f}")
    
    # Save model
    final_path = output_path / 'n2_final.pt'
    torch.save({
        'policy_state_dict': policy.state_dict(),
        'metrics': metrics_history
    }, final_path)
    print(f"\nModel saved: {final_path}")
    
    return metrics_history


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="TAWRA N2 Sculptor Training with Smart Masking"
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
        default='outputs/n2_training',
        help='Output directory'
    )
    parser.add_argument(
        '--timesteps',
        type=int,
        default=100000,
        help='Total training timesteps'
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
        '--no_c2f',
        action='store_true',
        help='Disable coarse-to-fine scheduling'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Quick debug run (5000 timesteps)'
    )
    parser.add_argument(
        '--synthetic',
        action='store_true',
        help='Use synthetic data (guaranteed VH/GT alignment)'
    )
    
    args = parser.parse_args()
    
    timesteps = 5000 if args.debug else args.timesteps
    
    train_n2(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        n_timesteps=timesteps,
        device=args.device,
        seed=args.seed,
        use_coarse_to_fine=not args.no_c2f,
        use_synthetic=args.synthetic
    )


if __name__ == "__main__":
    main()
