"""
TAWRA N2 Training avec sortie de N1
=====================================

Entraîne l'agent N2 en utilisant:
1. La sortie de N1 (OBB prédit) comme point de départ
2. Les silhouettes RÉELLES du dataset
3. Le Visual Hull masqué par l'OBB de N1

Pipeline:
    Silhouettes réelles → N1 → OBB → Masque OBB ∩ Visual Hull → N2 → Voxels sculptés

Usage:
    python scripts/train_n2_with_n1.py --n1_checkpoint outputs/n1_stable/n1_final.pt --data_dir D:/TAWRA_Dataset_V2 --timesteps 30000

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
from torch.distributions import Categorical, Normal
from PIL import Image

# Import N2 environment and utilities
from core.envs.n2_sculptor import (
    N2SculptorEnv, 
    SculptorConfig, 
    CoarseToFineScheduler,
)
from core.rewards import N2RewardConfig
from core.geometry.visual_hull import compute_visual_hull


# =============================================================================
# N1 POLICY (pour charger le modèle pré-entraîné)
# =============================================================================

class N1Policy(nn.Module):
    """Politique N1 pour charger les poids entraînés."""
    
    def __init__(self, feature_dim: int = 256, hidden_dim: int = 128, action_dim: int = 9):
        super().__init__()
        self.action_dim = action_dim
        
        # Silhouette encoder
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
        
        # Actor
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_log_std = nn.Parameter(torch.tensor([-3.0] * action_dim))
        
        # Critic
        self.critic = nn.Linear(hidden_dim, 1)
        
        # Action scales
        self.action_scale_translation = 0.05
        self.action_scale_scale = 0.02
        self.action_scale_rotation = 0.02
    
    def get_action_scales(self) -> torch.Tensor:
        return torch.tensor([
            self.action_scale_translation,
            self.action_scale_translation,
            self.action_scale_translation,
            self.action_scale_scale,
            self.action_scale_scale,
            self.action_scale_scale,
            self.action_scale_rotation,
            self.action_scale_rotation,
            self.action_scale_rotation,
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
    
    @torch.no_grad()
    def predict_obb(
        self, 
        silhouettes: np.ndarray, 
        voxels: np.ndarray,
        max_steps: int = 50,
        device: str = 'cpu'
    ) -> Dict[str, np.ndarray]:
        """
        Prédit l'OBB final pour un ensemble de silhouettes.
        
        Args:
            silhouettes: (6, 64, 64) silhouettes binaires
            voxels: (D, H, W) voxels GT (pour initialisation)
            max_steps: nombre de steps de raffinement
            device: device à utiliser
        
        Returns:
            dict avec center, extents, rotation
        """
        self.eval()
        device = torch.device(device)
        
        # Initialisation depuis les voxels GT
        occupied = np.where(voxels > 0.5)
        if len(occupied[0]) == 0:
            center = np.array([0.5, 0.5, 0.5], dtype=np.float32)
            extents = np.array([0.2, 0.2, 0.2], dtype=np.float32)
        else:
            resolution = voxels.shape[0]
            min_coords = np.array([occupied[i].min() for i in range(3)])
            max_coords = np.array([occupied[i].max() for i in range(3)])
            center = ((min_coords + max_coords) / 2.0 / resolution).astype(np.float32)
            extents = ((max_coords - min_coords + 1) / 2.0 / resolution).astype(np.float32)
            extents = np.clip(extents, 0.05, 0.5)
        
        rotation = np.zeros(3, dtype=np.float32)
        
        # Convertir en tenseurs
        sil_t = torch.from_numpy(silhouettes).float().unsqueeze(0).to(device)
        
        # Raffinement par N1
        for _ in range(max_steps):
            obb_params = np.concatenate([center, extents, rotation])
            obb_t = torch.from_numpy(obb_params).float().unsqueeze(0).to(device)
            
            mean, std, _ = self.forward(sil_t, obb_t)
            action = torch.tanh(mean) * self.get_action_scales().to(device)
            action = action.squeeze(0).cpu().numpy()
            
            # Appliquer l'action
            center = np.clip(center + action[:3], 0.05, 0.95)
            extents = np.clip(extents + action[3:6], 0.05, 0.5)
            rotation = np.clip(rotation + action[6:9], -np.pi/4, np.pi/4)
        
        return {
            'center': center,
            'extents': extents, 
            'rotation': rotation
        }


def create_obb_mask(
    obb: Dict[str, np.ndarray], 
    resolution: int = 64
) -> np.ndarray:
    """
    Crée un masque voxel 3D à partir de l'OBB.
    
    Args:
        obb: dict avec center, extents, rotation
        resolution: résolution du grid
    
    Returns:
        masque binaire (resolution, resolution, resolution)
    """
    center = obb['center']
    extents = obb['extents']
    rotation = obb['rotation']
    
    # Grille de coordonnées normalisées [0, 1]
    coords = np.linspace(0, 1, resolution)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing='ij')
    
    # Centrer les coordonnées
    X = X - center[0]
    Y = Y - center[1]
    Z = Z - center[2]
    
    # Appliquer rotation inverse (simplifiée - rotation Euler XYZ)
    rx, ry, rz = rotation
    
    # Rotation matrices (simplifiées)
    cos_x, sin_x = np.cos(-rx), np.sin(-rx)
    cos_y, sin_y = np.cos(-ry), np.sin(-ry)
    cos_z, sin_z = np.cos(-rz), np.sin(-rz)
    
    # Rotation Z
    X_new = X * cos_z - Y * sin_z
    Y_new = X * sin_z + Y * cos_z
    X, Y = X_new, Y_new
    
    # Rotation Y
    X_new = X * cos_y + Z * sin_y
    Z_new = -X * sin_y + Z * cos_y
    X, Z = X_new, Z_new
    
    # Rotation X
    Y_new = Y * cos_x - Z * sin_x
    Z_new = Y * sin_x + Z * cos_x
    Y, Z = Y_new, Z_new
    
    # Test inside box
    inside = (
        (np.abs(X) <= extents[0]) &
        (np.abs(Y) <= extents[1]) &
        (np.abs(Z) <= extents[2])
    )
    
    return inside.astype(np.float32)


# =============================================================================
# N2 POLICY (Actor-Critic pour le sculpting)
# =============================================================================

class VoxelEncoder(nn.Module):
    """3D CNN encoder pour voxels + boundary mask."""
    
    def __init__(self, input_channels: int = 2, feature_dim: int = 128):
        super().__init__()
        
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
    """CNN encoder pour les 6 silhouettes."""
    
    def __init__(self, feature_dim: int = 64):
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


class OBBEncoder(nn.Module):
    """Encoder pour les paramètres OBB (sortie de N1)."""
    
    def __init__(self, feature_dim: int = 32):
        super().__init__()
        
        self.fc = nn.Sequential(
            nn.Linear(9, 32),
            nn.ReLU(),
            nn.Linear(32, feature_dim),
            nn.ReLU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class N2Policy(nn.Module):
    """
    Politique N2 avec entrée combinée:
    - Voxels actuels + boundary mask
    - Silhouettes réelles
    - OBB prédit par N1
    """
    
    def __init__(
        self,
        voxel_feature_dim: int = 128,
        silhouette_feature_dim: int = 64,
        obb_feature_dim: int = 32,
        hidden_dim: int = 128,
        max_valid_voxels: int = 5000,
        actions_per_step: int = 8
    ):
        super().__init__()
        
        self.voxel_encoder = VoxelEncoder(input_channels=2, feature_dim=voxel_feature_dim)
        self.sil_encoder = SilhouetteContextEncoder(feature_dim=silhouette_feature_dim)
        self.obb_encoder = OBBEncoder(feature_dim=obb_feature_dim)
        
        combined_dim = voxel_feature_dim + silhouette_feature_dim + obb_feature_dim
        
        self.backbone = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        self.actor = nn.Linear(hidden_dim, max_valid_voxels)
        self.critic = nn.Linear(hidden_dim, 1)
        
        self.max_valid_voxels = max_valid_voxels
        self.actions_per_step = actions_per_step
    
    def forward(
        self,
        voxels: torch.Tensor,
        boundary_mask: torch.Tensor,
        silhouettes: torch.Tensor,
        obb_params: torch.Tensor,
        action_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass."""
        voxel_input = torch.stack([voxels, boundary_mask], dim=1)
        
        voxel_features = self.voxel_encoder(voxel_input)
        sil_features = self.sil_encoder(silhouettes)
        obb_features = self.obb_encoder(obb_params)
        
        combined = torch.cat([voxel_features, sil_features, obb_features], dim=1)
        features = self.backbone(combined)
        
        logits = self.actor(features)
        value = self.critic(features)
        
        return logits, value
    
    def get_action(
        self,
        voxels: torch.Tensor,
        boundary_mask: torch.Tensor,
        silhouettes: torch.Tensor,
        obb_params: torch.Tensor,
        action_mask: torch.Tensor,
        num_valid: int,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample actions from policy."""
        if num_valid == 0:
            device = voxels.device
            actions = torch.zeros(self.actions_per_step, dtype=torch.long, device=device)
            log_probs = torch.zeros(self.actions_per_step, device=device)
            with torch.no_grad():
                _, value = self(voxels, boundary_mask, silhouettes, obb_params, action_mask)
            return actions, log_probs, value
        
        logits, value = self(voxels, boundary_mask, silhouettes, obb_params, action_mask)
        
        valid_logits = logits[:, :num_valid]
        probs_valid = torch.softmax(valid_logits, dim=-1).squeeze(0)
        probs_valid = torch.clamp(probs_valid, min=1e-8)
        probs_valid = probs_valid / probs_valid.sum()
        
        n_actions = min(self.actions_per_step, num_valid)
        
        if deterministic:
            _, actions = torch.topk(probs_valid, n_actions)
            log_probs = torch.log(probs_valid[actions] + 1e-8)
        else:
            actions = []
            log_probs = []
            current_probs = probs_valid.clone()
            
            for _ in range(n_actions):
                current_probs = current_probs.clamp(min=1e-8)
                prob_sum = current_probs.sum()
                if prob_sum < 1e-6:
                    current_probs = torch.ones_like(current_probs) / len(current_probs)
                else:
                    current_probs = current_probs / prob_sum
                
                current_probs = current_probs / current_probs.sum()
                action_dist = Categorical(probs=current_probs, validate_args=False)
                action = action_dist.sample()
                log_prob = action_dist.log_prob(action)
                
                actions.append(action)
                log_probs.append(log_prob)
                current_probs[action] = 0
            
            actions = torch.stack(actions)
            log_probs = torch.stack(log_probs)
        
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
        obb_params: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate actions for PPO update."""
        logits, values = self(voxels, boundary_mask, silhouettes, obb_params, action_mask)
        
        B = logits.size(0)
        log_probs_list = []
        entropy_list = []
        
        for b in range(B):
            num_valid = int(action_mask[b].sum().item())
            
            if num_valid == 0:
                zero_lp = logits[b, 0] * 0.0
                log_probs_list.append(zero_lp)
                entropy_list.append(zero_lp)
                continue
            
            valid_logits = logits[b, :num_valid]
            probs = torch.softmax(valid_logits, dim=-1)
            probs = torch.clamp(probs, min=1e-8)
            probs = probs / probs.sum()
            
            dist = Categorical(probs)
            
            sample_log_prob = logits[b, 0] * 0.0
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
    """PPO trainer pour N2 avec OBB."""
    
    def __init__(
        self,
        policy: N2Policy,
        lr: float = 1e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.05,
        max_grad_norm: float = 0.5,
        n_epochs: int = 6,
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
    
    def update(self, rollout_buffer: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Perform PPO update."""
        voxels = torch.from_numpy(rollout_buffer['voxels']).float().to(self.device)
        boundary_masks = torch.from_numpy(rollout_buffer['boundary_masks']).float().to(self.device)
        silhouettes = torch.from_numpy(rollout_buffer['silhouettes']).float().to(self.device)
        obb_params = torch.from_numpy(rollout_buffer['obb_params']).float().to(self.device)
        action_masks = torch.from_numpy(rollout_buffer['action_masks']).bool().to(self.device)
        actions = torch.from_numpy(rollout_buffer['actions']).long().to(self.device)
        old_log_probs = torch.from_numpy(rollout_buffer['log_probs']).float().to(self.device)
        advantages = torch.from_numpy(rollout_buffer['advantages']).float().to(self.device)
        returns = torch.from_numpy(rollout_buffer['returns']).float().to(self.device)
        
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        n_updates = 0
        
        n_samples = len(voxels)
        indices = np.arange(n_samples)
        
        for epoch in range(self.n_epochs):
            np.random.shuffle(indices)
            
            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                batch_indices = indices[start:end]
                
                batch_voxels = voxels[batch_indices]
                batch_masks = boundary_masks[batch_indices]
                batch_sils = silhouettes[batch_indices]
                batch_obb = obb_params[batch_indices]
                batch_action_masks = action_masks[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                log_probs, entropy, values = self.policy.evaluate_actions(
                    batch_voxels, batch_masks, batch_sils, batch_obb,
                    batch_action_masks, batch_actions
                )
                
                ratio = torch.exp(log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                value_loss = nn.functional.mse_loss(values.squeeze(), batch_returns)
                entropy_loss = -entropy.mean()
                
                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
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
# DATA LOADER (silhouettes RÉELLES)
# =============================================================================

class RealDataLoader:
    """
    Charge les données RÉELLES du dataset.
    
    Pour chaque asset:
    1. Charge les 6 silhouettes PNG réelles
    2. Charge les voxels GT
    3. Utilise N1 pour prédire l'OBB
    """
    
    VIEW_NAMES = ['front', 'back', 'left', 'right', 'top', 'bottom']
    
    def __init__(
        self, 
        data_dir: str, 
        n1_model: N1Policy,
        voxel_resolution: int = 32,
        device: str = 'cpu'
    ):
        self.data_dir = Path(data_dir)
        self.n1_model = n1_model
        self.voxel_resolution = voxel_resolution
        self.device = device
        self.asset_paths = self._find_assets()
        self.current_idx = 0
        
        print(f"[RealDataLoader] Found {len(self.asset_paths)} assets in {data_dir}")
    
    def _find_assets(self) -> List[Path]:
        """Find all asset directories."""
        if not self.data_dir.exists():
            print(f"Warning: Data directory not found: {self.data_dir}")
            return []
        
        assets = [p for p in self.data_dir.iterdir() if p.is_dir()]
        assets = sorted(assets)
        return assets
    
    def load_single(self) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """
        Charge un asset réel et calcule l'OBB via N1.
        
        Returns:
            silhouettes: (6, 64, 64) silhouettes réelles
            voxels: (D, H, W) voxels GT
            obb: dict avec center, extents, rotation
        """
        if not self.asset_paths:
            raise ValueError("No assets found! Check data_dir path.")
        
        asset_path = self.asset_paths[self.current_idx % len(self.asset_paths)]
        self.current_idx += 1
        
        res = self.voxel_resolution
        
        # === 1. Charger les voxels GT ===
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
            raise ValueError(f"No voxel data found for {asset_path.name}")
        
        # Resize si nécessaire
        if voxels.shape[0] != res:
            import torch.nn.functional as F
            voxels_t = torch.from_numpy(voxels).unsqueeze(0).unsqueeze(0)
            voxels_t = F.interpolate(voxels_t, size=(res, res, res), mode='nearest')
            voxels = voxels_t.squeeze().numpy()
        
        # === 2. Charger les silhouettes RÉELLES (PNG) ===
        sil_dir = asset_path / 'silhouettes'
        silhouettes = np.zeros((6, 64, 64), dtype=np.float32)
        
        for i, name in enumerate(self.VIEW_NAMES):
            sil_path = sil_dir / f'{name}.png'
            if sil_path.exists():
                img = Image.open(sil_path).convert('L').resize((64, 64))
                silhouettes[i] = (np.array(img) / 255.0 > 0.5).astype(np.float32)
            else:
                # Fallback: projection depuis voxels
                print(f"  Warning: {sil_path} not found, using projection fallback")
                if i < 2:  # front/back
                    silhouettes[i] = voxels.max(axis=2)
                elif i < 4:  # left/right
                    silhouettes[i] = voxels.max(axis=0)
                else:  # top/bottom
                    silhouettes[i] = voxels.max(axis=1)
        
        # === 3. Utiliser N1 pour prédire l'OBB ===
        with torch.no_grad():
            obb = self.n1_model.predict_obb(
                silhouettes, 
                voxels, 
                max_steps=50, 
                device=self.device
            )
        
        return silhouettes, voxels, obb
    
    def __len__(self):
        return len(self.asset_paths)


# =============================================================================
# ENVIRONNEMENT N2 MODIFIÉ (avec OBB de N1)
# =============================================================================

class N2EnvWithN1(N2SculptorEnv):
    """
    Environnement N2 qui utilise la sortie de N1.
    
    Le Visual Hull initial est intersecté avec l'OBB prédit par N1.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.current_obb = None
        self.current_obb_mask = None
    
    def load_asset_with_obb(
        self,
        silhouettes: np.ndarray,
        voxels: np.ndarray,
        obb: Dict[str, np.ndarray]
    ):
        """Charge un asset avec l'OBB prédit par N1."""
        self.current_obb = obb
        self.current_obb_mask = create_obb_mask(obb, self.full_res)
        
        # Appel parent
        self.load_asset(silhouettes, voxels)
    
    def reset(self, seed=None, options=None):
        """Reset avec masquage par l'OBB."""
        obs, info = super().reset(seed=seed, options=options)
        
        # Intersect Visual Hull avec OBB mask
        if self.current_obb_mask is not None:
            obb_mask_t = torch.from_numpy(self.current_obb_mask).float().to(self.device)
            
            # Resize si nécessaire
            if obb_mask_t.shape[0] != self.current_state.shape[0]:
                import torch.nn.functional as F
                obb_mask_t = F.interpolate(
                    obb_mask_t.unsqueeze(0).unsqueeze(0),
                    size=self.current_state.shape,
                    mode='nearest'
                ).squeeze()
            
            # Intersection: VH ∩ OBB
            self.current_state = self.current_state * obb_mask_t
            
            # Mettre à jour la boundary mask
            self._update_boundary_mask()
            
            # Recalculer les stats
            from core.geometry.visual_hull import compute_visual_hull_stats
            stats = compute_visual_hull_stats(self.current_state, self.gt_voxels)
            info['initial_iou'] = stats['iou']
            info['obb_applied'] = True
        
        return self._get_observation(), info
    
    def get_obb_params_flat(self) -> np.ndarray:
        """Retourne les paramètres OBB aplatis (9,)."""
        if self.current_obb is None:
            return np.zeros(9, dtype=np.float32)
        
        return np.concatenate([
            self.current_obb['center'],
            self.current_obb['extents'],
            self.current_obb['rotation']
        ]).astype(np.float32)


# =============================================================================
# TRAINING LOOP
# =============================================================================

def train_n2_with_n1(
    n1_checkpoint: str,
    data_dir: str,
    output_dir: str = 'outputs/n2_with_n1',
    n_timesteps: int = 50000,
    n_steps_per_update: int = 64,
    device: str = 'auto',
    seed: int = 42,
    log_interval: int = 5
):
    """
    Entraîne N2 avec la sortie de N1 sur des données réelles.
    """
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"\n{'='*70}")
    print("TAWRA N2 Training avec sortie N1")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"N1 Checkpoint: {n1_checkpoint}")
    print(f"Data: {data_dir}")
    print(f"Timesteps: {n_timesteps}")
    
    # Seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Output dir
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # === 1. Charger le modèle N1 entraîné ===
    print("\n[1/4] Chargement du modèle N1...")
    n1_policy = N1Policy()
    checkpoint = torch.load(n1_checkpoint, map_location=device, weights_only=False)
    
    # Gérer les différents formats de checkpoint
    if 'policy_state_dict' in checkpoint:
        n1_policy.load_state_dict(checkpoint['policy_state_dict'])
    elif 'state_dict' in checkpoint:
        n1_policy.load_state_dict(checkpoint['state_dict'])
    else:
        n1_policy.load_state_dict(checkpoint)
    
    n1_policy.to(device)
    n1_policy.eval()
    print(f"  ✓ N1 chargé (coverage best: {checkpoint.get('best_coverage', 'N/A')})")
    
    # === 2. Initialiser le loader avec données réelles ===
    print("\n[2/4] Initialisation du loader...")
    voxel_res = 32
    loader = RealDataLoader(
        data_dir=data_dir,
        n1_model=n1_policy,
        voxel_resolution=voxel_res,
        device=device
    )
    print(f"  ✓ {len(loader)} assets trouvés")
    
    # === 3. Initialiser l'environnement N2 ===
    print("\n[3/4] Initialisation de l'environnement N2...")
    config = SculptorConfig(
        voxel_resolution=voxel_res,
        coarse_resolution=16,
        use_coarse_to_fine=False,  # Désactivé pour simplifier
        use_boundary_mask=True,
        max_steps_per_episode=200,
        actions_per_step=16
    )
    
    env = N2EnvWithN1(config=config, device=device)
    
    # === 4. Initialiser la politique N2 ===
    print("\n[4/4] Initialisation de la politique N2...")
    policy = N2Policy(
        max_valid_voxels=voxel_res ** 2 * 10,
        actions_per_step=config.actions_per_step
    )
    
    trainer = N2PPOTrainer(
        policy, 
        device=device, 
        entropy_coef=0.05,
        lr=1e-4,
        n_epochs=6
    )
    
    # Métriques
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
    best_iou = 0.0
    
    # Charger le premier asset
    print("\n[Début] Chargement du premier asset...")
    silhouettes, voxels, obb = loader.load_single()
    env.load_asset_with_obb(silhouettes, voxels, obb)
    current_obb_flat = env.get_obb_params_flat()
    
    print(f"  OBB prédit: center={obb['center']}, extents={obb['extents']}")
    print(f"\n{'='*70}")
    print("Démarrage de l'entraînement...")
    print(f"{'='*70}\n")
    
    while total_steps < n_timesteps:
        # Reset
        obs, info = env.reset()
        if total_steps == 0:
            print(f"Initial IoU (avec OBB): {info.get('initial_iou', 0):.3f}")
        
        # Rollout buffer
        rollout = {
            'voxels': [],
            'boundary_masks': [],
            'silhouettes': [],
            'obb_params': [],
            'action_masks': [],
            'actions': [],
            'log_probs': [],
            'rewards': [],
            'values': [],
            'dones': []
        }
        
        episode_reward = 0
        
        for step in range(n_steps_per_update):
            # Tenseurs
            voxels_t = torch.from_numpy(obs['voxels']).float().unsqueeze(0).to(device)
            mask_t = torch.from_numpy(obs['boundary_mask']).float().unsqueeze(0).to(device)
            sil_t = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device)
            obb_t = torch.from_numpy(current_obb_flat).float().unsqueeze(0).to(device)
            
            # Action mask
            action_mask = np.zeros(policy.max_valid_voxels, dtype=bool)
            num_valid = obs['num_valid'][0]
            action_mask[:num_valid] = True
            action_mask_t = torch.from_numpy(action_mask).unsqueeze(0).to(device)
            
            # Action
            with torch.no_grad():
                actions, log_probs, value = policy.get_action(
                    voxels_t, mask_t, sil_t, obb_t, action_mask_t, num_valid
                )
            
            actions_np = actions.cpu().numpy()
            
            # Step
            next_obs, reward, terminated, truncated, step_info = env.step(actions_np)
            done = terminated or truncated
            
            # Store
            rollout['voxels'].append(obs['voxels'])
            rollout['boundary_masks'].append(obs['boundary_mask'])
            rollout['silhouettes'].append(obs['silhouettes'])
            rollout['obb_params'].append(current_obb_flat)
            rollout['action_masks'].append(action_mask)
            rollout['actions'].append(actions_np)
            rollout['log_probs'].append(log_probs.sum().item())
            rollout['rewards'].append(reward)
            rollout['values'].append(value.item())
            rollout['dones'].append(done)
            
            episode_reward += reward
            total_steps += 1
            
            # Log périodique
            if time.time() - last_log_time > 5:
                print(f"  Step {total_steps}: iou={step_info.get('iou', 0):.3f}, "
                      f"reward={reward:.2f}, precision={step_info.get('precision', 0):.2%}")
                last_log_time = time.time()
            
            if done:
                final_iou = step_info.get('iou', 0)
                metrics_history['rewards'].append(episode_reward)
                metrics_history['iou'].append(final_iou)
                metrics_history['precision'].append(step_info.get('precision', 0))
                metrics_history['delta_iou'].append(step_info.get('delta_iou', 0))
                n_episodes += 1
                
                # Sauvegarder le meilleur modèle
                if final_iou > best_iou:
                    best_iou = final_iou
                    torch.save({
                        'policy_state_dict': policy.state_dict(),
                        'best_iou': final_iou,
                        'episode': n_episodes
                    }, output_path / 'n2_best.pt')
                    print(f"\n*** Nouveau Best IoU: {final_iou:.4f} (Episode {n_episodes}) ***\n")
                
                # Charger nouvel asset
                silhouettes, voxels, obb = loader.load_single()
                env.load_asset_with_obb(silhouettes, voxels, obb)
                current_obb_flat = env.get_obb_params_flat()
                obs, _ = env.reset()
                episode_reward = 0
            else:
                obs = next_obs
        
        # GAE
        with torch.no_grad():
            voxels_t = torch.from_numpy(obs['voxels']).float().unsqueeze(0).to(device)
            mask_t = torch.from_numpy(obs['boundary_mask']).float().unsqueeze(0).to(device)
            sil_t = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device)
            obb_t = torch.from_numpy(current_obb_flat).float().unsqueeze(0).to(device)
            action_mask = np.zeros(policy.max_valid_voxels, dtype=bool)
            action_mask[:obs['num_valid'][0]] = True
            action_mask_t = torch.from_numpy(action_mask).unsqueeze(0).to(device)
            
            _, next_value = policy(voxels_t, mask_t, sil_t, obb_t, action_mask_t)
            next_value = next_value.item()
        
        advantages, returns = trainer.compute_gae(
            np.array(rollout['rewards']),
            np.array(rollout['values']),
            np.array(rollout['dones']),
            next_value
        )
        
        # Buffer
        rollout_buffer = {
            'voxels': np.array(rollout['voxels']),
            'boundary_masks': np.array(rollout['boundary_masks']),
            'silhouettes': np.array(rollout['silhouettes']),
            'obb_params': np.array(rollout['obb_params']),
            'action_masks': np.array(rollout['action_masks']),
            'actions': np.array(rollout['actions']),
            'log_probs': np.array(rollout['log_probs']),
            'advantages': advantages,
            'returns': returns
        }
        
        # PPO update
        update_metrics = trainer.update(rollout_buffer)
        metrics_history['loss'].append(update_metrics['loss'])
        
        # Log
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
                  f"Best: {best_iou:.3f} | "
                  f"FPS: {fps:.0f}")
    
    # Final
    total_time = time.time() - start_time
    
    print(f"\n{'='*70}")
    print("Entraînement terminé!")
    print(f"{'='*70}")
    print(f"Durée totale: {total_time/60:.1f} minutes")
    print(f"Episodes: {n_episodes}")
    print(f"Best IoU: {best_iou:.4f}")
    
    if metrics_history['iou']:
        final_iou = np.mean(metrics_history['iou'][-50:])
        print(f"IoU final (moy 50 derniers): {final_iou:.4f}")
    
    # Sauvegarder
    torch.save({
        'policy_state_dict': policy.state_dict(),
        'metrics': metrics_history,
        'best_iou': best_iou
    }, output_path / 'n2_final.pt')
    
    # Sauvegarder les métriques
    with open(output_path / 'training_metrics.json', 'w') as f:
        json.dump({
            'total_time_min': total_time / 60,
            'n_episodes': n_episodes,
            'n_timesteps': total_steps,
            'best_iou': best_iou,
            'final_iou_mean': float(np.mean(metrics_history['iou'][-50:])) if metrics_history['iou'] else 0
        }, f, indent=2)
    
    print(f"\nModèles sauvegardés dans: {output_path}")
    
    return metrics_history


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="TAWRA N2 Training avec sortie de N1"
    )
    parser.add_argument(
        '--n1_checkpoint',
        type=str,
        default='outputs/n1_stable/n1_final.pt',
        help='Chemin vers le checkpoint N1 entraîné'
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default='D:/TAWRA_Dataset_V2',
        help='Chemin vers le dataset avec silhouettes réelles'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='outputs/n2_with_n1',
        help='Dossier de sortie'
    )
    parser.add_argument(
        '--timesteps',
        type=int,
        default=50000,
        help='Nombre total de timesteps'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['cpu', 'cuda', 'auto'],
        help='Device à utiliser'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    
    args = parser.parse_args()
    
    train_n2_with_n1(
        n1_checkpoint=args.n1_checkpoint,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        n_timesteps=args.timesteps,
        device=args.device,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
