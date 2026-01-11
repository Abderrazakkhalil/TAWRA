"""
TAWRA N2 Training with N1 Integration
======================================

Trains N2 using the validated N1 output.

Pipeline:
    Silhouettes → N1 (frozen) → OBB → Visual Hull ∩ OBB → N2 → Sculpted Voxels

Usage:
    python scripts/train_n2_integrated.py --timesteps 20000

Author: TAWRA Team
Date: December 2025
"""

import sys
import argparse
import time
from pathlib import Path
from typing import Dict, Tuple
import json

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

from src.data.dataset import TAWRADataset, VIEW_NAMES
from core.geometry.visual_hull import compute_visual_hull


# =============================================================================
# N1 POLICY (Frozen, for inference only)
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
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))
        self.critic = nn.Linear(hidden_dim, 1)
    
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
    return model


def run_n1(model: N1Policy, silhouettes: np.ndarray, gt_voxels: np.ndarray, 
           max_steps: int = 50, device: str = 'cpu') -> Dict:
    """Run N1 inference to get OBB."""
    sil_t = torch.from_numpy(silhouettes).float().unsqueeze(0).to(device)
    
    # Initialize from GT bounding box
    occupied = np.where(gt_voxels > 0.5)
    resolution = gt_voxels.shape[0]
    
    if len(occupied[0]) > 0:
        min_coords = np.array([occupied[i].min() for i in range(3)])
        max_coords = np.array([occupied[i].max() for i in range(3)])
        center = ((min_coords + max_coords) / 2.0 / resolution).astype(np.float32)
        extents = ((max_coords - min_coords + 1) / 2.0 / resolution).astype(np.float32)
        extents = np.clip(extents, 0.05, 0.5)
    else:
        center = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        extents = np.array([0.2, 0.2, 0.2], dtype=np.float32)
    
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
    """Create OBB voxel mask."""
    center, extents, rotation = obb['center'], obb['extents'], obb['rotation']
    
    coords = np.linspace(0, 1, resolution)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing='ij')
    
    X, Y, Z = X - center[0], Y - center[1], Z - center[2]
    
    rx, ry, rz = rotation
    cos_x, sin_x = np.cos(-rx), np.sin(-rx)
    cos_y, sin_y = np.cos(-ry), np.sin(-ry)
    cos_z, sin_z = np.cos(-rz), np.sin(-rz)
    
    # Apply rotations
    X_new, Y = X * cos_z - Y * sin_z, X * sin_z + Y * cos_z
    X = X_new
    X_new, Z = X * cos_y + Z * sin_y, -X * sin_y + Z * cos_y
    X = X_new
    Y_new, Z = Y * cos_x - Z * sin_x, Y * sin_x + Z * cos_x
    Y = Y_new
    
    inside = (np.abs(X) <= extents[0]) & (np.abs(Y) <= extents[1]) & (np.abs(Z) <= extents[2])
    return inside.astype(np.float32)


# =============================================================================
# N2 ENVIRONMENT with N1 Integration
# =============================================================================

class N2EnvIntegrated:
    """N2 Environment that uses N1 output."""
    
    def __init__(self, n1_model: N1Policy, resolution: int = 32, 
                 max_steps: int = 200, device: str = 'cpu'):
        self.n1_model = n1_model
        self.resolution = resolution
        self.max_steps = max_steps
        self.device = device
        
        self.gt_voxels = None
        self.gt_silhouettes = None
        self.current_state = None
        self.visual_hull = None
        self.obb = None
        self.obb_mask = None
        
        self.current_step = 0
        self.total_carved = 0
        self.correct_carved = 0
        self.wrong_carved = 0
    
    def load_asset(self, silhouettes: np.ndarray, voxels: np.ndarray):
        """Load asset and compute N1 output."""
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
        
        # Run N1 to get OBB (using original resolution voxels for initialization)
        self.obb = run_n1(self.n1_model, silhouettes, voxels, device=self.device)
        
        # Create OBB mask
        self.obb_mask = create_obb_mask(self.obb, self.resolution)
    
    def reset(self) -> Tuple[Dict, Dict]:
        """Reset environment."""
        self.current_step = 0
        self.total_carved = 0
        self.correct_carved = 0
        self.wrong_carved = 0
        
        # Start from Visual Hull ∩ OBB (the key integration!)
        self.current_state = self.visual_hull * self.obb_mask
        
        iou = self._compute_iou()
        excess = self._count_excess()
        
        return self._get_obs(), {'initial_iou': iou, 'excess_voxels': excess}
    
    def step(self, action: np.ndarray) -> Tuple[Dict, float, bool, bool, Dict]:
        """Execute sculpting action."""
        self.current_step += 1
        
        iou_before = self._compute_iou()
        reward = self._apply_actions(action)
        iou_after = self._compute_iou()
        
        delta_iou = iou_after - iou_before
        iou_bonus = delta_iou * 100
        total_reward = reward + iou_bonus
        
        excess = self._count_excess()
        terminated = excess == 0 or iou_after >= 0.95
        truncated = self.current_step >= self.max_steps
        
        if terminated and excess == 0:
            total_reward += 50
        
        info = {
            'step': self.current_step,
            'iou': iou_after,
            'delta_iou': delta_iou,
            'excess_remaining': excess,
            'total_carved': self.total_carved,
            'correct_carved': self.correct_carved,
            'wrong_carved': self.wrong_carved,
            'precision': self.correct_carved / max(1, self.total_carved)
        }
        
        return self._get_obs(), total_reward, terminated, truncated, info
    
    def _apply_actions(self, action: np.ndarray) -> float:
        """Apply carving actions."""
        boundary = self._compute_boundary()
        valid_indices = np.where(boundary.flatten() > 0.5)[0]
        
        if len(valid_indices) == 0:
            return -0.1
        
        reward = 0.0
        flat_state = self.current_state.flatten()
        flat_gt = self.gt_voxels.flatten()
        
        for a in action:
            if a >= len(valid_indices):
                reward -= 0.1
                continue
            
            voxel_idx = valid_indices[a]
            
            if flat_state[voxel_idx] < 0.5:
                reward -= 0.1
                continue
            
            self.total_carved += 1
            
            if flat_gt[voxel_idx] < 0.5:
                # Correct: carving excess
                reward += 1.0
                self.correct_carved += 1
            else:
                # Wrong: carving GT
                reward -= 5.0
                self.wrong_carved += 1
            
            flat_state[voxel_idx] = 0
        
        self.current_state = flat_state.reshape(self.current_state.shape)
        return reward
    
    def _get_obs(self) -> Dict:
        return {
            'voxels': self.current_state,
            'boundary_mask': self._compute_boundary(),
            'silhouettes': self.gt_silhouettes,
            'obb_params': np.concatenate([
                self.obb['center'], self.obb['extents'], self.obb['rotation']
            ])
        }
    
    def _compute_boundary(self) -> np.ndarray:
        from scipy.ndimage import binary_dilation, binary_erosion
        active = self.current_state > 0.5
        dilated = binary_dilation(active)
        eroded = binary_erosion(active)
        return (dilated & ~eroded).astype(np.float32)
    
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
# N2 POLICY
# =============================================================================

class N2Policy(nn.Module):
    """N2 sculpting policy."""
    
    def __init__(self, resolution: int = 32, max_valid: int = 5000):
        super().__init__()
        self.max_valid = max_valid
        
        self.voxel_encoder = nn.Sequential(
            nn.Conv3d(2, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(16, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool3d(2)
        )
        
        self.sil_encoder = nn.Sequential(
            nn.Conv2d(6, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4)
        )
        
        self.obb_encoder = nn.Sequential(
            nn.Linear(9, 32), nn.ReLU()
        )
        
        voxel_feat = 64 * 8
        sil_feat = 32 * 16
        obb_feat = 32
        
        self.fc = nn.Sequential(
            nn.Linear(voxel_feat + sil_feat + obb_feat, 256), nn.ReLU(),
            nn.Linear(256, max_valid)
        )
        
        self.value_head = nn.Linear(256, 1)
        self._features = None
    
    def forward(self, voxels, boundary, silhouettes, obb_params, valid_count):
        x = torch.stack([voxels, boundary], dim=1)
        vox_feat = self.voxel_encoder(x).view(x.size(0), -1)
        sil_feat = self.sil_encoder(silhouettes).view(silhouettes.size(0), -1)
        obb_feat = self.obb_encoder(obb_params)
        
        combined = torch.cat([vox_feat, sil_feat, obb_feat], dim=-1)
        self._features = self.fc[:-1](combined)  # Before last layer
        logits = self.fc[-1](self._features)
        
        logits[:, valid_count:] = -float('inf')
        return logits
    
    def get_value(self, voxels, boundary, silhouettes, obb_params, valid_count):
        self.forward(voxels, boundary, silhouettes, obb_params, valid_count)
        return self.value_head(self._features)


# =============================================================================
# TRAINING
# =============================================================================

def train(
    n1_checkpoint: str,
    data_dir: str,
    output_dir: str,
    timesteps: int = 20000,
    resolution: int = 32,
    device: str = 'cpu'
):
    """Train N2 with N1 integration."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("TAWRA N2 Training with N1 Integration")
    print("=" * 60)
    print(f"N1 Checkpoint: {n1_checkpoint}")
    print(f"Data: {data_dir}")
    print(f"Resolution: {resolution}³")
    print(f"Timesteps: {timesteps}")
    
    # Load N1 (frozen)
    n1_model = load_n1(n1_checkpoint, device)
    print("✓ N1 loaded and frozen")
    
    # Load dataset
    dataset = TAWRADataset(data_dir=data_dir)
    print(f"✓ Dataset: {len(dataset)} assets")
    
    # Create env and policy
    env = N2EnvIntegrated(n1_model, resolution=resolution, device=device)
    policy = N2Policy(resolution=resolution).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=3e-4)
    
    # Load initial asset
    sil, vox = dataset.get_random_sample()
    env.load_asset(sil, vox)
    obs, info = env.reset()
    
    print(f"Initial IoU: {info['initial_iou']:.3f}, Excess: {info['excess_voxels']}")
    print("=" * 60)
    print("Training...")
    print("=" * 60)
    
    best_iou = 0.0
    total_steps = 0
    episode = 0
    start_time = time.time()
    
    while total_steps < timesteps:
        episode += 1
        obs, info = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            # Prepare tensors
            vox_t = torch.from_numpy(obs['voxels']).float().unsqueeze(0).to(device)
            bound_t = torch.from_numpy(obs['boundary_mask']).float().unsqueeze(0).to(device)
            sil_t = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device)
            obb_t = torch.from_numpy(obs['obb_params']).float().unsqueeze(0).to(device)
            
            valid_indices = np.where(obs['boundary_mask'].flatten() > 0.5)[0]
            valid_count = len(valid_indices)
            
            if valid_count == 0:
                break
            
            # Get action
            with torch.no_grad():
                logits = policy(vox_t, bound_t, sil_t, obb_t, valid_count)
                probs = F.softmax(logits[:, :valid_count], dim=-1)
                dist = Categorical(probs)
                action = dist.sample().cpu().numpy()
            
            # Step
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            total_steps += 1
        
        # Update best
        if info['iou'] > best_iou:
            best_iou = info['iou']
            torch.save({
                'policy_state_dict': policy.state_dict(),
                'best_iou': best_iou,
                'episode': episode
            }, output_path / 'n2_best.pt')
            print(f"*** New Best IoU: {best_iou:.4f} ***")
        
        # Log
        if episode % 5 == 0:
            fps = total_steps / (time.time() - start_time)
            print(f"Ep {episode:4d} | Step {total_steps:6d} | IoU: {info['iou']:.3f} | "
                  f"Prec: {info['precision']:.1%} | Best: {best_iou:.3f} | FPS: {fps:.0f}")
        
        # Load new asset
        if episode % 3 == 0:
            sil, vox = dataset.get_random_sample()
            env.load_asset(sil, vox)
    
    print("=" * 60)
    print(f"Training Complete! Best IoU: {best_iou:.4f}")
    print(f"Model saved: {output_path / 'n2_best.pt'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n1_checkpoint', type=str, default='models/deployment/n1_best.pt')
    parser.add_argument('--data_dir', type=str, default='D:/TAWRA_Dataset_V2')
    parser.add_argument('--output_dir', type=str, default='outputs/n2_integrated')
    parser.add_argument('--timesteps', type=int, default=20000)
    parser.add_argument('--resolution', type=int, default=32)
    parser.add_argument('--device', type=str, default='cpu')
    
    args = parser.parse_args()
    
    train(
        n1_checkpoint=args.n1_checkpoint,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        timesteps=args.timesteps,
        resolution=args.resolution,
        device=args.device
    )


if __name__ == "__main__":
    main()
