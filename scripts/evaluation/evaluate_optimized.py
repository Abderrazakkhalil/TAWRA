#!/usr/bin/env python
"""
Evaluate the N2 OPTIMIZED model from training run.

This uses the N2PolicyOptimized architecture (3-channel voxel input + OBB encoder)
which matches the checkpoint from train_n2_optimized.py.

Checkpoint: _archive/cleanup_20251223_192040/outputs/n2_final_v2/n2_best.pt
Architecture:
  - voxel_conv1/2/3: Conv3d(3→32→64→128) with BatchNorm, MaxPool
  - sil_encoder: Conv2d(6→32→64→128)
  - obb_encoder: Linear(9→64→64)
  - backbone: Linear(1600→512→256) with LayerNorm
  - actor: Linear(256→5000)
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple
import argparse
from scipy.ndimage import distance_transform_edt, binary_erosion

from src.data.dataset import TAWRADataset
from src.core.visual_hull import compute_visual_hull


# =============================================================================
# N2PolicyOptimized - MATCHES ARCHIVED CHECKPOINT
# =============================================================================

class N2PolicyOptimized(nn.Module):
    """
    Optimized N2 policy matching the archived checkpoint from train_n2_optimized.py.
    
    Key features:
    - 3-channel voxel input (voxels + boundary + surface_distance)
    - OBB encoder for orientation
    - backbone: 1600 → 512 → 256 with LayerNorm
    """
    
    def __init__(self, max_valid: int = 5000):
        super().__init__()
        self.max_valid = max_valid
        
        # 3D CNN for voxels (3 channels: voxels + boundary + surface_dist)
        self.voxel_conv1 = nn.Sequential(
            nn.Conv3d(3, 32, 3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(2)  # 32 -> 16
        )
        self.voxel_conv2 = nn.Sequential(
            nn.Conv3d(32, 64, 3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(2)  # 16 -> 8
        )
        self.voxel_conv3 = nn.Sequential(
            nn.Conv3d(64, 128, 3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(2)  # -> 2x2x2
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
        
        # Combined features: 128*8 + 128*4 + 64 = 1024 + 512 + 64 = 1600
        combined_size = 1600
        
        # Shared backbone
        self.backbone = nn.Sequential(
            nn.Linear(combined_size, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU()
        )
        
        # Actor head
        self.actor = nn.Linear(256, max_valid)
        
        # Critic head
        self.critic = nn.Linear(256, 1)
    
    def forward(self, obs: Dict, valid_count: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass."""
        voxels = obs['voxels']  # (B, 3, D, D, D)
        silhouettes = obs['silhouettes']  # (B, 6, H, W)
        obb_params = obs['obb_params']  # (B, 9)
        
        # Ensure batch dimension
        if voxels.dim() == 4:
            voxels = voxels.unsqueeze(0)
        if silhouettes.dim() == 3:
            silhouettes = silhouettes.unsqueeze(0)
        if obb_params.dim() == 1:
            obb_params = obb_params.unsqueeze(0)
        
        # Encode voxels
        v = self.voxel_conv1(voxels)
        v = self.voxel_conv2(v)
        v = self.voxel_conv3(v)
        vox_feat = v.view(v.size(0), -1)  # 128*8 = 1024
        
        # Encode silhouettes
        s = self.sil_encoder(silhouettes)
        sil_feat = s.view(s.size(0), -1)  # 128*4 = 512
        
        # Encode OBB
        obb_feat = self.obb_encoder(obb_params)  # 64
        
        # Combine
        combined = torch.cat([vox_feat, sil_feat, obb_feat], dim=-1)
        
        # Backbone
        features = self.backbone(combined)
        
        # Actor output
        logits = self.actor(features)
        if valid_count is not None:
            logits[:, valid_count:] = float('-inf')
        
        # Critic output
        value = self.critic(features)
        
        return logits, value


# =============================================================================
# N1 Policy (for OBB computation) - MATCHES DEPLOYED CHECKPOINT
# =============================================================================

class N1Policy(nn.Module):
    """
    N1 Policy matching the deployed checkpoint architecture.
    
    Architecture:
    - conv: Conv2d(6→32→64→128→256) with stride 2
    - sil_fc: Linear(1024→256) with LayerNorm  
    - obb_encoder: Linear(9→64) with LayerNorm
    - backbone: Linear(320→128→128) with LayerNorm
    - actor_mean: Linear(128→9)
    - actor_log_std: Parameter(9)
    """
    
    def __init__(self):
        super().__init__()
        
        # 2D CNN for silhouettes
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2))
        )
        
        # Silhouette FC
        self.sil_fc = nn.Sequential(
            nn.Linear(1024, 256),
            nn.LayerNorm(256),
        )
        
        # OBB encoder (for iterative refinement)
        self.obb_encoder = nn.Sequential(
            nn.Linear(9, 64),
            nn.LayerNorm(64),
        )
        
        # Combined backbone: 256 + 64 = 320
        self.backbone = nn.Sequential(
            nn.Linear(320, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU()
        )
        
        # Gaussian policy outputs
        self.actor_mean = nn.Linear(128, 9)  # 3 center + 3 size + 3 rotation
        self.actor_log_std = nn.Parameter(torch.zeros(9))
        self.critic = nn.Linear(128, 1)
    
    def forward(self, silhouettes: torch.Tensor, obb_prev: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if silhouettes.dim() == 3:
            silhouettes = silhouettes.unsqueeze(0)
        
        # Encode silhouettes
        x = self.conv(silhouettes)
        x = x.view(x.size(0), -1)
        sil_feat = self.sil_fc(x)
        
        # OBB encoding (use zeros if not provided)
        if obb_prev is None:
            obb_prev = torch.zeros(silhouettes.size(0), 9, device=silhouettes.device)
        obb_feat = self.obb_encoder(obb_prev)
        
        # Combined features
        combined = torch.cat([sil_feat, obb_feat], dim=-1)
        features = self.backbone(combined)
        
        # Policy output
        obb_mean = self.actor_mean(features)
        value = self.critic(features)
        
        return obb_mean, value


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
# Environment
# =============================================================================

def get_boundary_voxels(voxels: np.ndarray) -> np.ndarray:
    """Get boundary (surface) voxels."""
    eroded = binary_erosion(voxels)
    boundary = voxels & ~eroded
    return boundary


class N2EvalEnvOptimized:
    """Evaluation environment matching train_n2_optimized.py."""
    
    def __init__(self, n1_model: N1Policy, resolution: int = 32, max_steps: int = 150):
        self.n1_model = n1_model
        self.resolution = resolution
        self.max_steps = max_steps
        self.device = 'cpu'
        
    def load_sample(self, silhouettes: np.ndarray, gt_voxels: np.ndarray):
        """Load a sample for evaluation."""
        self.silhouettes = silhouettes.astype(np.float32)
        self.gt_voxels = gt_voxels.astype(np.float32)
        
        # Resize GT voxels to training resolution (32)
        if gt_voxels.shape[0] != self.resolution:
            from scipy.ndimage import zoom
            scale = self.resolution / gt_voxels.shape[0]
            self.gt_voxels_scaled = zoom(gt_voxels, scale, order=0) > 0.5
        else:
            self.gt_voxels_scaled = gt_voxels > 0.5
        
        # Get OBB from N1
        sil_tensor = torch.from_numpy(silhouettes).float().unsqueeze(0)
        with torch.no_grad():
            self.obb_params, _ = self.n1_model(sil_tensor)
            self.obb_params = self.obb_params.squeeze(0).numpy()
        
        # Compute visual hull at training resolution
        sil_tensor = torch.from_numpy(silhouettes).float()
        vh_tensor = compute_visual_hull(sil_tensor, voxel_resolution=self.resolution)
        self.vh_voxels = vh_tensor.numpy() > 0.5
        
        # Start state is the visual hull
        self.current = self.vh_voxels.astype(np.float32).copy()
        self.steps = 0
        
        # Compute initial IoU
        self.initial_iou = self._compute_iou()
        
    def reset(self) -> Dict:
        """Reset to initial visual hull state."""
        self.current = self.vh_voxels.astype(np.float32).copy()
        self.steps = 0
        return self._get_obs()
    
    def _get_obs(self) -> Dict:
        """Get observation with 3 channels: voxels + boundary + surface_dist."""
        binary = self.current > 0.5
        
        # Boundary mask
        boundary = get_boundary_voxels(binary)
        
        # Surface distance
        if np.any(binary):
            surface_dist = distance_transform_edt(binary)
            surface_dist = surface_dist / (surface_dist.max() + 1e-6)
        else:
            surface_dist = np.zeros_like(self.current)
        
        # Stack 3 channels
        voxels_3ch = np.stack([
            self.current,
            boundary.astype(np.float32),
            surface_dist.astype(np.float32)
        ], axis=0)  # (3, D, D, D)
        
        # Get valid indices (boundary voxels)
        valid_indices = np.where(boundary.flatten())[0]
        
        return {
            'voxels': voxels_3ch,
            'silhouettes': self.silhouettes,
            'obb_params': self.obb_params,
            'valid_indices': valid_indices,
            'n_valid': len(valid_indices)
        }
    
    def step(self, action_indices: np.ndarray) -> Tuple[Dict, float, bool, Dict]:
        """Execute carving actions."""
        obs = self._get_obs()
        valid_indices = obs['valid_indices']
        
        # Map action indices to voxel positions
        for idx in action_indices:
            if idx < len(valid_indices):
                flat_idx = valid_indices[idx]
                pos = np.unravel_index(flat_idx, self.current.shape)
                self.current[pos] = 0.0
        
        self.steps += 1
        done = self.steps >= self.max_steps or obs['n_valid'] <= 0
        
        new_obs = self._get_obs()
        iou = self._compute_iou()
        
        info = {'iou': iou, 'n_valid': new_obs['n_valid']}
        return new_obs, 0.0, done, info
    
    def _compute_iou(self) -> float:
        """Compute IoU with ground truth (at training resolution)."""
        pred = self.current > 0.5
        gt = self.gt_voxels_scaled > 0.5
        
        intersection = np.sum(pred & gt)
        union = np.sum(pred | gt)
        
        if union == 0:
            return 1.0 if intersection == 0 else 0.0
        return float(intersection) / float(union)


# =============================================================================
# Main Evaluation
# =============================================================================

def evaluate(args):
    """Run evaluation with optimized model."""
    print("=" * 70)
    print("TAWRA N2 OPTIMIZED MODEL EVALUATION")
    print("=" * 70)
    print(f"N1 Checkpoint: {args.n1_checkpoint}")
    print(f"N2 Checkpoint: {args.n2_checkpoint}")
    print(f"Data: {args.data_dir}")
    print(f"Samples: {args.n_samples}")
    print("=" * 70)
    
    device = 'cpu'
    
    # Load N1
    n1_model = load_n1(args.n1_checkpoint, device)
    print("✓ N1 loaded (frozen)")
    
    # Load N2 checkpoint
    ckpt = torch.load(args.n2_checkpoint, map_location=device, weights_only=False)
    print(f"Checkpoint IoU: {ckpt.get('best_iou', 'N/A')}")
    print(f"Checkpoint Steps: {ckpt.get('total_steps', 'N/A')}")
    
    # Create policy with matching architecture
    policy = N2PolicyOptimized(max_valid=5000)
    policy.load_state_dict(ckpt['policy_state_dict'])
    policy.eval()
    print("✓ N2 loaded (N2PolicyOptimized)")
    
    # Load dataset
    dataset = TAWRADataset(args.data_dir, split='test')
    print(f"✓ Dataset: {len(dataset)} test samples")
    
    # Create environment with N1 integration
    env = N2EvalEnvOptimized(n1_model, resolution=32, max_steps=150)
    
    # Evaluate
    n_samples = min(args.n_samples, len(dataset))
    results = []
    
    print("\nEvaluating...")
    for i in range(n_samples):
        sil, vox = dataset[i]
        
        # Convert to numpy
        silhouettes = sil.numpy() if hasattr(sil, 'numpy') else np.array(sil)
        gt_voxels = vox.numpy() if hasattr(vox, 'numpy') else np.array(vox)
        
        # Load and reset
        env.load_sample(silhouettes, gt_voxels)
        obs = env.reset()
        
        vh_iou = env.initial_iou
        
        # Run N2 sculpting
        done = False
        while not done and obs['n_valid'] > 0:
            # Prepare observation tensors
            voxels_t = torch.from_numpy(obs['voxels']).float().unsqueeze(0)
            sil_t = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0)
            obb_t = torch.from_numpy(obs['obb_params']).float().unsqueeze(0)
            
            obs_dict = {
                'voxels': voxels_t,
                'silhouettes': sil_t,
                'obb_params': obb_t
            }
            
            with torch.no_grad():
                logits, _ = policy(obs_dict, obs['n_valid'])
                probs = F.softmax(logits[:, :obs['n_valid']], dim=-1)
                
                # Sample actions (8 per step like training)
                n_actions = min(8, obs['n_valid'])
                if n_actions > 0:
                    actions = torch.multinomial(probs.squeeze(0), n_actions, replacement=False)
                    actions = actions.cpu().numpy()
                else:
                    break
            
            obs, _, done, info = env.step(actions)
        
        final_iou = env._compute_iou()
        
        results.append({
            'vh_iou': vh_iou,
            'final_iou': final_iou,
            'improvement': final_iou - vh_iou
        })
        
        status = "✓" if final_iou > vh_iou else "⚠" if final_iou >= vh_iou * 0.95 else "✗"
        print(f"  [{i+1:3d}/{n_samples}] VH: {vh_iou:.3f} → N2: {final_iou:.3f} ({final_iou-vh_iou:+.3f}) {status}")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    vh_ious = [r['vh_iou'] for r in results]
    final_ious = [r['final_iou'] for r in results]
    improvements = [r['improvement'] for r in results]
    
    print(f"Visual Hull IoU: {np.mean(vh_ious):.3f} ± {np.std(vh_ious):.3f}")
    print(f"N2 Final IoU:    {np.mean(final_ious):.3f} ± {np.std(final_ious):.3f}")
    print(f"Improvement:     {np.mean(improvements):+.3f} ± {np.std(improvements):.3f}")
    
    n_improved = sum(1 for r in results if r['improvement'] > 0.01)
    n_same = sum(1 for r in results if abs(r['improvement']) <= 0.01)
    n_worse = sum(1 for r in results if r['improvement'] < -0.01)
    
    print(f"\nImproved: {n_improved}/{n_samples} | Same: {n_same}/{n_samples} | Worse: {n_worse}/{n_samples}")
    print("=" * 70)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate N2 Optimized model')
    parser.add_argument('--n1_checkpoint', type=str, default='models/deployment/n1_best.pt',
                        help='Path to N1 checkpoint')
    parser.add_argument('--n2_checkpoint', type=str, 
                        default='_archive/cleanup_20251223_192040/outputs/n2_final_v2/n2_best.pt',
                        help='Path to N2 checkpoint')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to TAWRA dataset')
    parser.add_argument('--n_samples', type=int, default=20,
                        help='Number of samples to evaluate')
    
    args = parser.parse_args()
    evaluate(args)
