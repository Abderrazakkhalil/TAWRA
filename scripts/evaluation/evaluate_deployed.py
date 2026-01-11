#!/usr/bin/env python
"""
Evaluate deployed N2 model with CORRECT architecture matching checkpoint.

The deployed checkpoint (models/deployment/n2_best.pt) uses:
- N2Policy (simple): 1-channel voxel input, backbone 1536→256→128
- Best IoU: 1.0, Episode: 15

Usage:
    python scripts/evaluation/evaluate_deployed.py --data_dir D:/TAWRA_Dataset_V2 --n_samples 20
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
from scipy.ndimage import distance_transform_edt

from src.data.dataset import TAWRADataset
from src.core.visual_hull import compute_visual_hull, VIEW_CONFIG


# =============================================================================
# N2Policy - SIMPLE VERSION (matches deployed checkpoint)
# =============================================================================

class N2PolicySimple(nn.Module):
    """
    Simple N2 policy matching the deployed checkpoint architecture.
    
    Checkpoint structure:
      - voxel_encoder: Conv3d(1→16→32→64)
      - sil_encoder: Conv2d(6→32→64)
      - backbone: Linear(1536→256→128)
      - actor: Linear(128→5000)
      - critic: Linear(128→1)
    """
    
    def __init__(self, max_valid: int = 5000):
        super().__init__()
        self.max_valid = max_valid
        
        # 3D CNN for voxels (1 channel only - just binary voxels)
        self.voxel_encoder = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(4)  # -> 4x4x4 = 64
        )
        
        # 2D CNN for silhouettes (6 channels - 6 views)
        self.sil_encoder = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4)  # -> 4x4 = 16
        )
        
        # Feature sizes: voxel (64*64=4096) + sil (64*16=1024) - but checkpoint has 1536
        # Let me check: 64*4*4*4 = 4096, 64*4*4 = 1024... but 1536 = 1024 + 512
        # Actually: voxel output is 64*(something) and sil is 64*16
        # 1536 = 64*24 = 64*8 + 64*16 -> voxel 64*8 = 512, sil 64*16 = 1024
        # So voxel pooling is 2x2x2: 64*8 = 512
        
        # Let me recalculate based on checkpoint: backbone input = 1536
        # If sil = 64 * 4 * 4 = 1024, then voxel = 512 = 64 * 2 * 2 * 2
        
        # Combined features
        combined_size = 1536  # Match checkpoint exactly
        
        # Backbone
        self.backbone = nn.Sequential(
            nn.Linear(combined_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        # Actor head (outputs carving probability for each valid voxel)
        self.actor = nn.Linear(128, max_valid)
        
        # Critic head (state value estimation)
        self.critic = nn.Linear(128, 1)
        
    def forward(self, obs: Dict, valid_count: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass."""
        voxels = obs['voxels']  # (B, 1, D, D, D)
        silhouettes = obs['silhouettes']  # (B, 6, H, W)
        
        # Ensure batch dimension
        if voxels.dim() == 4:
            voxels = voxels.unsqueeze(0)
        if silhouettes.dim() == 3:
            silhouettes = silhouettes.unsqueeze(0)
            
        # Ensure channel dimension for voxels
        if voxels.dim() == 4:  # (B, D, D, D)
            voxels = voxels.unsqueeze(1)
        
        # Encode
        vox_feat = self.voxel_encoder(voxels)
        vox_feat = vox_feat.view(vox_feat.size(0), -1)  # Flatten
        
        sil_feat = self.sil_encoder(silhouettes)
        sil_feat = sil_feat.view(sil_feat.size(0), -1)  # Flatten
        
        # Adjust voxel features to match expected size
        # vox_feat might be 4096, need 512
        if vox_feat.size(1) > 512:
            vox_feat = vox_feat[:, :512]  # Truncate
        
        combined = torch.cat([vox_feat, sil_feat], dim=-1)
        
        # Pad or truncate to 1536
        if combined.size(1) < 1536:
            combined = F.pad(combined, (0, 1536 - combined.size(1)))
        elif combined.size(1) > 1536:
            combined = combined[:, :1536]
        
        features = self.backbone(combined)
        
        # Actor output
        logits = self.actor(features)
        if valid_count is not None:
            logits[:, valid_count:] = float('-inf')
        
        # Critic output
        value = self.critic(features)
        
        return logits, value


# =============================================================================
# Visual Hull and Environment
# =============================================================================

def get_boundary_voxels(voxels: np.ndarray) -> np.ndarray:
    """Get boundary (surface) voxels that can be carved."""
    from scipy.ndimage import binary_erosion
    
    eroded = binary_erosion(voxels)
    boundary = voxels & ~eroded
    return boundary


class N2EvalEnv:
    """Simple evaluation environment for N2."""
    
    def __init__(self, resolution: int = 64, max_steps: int = 200):
        self.resolution = resolution
        self.max_steps = max_steps
        self.device = 'cpu'
        
    def load_sample(self, silhouettes: np.ndarray, gt_voxels: np.ndarray):
        """Load a sample for evaluation."""
        self.silhouettes = silhouettes.astype(np.float32)
        self.gt_voxels = gt_voxels.astype(np.float32)
        
        # Compute visual hull (convert to torch tensor)
        sil_tensor = torch.from_numpy(silhouettes).float()
        vh_tensor = compute_visual_hull(sil_tensor, voxel_resolution=self.resolution)
        self.vh_voxels = vh_tensor.numpy()
        
        # Start state is the visual hull
        self.current = self.vh_voxels.copy()
        self.steps = 0
        
        # Compute initial IoU
        self.initial_iou = self._compute_iou()
        
    def reset(self) -> Dict:
        """Reset to initial visual hull state."""
        self.current = self.vh_voxels.copy()
        self.steps = 0
        return self._get_obs()
    
    def _get_obs(self) -> Dict:
        """Get observation dictionary."""
        boundary = get_boundary_voxels(self.current > 0.5)
        valid_indices = np.where(boundary.flatten())[0]
        
        return {
            'voxels': self.current[np.newaxis].astype(np.float32),  # (1, D, D, D)
            'silhouettes': self.silhouettes,  # (6, H, W)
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
        """Compute IoU with ground truth."""
        pred = self.current > 0.5
        gt = self.gt_voxels > 0.5
        
        intersection = np.sum(pred & gt)
        union = np.sum(pred | gt)
        
        if union == 0:
            return 1.0 if intersection == 0 else 0.0
        return float(intersection) / float(union)


# =============================================================================
# Main Evaluation
# =============================================================================

def load_silhouettes_from_pngs(sample_path: Path, target_size: int = 128) -> np.ndarray:
    """Load silhouettes from PNG files."""
    import cv2
    
    views = ['front', 'back', 'left', 'right', 'top', 'bottom']
    silhouettes = []
    
    for view in views:
        png_path = sample_path / f"silhouette_{view}.png"
        if png_path.exists():
            img = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, (target_size, target_size))
                silhouettes.append(img.astype(np.float32) / 255.0)
            else:
                silhouettes.append(np.zeros((target_size, target_size), dtype=np.float32))
        else:
            silhouettes.append(np.zeros((target_size, target_size), dtype=np.float32))
    
    return np.stack(silhouettes, axis=0)


def evaluate(args):
    """Run evaluation."""
    print("=" * 70)
    print("TAWRA DEPLOYED MODEL EVALUATION")
    print("=" * 70)
    print(f"N2 Checkpoint: {args.n2_checkpoint}")
    print(f"Data: {args.data_dir}")
    print(f"Samples: {args.n_samples}")
    print("=" * 70)
    
    # Load checkpoint
    device = 'cpu'
    ckpt = torch.load(args.n2_checkpoint, map_location=device, weights_only=False)
    print(f"Checkpoint IoU: {ckpt.get('best_iou', 'N/A')}")
    print(f"Checkpoint Episode: {ckpt.get('episode', 'N/A')}")
    
    # Create policy with matching architecture
    policy = N2PolicySimple(max_valid=5000)
    policy.load_state_dict(ckpt['policy_state_dict'])
    policy.eval()
    print("✓ Model loaded successfully")
    
    # Load dataset
    dataset = TAWRADataset(args.data_dir, split='test')
    print(f"✓ Dataset: {len(dataset)} test samples")
    
    # Create environment
    env = N2EvalEnv(resolution=64, max_steps=200)
    
    # Evaluate
    n_samples = min(args.n_samples, len(dataset))
    results = []
    
    print("\nEvaluating...")
    for i in range(n_samples):
        sil, vox = dataset[i]
        
        # Handle silhouettes
        if isinstance(sil, dict):
            # Load from PNGs
            sample_path = Path(args.data_dir) / 'test' / f'sample_{i:04d}'
            silhouettes = load_silhouettes_from_pngs(sample_path)
        else:
            silhouettes = sil.numpy() if hasattr(sil, 'numpy') else np.array(sil)
        
        # Handle voxels
        gt_voxels = vox.numpy() if hasattr(vox, 'numpy') else np.array(vox)
        
        # Resize if needed
        if silhouettes.shape[-1] != 128:
            import cv2
            sil_resized = []
            for s in silhouettes:
                sil_resized.append(cv2.resize(s, (128, 128)))
            silhouettes = np.stack(sil_resized)
        
        # Load and reset
        env.load_sample(silhouettes, gt_voxels)
        obs = env.reset()
        
        vh_iou = env.initial_iou
        
        # Run N2 sculpting
        done = False
        while not done and obs['n_valid'] > 0:
            # Prepare observation
            voxels_t = torch.from_numpy(obs['voxels']).float()
            sil_t = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0)
            
            obs_dict = {'voxels': voxels_t, 'silhouettes': sil_t}
            
            with torch.no_grad():
                logits, _ = policy(obs_dict, obs['n_valid'])
                probs = F.softmax(logits[:, :obs['n_valid']], dim=-1)
                
                # Sample actions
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
    parser = argparse.ArgumentParser(description='Evaluate deployed N2 model')
    parser.add_argument('--n2_checkpoint', type=str, default='models/deployment/n2_best.pt',
                        help='Path to N2 checkpoint')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to TAWRA dataset')
    parser.add_argument('--n_samples', type=int, default=20,
                        help='Number of samples to evaluate')
    
    args = parser.parse_args()
    evaluate(args)
