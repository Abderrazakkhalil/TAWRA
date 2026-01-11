"""
TAWRA Inference Script - Production Pipeline
=============================================

Run the full N1 + N2 pipeline on test samples.
Uses the best models from models/deployment/

Usage:
    python scripts/inference.py --n_samples 5
    python scripts/inference.py --asset_path data/processed/asset_001

Author: TAWRA Team
Date: December 2025
"""

import sys
import os
import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional
import time

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt

from src.data.dataset import TAWRADataset, load_single_asset, VIEW_NAMES
from core.geometry.visual_hull import compute_visual_hull, compute_visual_hull_stats


# =============================================================================
# MODEL PATHS
# =============================================================================

DEPLOYMENT_DIR = PROJECT_ROOT / "models" / "deployment"
N1_MODEL_PATH = DEPLOYMENT_DIR / "n1_best.pt"
N2_MODEL_PATH = DEPLOYMENT_DIR / "n2_best.pt"


# =============================================================================
# N1 POLICY (Simplified for inference)
# =============================================================================

class N1PolicyInference(nn.Module):
    """N1 Policy for inference only."""
    
    def __init__(self, feature_dim: int = 256, hidden_dim: int = 128, action_dim: int = 9):
        super().__init__()
        self.action_dim = action_dim
        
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
        """Forward pass - returns mean action."""
        x = self.conv(silhouettes)
        x = x.view(x.size(0), -1)
        x = self.sil_fc(x)
        
        obb_feat = self.obb_encoder(obb_params)
        combined = torch.cat([x, obb_feat], dim=-1)
        features = self.backbone(combined)
        
        return self.actor_mean(features)


# =============================================================================
# N2 POLICY (Simplified for inference)
# =============================================================================

class N2PolicyInference(nn.Module):
    """N2 Policy for inference only."""
    
    def __init__(self, resolution: int = 32, max_valid_voxels: int = 5000):
        super().__init__()
        self.resolution = resolution
        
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
        
        voxel_feat = 64 * 8
        sil_feat = 32 * 16
        
        self.fc = nn.Sequential(
            nn.Linear(voxel_feat + sil_feat, 256),
            nn.ReLU(),
            nn.Linear(256, max_valid_voxels)
        )
        
        self.max_valid_voxels = max_valid_voxels
    
    def forward(
        self, 
        voxels: torch.Tensor, 
        boundary_mask: torch.Tensor, 
        silhouettes: torch.Tensor,
        valid_count: int
    ) -> torch.Tensor:
        """Forward pass - returns action logits."""
        x = torch.stack([voxels, boundary_mask], dim=1)
        vox_feat = self.voxel_encoder(x)
        vox_feat = vox_feat.view(vox_feat.size(0), -1)
        
        sil_feat = self.sil_encoder(silhouettes)
        sil_feat = sil_feat.view(sil_feat.size(0), -1)
        
        combined = torch.cat([vox_feat, sil_feat], dim=-1)
        logits = self.fc(combined)
        
        # Mask invalid actions
        logits[:, valid_count:] = -float('inf')
        
        return logits


# =============================================================================
# OBB UTILITIES
# =============================================================================

def apply_obb_to_voxels(
    voxels: np.ndarray, 
    center: np.ndarray, 
    extents: np.ndarray, 
    resolution: int = 64
) -> np.ndarray:
    """Apply OBB mask to voxel grid (AABB approximation)."""
    # Convert normalized center/extents to voxel coordinates
    center_voxel = (center + 0.5) * resolution
    extents_voxel = extents * resolution
    
    # Create AABB mask
    mask = np.zeros((resolution,) * 3, dtype=np.float32)
    
    x_min = max(0, int(center_voxel[0] - extents_voxel[0]))
    x_max = min(resolution, int(center_voxel[0] + extents_voxel[0]))
    y_min = max(0, int(center_voxel[1] - extents_voxel[1]))
    y_max = min(resolution, int(center_voxel[1] + extents_voxel[1]))
    z_min = max(0, int(center_voxel[2] - extents_voxel[2]))
    z_max = min(resolution, int(center_voxel[2] + extents_voxel[2]))
    
    mask[x_min:x_max, y_min:y_max, z_min:z_max] = 1.0
    
    return voxels * mask


# =============================================================================
# MAIN INFERENCE PIPELINE
# =============================================================================

class TAWRAInference:
    """Full TAWRA inference pipeline."""
    
    def __init__(
        self,
        n1_path: Optional[str] = None,
        n2_path: Optional[str] = None,
        resolution: int = 32,
        device: str = 'cpu'
    ):
        self.resolution = resolution
        self.device = torch.device(device)
        
        # Load N1
        n1_path = n1_path or N1_MODEL_PATH
        self.n1 = self._load_n1(n1_path)
        
        # Load N2
        n2_path = n2_path or N2_MODEL_PATH
        self.n2 = self._load_n2(n2_path)
        
        print(f"[TAWRAInference] Models loaded on {device}")
    
    def _load_n1(self, path: str) -> N1PolicyInference:
        """Load N1 model."""
        model = N1PolicyInference()
        
        if Path(path).exists():
            state = torch.load(path, map_location=self.device)
            if 'policy_state_dict' in state:
                model.load_state_dict(state['policy_state_dict'], strict=False)
            else:
                model.load_state_dict(state, strict=False)
            print(f"[N1] Loaded from {path}")
        else:
            print(f"[N1] WARNING: Model not found at {path}, using random weights")
        
        model.to(self.device)
        model.eval()
        return model
    
    def _load_n2(self, path: str) -> N2PolicyInference:
        """Load N2 model."""
        model = N2PolicyInference(resolution=self.resolution)
        
        if Path(path).exists():
            state = torch.load(path, map_location=self.device)
            if 'policy_state_dict' in state:
                model.load_state_dict(state['policy_state_dict'], strict=False)
            else:
                model.load_state_dict(state, strict=False)
            print(f"[N2] Loaded from {path}")
        else:
            print(f"[N2] WARNING: Model not found at {path}, using random weights")
        
        model.to(self.device)
        model.eval()
        return model
    
    def compute_visual_hull(self, silhouettes: np.ndarray) -> np.ndarray:
        """Compute visual hull from silhouettes."""
        sil_t = torch.from_numpy(silhouettes).float()
        vh = compute_visual_hull(sil_t, voxel_resolution=self.resolution)
        return vh.numpy()
    
    def run_n1(
        self, 
        silhouettes: np.ndarray, 
        max_steps: int = 50
    ) -> Dict:
        """Run N1 to predict OBB."""
        sil_t = torch.from_numpy(silhouettes).float().unsqueeze(0).to(self.device)
        
        # Initial OBB (centered, medium size)
        obb = np.array([0.0, 0.0, 0.0, 0.3, 0.3, 0.3, 0.0, 0.0, 0.0], dtype=np.float32)
        
        action_scales = np.array([0.05, 0.05, 0.05, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02])
        
        with torch.no_grad():
            for step in range(max_steps):
                obb_t = torch.from_numpy(obb).float().unsqueeze(0).to(self.device)
                action = self.n1(sil_t, obb_t).squeeze().cpu().numpy()
                
                # Apply scaled action
                obb = obb + action * action_scales
                
                # Clamp
                obb[:3] = np.clip(obb[:3], -0.4, 0.4)  # center
                obb[3:6] = np.clip(obb[3:6], 0.1, 0.5)  # extents
                obb[6:9] = np.clip(obb[6:9], -0.5, 0.5)  # rotation
        
        return {
            'center': obb[:3],
            'extents': obb[3:6],
            'rotation': obb[6:9],
            'obb_params': obb
        }
    
    def run_n2(
        self, 
        visual_hull: np.ndarray, 
        silhouettes: np.ndarray,
        gt_voxels: np.ndarray,
        max_steps: int = 100
    ) -> Dict:
        """Run N2 sculpting."""
        current = visual_hull.copy()
        sil_t = torch.from_numpy(silhouettes).float().unsqueeze(0).to(self.device)
        
        initial_iou = self._compute_iou(current, gt_voxels)
        
        with torch.no_grad():
            for step in range(max_steps):
                # Compute boundary mask
                boundary = self._compute_boundary(current)
                valid_indices = np.where(boundary.flatten() > 0.5)[0]
                
                if len(valid_indices) == 0:
                    break
                
                vox_t = torch.from_numpy(current).float().unsqueeze(0).to(self.device)
                bound_t = torch.from_numpy(boundary).float().unsqueeze(0).to(self.device)
                
                logits = self.n2(vox_t, bound_t, sil_t, len(valid_indices))
                
                # Sample action
                probs = F.softmax(logits[:, :len(valid_indices)], dim=-1)
                action_idx = torch.argmax(probs, dim=-1).item()
                
                if action_idx < len(valid_indices):
                    voxel_idx = valid_indices[action_idx]
                    flat_current = current.flatten()
                    flat_current[voxel_idx] = 0
                    current = flat_current.reshape(current.shape)
        
        final_iou = self._compute_iou(current, gt_voxels)
        
        return {
            'sculpted_voxels': current,
            'initial_iou': initial_iou,
            'final_iou': final_iou,
            'improvement': final_iou - initial_iou
        }
    
    def _compute_boundary(self, voxels: np.ndarray) -> np.ndarray:
        """Compute boundary mask."""
        from scipy.ndimage import binary_dilation, binary_erosion
        
        dilated = binary_dilation(voxels > 0.5)
        eroded = binary_erosion(voxels > 0.5)
        boundary = dilated & ~eroded
        
        return boundary.astype(np.float32)
    
    def _compute_iou(self, pred: np.ndarray, gt: np.ndarray) -> float:
        """Compute IoU between prediction and ground truth."""
        pred_bin = pred > 0.5
        gt_bin = gt > 0.5
        
        intersection = (pred_bin & gt_bin).sum()
        union = (pred_bin | gt_bin).sum()
        
        return float(intersection / max(union, 1))
    
    def run_full_pipeline(
        self, 
        silhouettes: np.ndarray, 
        gt_voxels: np.ndarray
    ) -> Dict:
        """Run full N1 + N2 pipeline."""
        start_time = time.time()
        
        # Resize GT voxels if needed
        if gt_voxels.shape[0] != self.resolution:
            vox_t = torch.from_numpy(gt_voxels).unsqueeze(0).unsqueeze(0)
            vox_t = F.interpolate(vox_t.float(), size=(self.resolution,)*3, mode='nearest')
            gt_voxels = vox_t.squeeze().numpy()
        
        # Step 1: Compute Visual Hull
        visual_hull = self.compute_visual_hull(silhouettes)
        vh_iou = self._compute_iou(visual_hull, gt_voxels)
        
        # Step 2: Run N1
        n1_result = self.run_n1(silhouettes)
        
        # Step 3: Apply OBB mask to VH
        masked_vh = apply_obb_to_voxels(
            visual_hull, 
            n1_result['center'], 
            n1_result['extents'],
            resolution=self.resolution
        )
        masked_iou = self._compute_iou(masked_vh, gt_voxels)
        
        # Step 4: Run N2 sculpting
        n2_result = self.run_n2(masked_vh, silhouettes, gt_voxels)
        
        elapsed = time.time() - start_time
        
        return {
            'visual_hull': visual_hull,
            'visual_hull_iou': vh_iou,
            'obb': n1_result,
            'masked_vh': masked_vh,
            'masked_vh_iou': masked_iou,
            'sculpted': n2_result['sculpted_voxels'],
            'final_iou': n2_result['final_iou'],
            'elapsed_time': elapsed
        }


# =============================================================================
# VISUALIZATION
# =============================================================================

def visualize_result(result: Dict, silhouettes: np.ndarray, gt_voxels: np.ndarray, save_path: Optional[str] = None):
    """Visualize pipeline result."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    
    # Row 1: Silhouettes
    for i, view in enumerate(VIEW_NAMES[:4]):
        axes[0, i].imshow(silhouettes[i], cmap='gray')
        axes[0, i].set_title(view.capitalize())
        axes[0, i].axis('off')
    
    # Row 2: Voxel projections
    axes[1, 0].imshow(gt_voxels.max(axis=2), cmap='Blues')
    axes[1, 0].set_title(f"GT (target)")
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(result['visual_hull'].max(axis=2), cmap='Oranges')
    axes[1, 1].set_title(f"Visual Hull (IoU: {result['visual_hull_iou']:.2%})")
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(result['masked_vh'].max(axis=2), cmap='Greens')
    axes[1, 2].set_title(f"VH + OBB (IoU: {result['masked_vh_iou']:.2%})")
    axes[1, 2].axis('off')
    
    axes[1, 3].imshow(result['sculpted'].max(axis=2), cmap='Purples')
    axes[1, 3].set_title(f"Final (IoU: {result['final_iou']:.2%})")
    axes[1, 3].axis('off')
    
    plt.suptitle(f"TAWRA Pipeline Result - Time: {result['elapsed_time']:.2f}s", fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="TAWRA Inference Pipeline")
    parser.add_argument('--data_dir', type=str, default=None, help="Dataset path")
    parser.add_argument('--asset_path', type=str, default=None, help="Single asset path")
    parser.add_argument('--n_samples', type=int, default=3, help="Number of samples to process")
    parser.add_argument('--n1_checkpoint', type=str, default=None, help="N1 model path")
    parser.add_argument('--n2_checkpoint', type=str, default=None, help="N2 model path")
    parser.add_argument('--resolution', type=int, default=32, help="Voxel resolution")
    parser.add_argument('--output_dir', type=str, default='outputs/inference', help="Output directory")
    parser.add_argument('--device', type=str, default='cpu', help="Device (cpu/cuda)")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("TAWRA Inference Pipeline")
    print("=" * 60)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize inference
    inference = TAWRAInference(
        n1_path=args.n1_checkpoint,
        n2_path=args.n2_checkpoint,
        resolution=args.resolution,
        device=args.device
    )
    
    # Load data
    if args.asset_path:
        # Single asset mode
        silhouettes, voxels = load_single_asset(args.asset_path)
        samples = [(silhouettes, voxels, Path(args.asset_path).name)]
    else:
        # Dataset mode
        dataset = TAWRADataset(data_dir=args.data_dir)
        samples = []
        for i in range(min(args.n_samples, len(dataset))):
            sil, vox = dataset[i]
            samples.append((sil, vox, f"sample_{i:03d}"))
    
    # Run inference
    results = []
    for sil, vox, name in samples:
        print(f"\nProcessing: {name}")
        
        result = inference.run_full_pipeline(sil, vox)
        result['name'] = name
        results.append(result)
        
        print(f"  VH IoU:    {result['visual_hull_iou']:.2%}")
        print(f"  Final IoU: {result['final_iou']:.2%}")
        print(f"  Time:      {result['elapsed_time']:.2f}s")
        
        # Save visualization
        save_path = output_dir / f"{name}_result.png"
        visualize_result(result, sil, vox, save_path=str(save_path))
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    avg_iou = np.mean([r['final_iou'] for r in results])
    avg_time = np.mean([r['elapsed_time'] for r in results])
    print(f"Average Final IoU: {avg_iou:.2%}")
    print(f"Average Time: {avg_time:.2f}s")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
