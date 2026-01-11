#!/usr/bin/env python
"""
TAWRA DEBUG PIPELINE - FIXED ARCHITECTURE
==========================================

This script uses the EXACT architecture from train_n2_optimized.py
to evaluate the recovered checkpoint.

Output: outputs/debug_pipeline.png

Author: TAWRA Team
Date: December 2025
"""

import sys
import argparse
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib import gridspec
from mpl_toolkits.mplot3d import Axes3D
from PIL import Image

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# =============================================================================
# MANDATORY VISUALIZATION FUNCTION
# =============================================================================

def visualiser_voxels(grille, titre, save_path=None):
    """
    MANDATORY 3D voxel visualization function.
    DO NOT MODIFY THIS LOGIC.
    """
    if hasattr(grille, 'cpu'):
        grille = grille.cpu().numpy()
    grille = grille > 0.5  # Threshold
    
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.voxels(grille, edgecolor='k', alpha=0.7)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(titre)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
    
    return fig, ax


# =============================================================================
# N1 POLICY (matches checkpoint)
# =============================================================================

class N1Policy(nn.Module):
    """N1 Policy - OBB Parameter Prediction."""
    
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
    
    def forward(self, silhouettes: torch.Tensor, obb_params: torch.Tensor) -> torch.Tensor:
        x = self.conv(silhouettes)
        x = x.view(x.size(0), -1)
        x = self.sil_fc(x)
        obb_feat = self.obb_encoder(obb_params)
        combined = torch.cat([x, obb_feat], dim=-1)
        features = self.backbone(combined)
        return self.actor_mean(features)


# =============================================================================
# N2 POLICY OPTIMIZED (EXACT from train_n2_optimized.py)
# =============================================================================

class N2PolicyOptimized(nn.Module):
    """EXACT architecture from train_n2_optimized.py."""
    
    def __init__(self, resolution: int = 32, max_valid: int = 5000):
        super().__init__()
        self.max_valid = max_valid
        
        # 3D CNN for voxels (with skip connection style)
        self.voxel_conv1 = nn.Sequential(
            nn.Conv3d(3, 32, 3, padding=1),  # voxels + boundary + surface_dist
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
        
        # Combined features
        voxel_feat = 128 * 8  # 2x2x2 * 128
        sil_feat = 128 * 4    # 2x2 * 128
        obb_feat = 64
        combined_size = voxel_feat + sil_feat + obb_feat
        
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
    
    def forward(self, obs: Dict, valid_count: int = None):
        """Forward pass."""
        voxels = obs['voxels']
        boundary = obs['boundary_mask']
        surface_dist = obs.get('surface_dist', torch.zeros_like(voxels))
        silhouettes = obs['silhouettes']
        obb_params = obs['obb_params']
        
        # Ensure batch dimension
        if voxels.dim() == 3:
            voxels = voxels.unsqueeze(0)
            boundary = boundary.unsqueeze(0)
            surface_dist = surface_dist.unsqueeze(0)
            silhouettes = silhouettes.unsqueeze(0)
            obb_params = obb_params.unsqueeze(0)
        
        # Stack 3D inputs
        x = torch.stack([voxels, boundary, surface_dist / 10.0], dim=1)
        
        # 3D encoding
        x = self.voxel_conv1(x)
        x = self.voxel_conv2(x)
        x = self.voxel_conv3(x)
        vox_feat = x.view(x.size(0), -1)
        
        # 2D encoding
        sil_feat = self.sil_encoder(silhouettes).view(silhouettes.size(0), -1)
        
        # OBB encoding
        obb_feat = self.obb_encoder(obb_params)
        
        # Combine
        combined = torch.cat([vox_feat, sil_feat, obb_feat], dim=-1)
        features = self.backbone(combined)
        
        # Outputs
        logits = self.actor(features)
        value = self.critic(features)
        
        # Mask invalid actions
        if valid_count is not None:
            logits[:, valid_count:] = -float('inf')
        
        return logits, value


# =============================================================================
# GEOMETRY & PREPROCESSING
# =============================================================================

# Import the CORRECT visual hull from src/core
from src.core.visual_hull import compute_visual_hull as compute_visual_hull_correct


def compute_visual_hull(silhouettes: torch.Tensor, resolution: int = 32) -> torch.Tensor:
    """Use the correct visual hull function from src/core."""
    return compute_visual_hull_correct(silhouettes, voxel_resolution=resolution)


def compute_boundary(voxels: np.ndarray) -> np.ndarray:
    """Compute boundary mask (surface voxels)."""
    from scipy.ndimage import binary_dilation, binary_erosion
    active = voxels > 0.5
    dilated = binary_dilation(active)
    eroded = binary_erosion(active)
    return (dilated & ~eroded).astype(np.float32)


def compute_surface_distance(voxels: np.ndarray) -> np.ndarray:
    """Compute distance to surface for each voxel."""
    from scipy.ndimage import distance_transform_edt
    interior = voxels > 0.5
    exterior = ~interior
    dist_out = distance_transform_edt(exterior)
    dist_in = distance_transform_edt(interior)
    return (dist_in - dist_out).astype(np.float32)


def run_n1(n1_model, silhouettes, gt_voxels, device, max_steps=50):
    """Run N1 to get OBB params."""
    sil_t = silhouettes.unsqueeze(0).to(device)
    
    # Initialize OBB from GT bounding box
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
    
    n1_model.eval()
    with torch.no_grad():
        for _ in range(max_steps):
            obb_t = torch.from_numpy(obb).float().unsqueeze(0).to(device)
            action = n1_model(sil_t, obb_t).squeeze().cpu().numpy()
            delta = action * action_scales
            obb[:3] = np.clip(obb[:3] + delta[:3], 0.05, 0.95)
            obb[3:6] = np.clip(obb[3:6] + delta[3:6], 0.05, 0.5)
            obb[6:9] = np.clip(obb[6:9] + delta[6:9], -np.pi/4, np.pi/4)
    
    return obb


def create_obb_mask(obb: np.ndarray, resolution: int) -> np.ndarray:
    """Create OBB voxel mask."""
    center, extents, rotation = obb[:3], obb[3:6], obb[6:9]
    
    coords = np.linspace(0, 1, resolution)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing='ij')
    
    X, Y, Z = X - center[0], Y - center[1], Z - center[2]
    
    rx, ry, rz = rotation
    cos_x, sin_x = np.cos(-rx), np.sin(-rx)
    cos_y, sin_y = np.cos(-ry), np.sin(-ry)
    cos_z, sin_z = np.cos(-rz), np.sin(-rz)
    
    X_new, Y = X * cos_z - Y * sin_z, X * sin_z + Y * cos_z
    X = X_new
    X_new, Z = X * cos_y + Z * sin_y, -X * sin_y + Z * cos_y
    X = X_new
    Y_new, Z = Y * cos_x - Z * sin_x, Y * sin_x + Z * cos_x
    Y = Y_new
    
    inside = (np.abs(X) <= extents[0]) & (np.abs(Y) <= extents[1]) & (np.abs(Z) <= extents[2])
    return inside.astype(np.float32)


def apply_n2_sculpting(n2_model, initial_state, silhouettes, obb_params, device, max_steps=50):
    """Apply N2 sculpting."""
    n2_model.eval()
    current_state = initial_state.clone().numpy()
    
    with torch.no_grad():
        for step in range(max_steps):
            # Compute boundary and surface distance
            boundary = compute_boundary(current_state)
            surface_dist = compute_surface_distance(current_state)
            
            # Get boundary voxel indices
            boundary_indices = np.where(boundary.flatten() > 0.5)[0]
            n_valid = len(boundary_indices)
            
            if n_valid == 0:
                print(f"  [N2] Step {step}: No more boundary voxels")
                break
            
            # Create observation
            obs = {
                'voxels': torch.from_numpy(current_state).float().to(device),
                'boundary_mask': torch.from_numpy(boundary).float().to(device),
                'surface_dist': torch.from_numpy(surface_dist).float().to(device),
                'silhouettes': silhouettes.to(device),
                'obb_params': torch.from_numpy(obb_params).float().to(device)
            }
            
            # Forward pass
            logits, _ = n2_model(obs, min(n_valid, n2_model.max_valid))
            probs = F.softmax(logits[:, :n_valid], dim=-1)
            
            # Carve top probability voxels
            n_to_remove = max(1, n_valid // 20)
            _, top_indices = probs[0].topk(min(n_to_remove, n_valid))
            
            flat_state = current_state.flatten()
            for idx in top_indices:
                voxel_idx = boundary_indices[idx.item()]
                flat_state[voxel_idx] = 0
            
            current_state = flat_state.reshape(current_state.shape)
    
    return torch.from_numpy(current_state).float()


# =============================================================================
# DATA LOADING
# =============================================================================

def load_silhouettes_from_pngs(silhouettes_dir: Path, target_size: int = 128) -> np.ndarray:
    """Load 6 silhouette PNG images and resize to consistent size."""
    view_order = ['front', 'back', 'left', 'right', 'top', 'bottom']
    silhouettes = []
    
    for view in view_order:
        img_path = silhouettes_dir / f'{view}.png'
        if img_path.exists():
            img = Image.open(img_path).convert('L')
            # Resize to target size for consistency
            img = img.resize((target_size, target_size), Image.NEAREST)
            arr = np.array(img).astype(np.float32) / 255.0
            silhouettes.append(arr)
        else:
            silhouettes.append(np.zeros((target_size, target_size), dtype=np.float32))
    
    return np.stack(silhouettes, axis=0)


def load_sample(data_dir: str):
    """Load a random sample."""
    data_path = Path(data_dir)
    sample_dirs = [d for d in data_path.iterdir() if d.is_dir() and (d / 'silhouettes').exists()]
    
    if not sample_dirs:
        raise ValueError(f"No samples found in {data_dir}")
    
    sample_dir = random.choice(sample_dirs)
    
    silhouettes = load_silhouettes_from_pngs(sample_dir / 'silhouettes')
    
    # Load voxels
    gt_voxels = None
    if (sample_dir / 'voxels_64.npy').exists():
        gt_voxels = np.load(sample_dir / 'voxels_64.npy').astype(np.float32)
    elif (sample_dir / 'voxels_32.npy').exists():
        gt_voxels = np.load(sample_dir / 'voxels_32.npy').astype(np.float32)
    elif (sample_dir / 'rl_data.npz').exists():
        data = np.load(sample_dir / 'rl_data.npz')
        if 'voxel_grid' in data:
            gt_voxels = data['voxel_grid'].astype(np.float32)
    
    if gt_voxels is None:
        gt_voxels = np.zeros((32, 32, 32), dtype=np.float32)
    
    # Resize to 32^3
    if gt_voxels.shape[0] != 32:
        vox_tensor = torch.from_numpy(gt_voxels).unsqueeze(0).unsqueeze(0)
        vox_resized = F.interpolate(vox_tensor, size=(32, 32, 32), mode='nearest')
        gt_voxels = vox_resized.squeeze().numpy()
    
    return {
        'sample_id': sample_dir.name,
        'silhouettes': torch.from_numpy(silhouettes).float(),
        'gt_voxels': gt_voxels
    }


# =============================================================================
# METRICS
# =============================================================================

def compute_iou(pred: np.ndarray, target: np.ndarray) -> float:
    pred = pred > 0.5
    target = target > 0.5
    intersection = (pred & target).sum()
    union = (pred | target).sum()
    return float(intersection / max(union, 1))


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Debug Pipeline")
    parser.add_argument('--data_dir', type=str, default='D:/TAWRA_Dataset_V2')
    parser.add_argument('--n1_path', type=str, default='checkpoints/release/n1_best.pt')
    parser.add_argument('--n2_path', type=str, default='checkpoints/release/n2_best_recovered.pt')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    
    print("=" * 70)
    print("TAWRA DEBUG PIPELINE - FIXED ARCHITECTURE")
    print("=" * 70)
    
    n1_path = PROJECT_ROOT / args.n1_path
    n2_path = PROJECT_ROOT / args.n2_path
    
    print(f"N1: {n1_path}")
    print(f"N2: {n2_path}")
    print(f"Device: {args.device}")
    print()
    
    # Load N1
    print("[1/5] Loading N1...")
    n1_model = N1Policy()
    n1_state = torch.load(str(n1_path), map_location='cpu', weights_only=False)
    n1_model.load_state_dict(n1_state.get('policy_state_dict', n1_state), strict=False)
    n1_model.to(args.device).eval()
    print("  ✓ N1 loaded")
    
    # Load N2 (Optimized architecture)
    print("[2/5] Loading N2 (Optimized)...")
    n2_model = N2PolicyOptimized()
    n2_state = torch.load(str(n2_path), map_location='cpu', weights_only=False)
    
    # Debug: Print checkpoint info
    if 'best_iou' in n2_state:
        print(f"  Checkpoint IoU: {n2_state['best_iou']:.4f}")
    if 'total_steps' in n2_state:
        print(f"  Checkpoint Steps: {n2_state['total_steps']}")
    
    n2_model.load_state_dict(n2_state.get('policy_state_dict', n2_state), strict=False)
    n2_model.to(args.device).eval()
    print("  ✓ N2 loaded")
    
    # Load sample
    print("[3/5] Loading sample...")
    sample = load_sample(args.data_dir)
    silhouettes = sample['silhouettes']
    gt_voxels = sample['gt_voxels']
    print(f"  Sample: {sample['sample_id']}")
    print(f"  GT Volume: {(gt_voxels > 0.5).sum()}")
    
    # Compute Visual Hull
    print("[4/5] Computing Visual Hull...")
    visual_hull = compute_visual_hull(silhouettes, resolution=32)
    vh_np = visual_hull.numpy()
    vh_iou = compute_iou(vh_np, gt_voxels)
    print(f"  VH Volume: {(vh_np > 0.5).sum()}")
    print(f"  VH IoU: {vh_iou:.4f}")
    
    # Run N1 to get OBB
    print("[5/5] Running N2 Sculpting...")
    obb_params = run_n1(n1_model, silhouettes, gt_voxels, args.device)
    obb_mask = create_obb_mask(obb_params, 32)
    
    # Initial state = VH ∩ OBB
    initial_state = torch.from_numpy((vh_np * obb_mask) > 0.5).float()
    init_iou = compute_iou(initial_state.numpy(), gt_voxels)
    print(f"  Initial (VH ∩ OBB) IoU: {init_iou:.4f}")
    
    # Run N2
    n2_output = apply_n2_sculpting(n2_model, initial_state, silhouettes, obb_params, args.device)
    n2_np = n2_output.numpy()
    final_iou = compute_iou(n2_np, gt_voxels)
    
    print()
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"  Visual Hull IoU:        {vh_iou:.4f}")
    print(f"  After OBB Mask IoU:     {init_iou:.4f}")
    print(f"  Final N2 Output IoU:    {final_iou:.4f}")
    print()
    print(f"  N2 Output - min: {n2_np.min():.4f}, max: {n2_np.max():.4f}, mean: {n2_np.mean():.4f}")
    print(f"  N2 Output - volume: {(n2_np > 0.5).sum()}")
    
    # Generate visualization
    print()
    print("Generating debug_pipeline.png...")
    
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(3, 4, hspace=0.3, wspace=0.2)
    
    # Row 1: Silhouettes (6 views in 2x3)
    for i in range(6):
        ax = fig.add_subplot(gs[0, i // 2 if i < 4 else i - 2] if i < 2 else 
                            (gs[0, 2] if i == 4 else gs[0, 3] if i == 5 else gs[0, i//2]))
    
    # Simplified: just show 4 key views
    view_names = ['Front', 'Back', 'Left', 'Right']
    for i, name in enumerate(view_names):
        ax = fig.add_subplot(gs[0, i])
        sil = silhouettes[i].numpy()
        ax.imshow(sil, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        ax.set_title(name, fontsize=10)
        ax.axis('off')
        # Red border
        for spine in ax.spines.values():
            spine.set_edgecolor('red')
            spine.set_linewidth(2)
            spine.set_visible(True)
        ax.set_frame_on(True)
    
    # Row 2: Visual Hull and OBB Mask
    ax_vh = fig.add_subplot(gs[1, 0:2], projection='3d')
    ax_vh.voxels(vh_np > 0.5, edgecolor='k', alpha=0.5, facecolors='blue')
    ax_vh.set_title(f'Visual Hull (IoU: {vh_iou:.2%})')
    
    ax_init = fig.add_subplot(gs[1, 2:4], projection='3d')
    ax_init.voxels(initial_state.numpy() > 0.5, edgecolor='k', alpha=0.5, facecolors='green')
    ax_init.set_title(f'VH ∩ OBB (IoU: {init_iou:.2%})')
    
    # Row 3: N2 Output and GT
    ax_n2 = fig.add_subplot(gs[2, 0:2], projection='3d')
    ax_n2.voxels(n2_np > 0.5, edgecolor='k', alpha=0.7, facecolors='orange')
    ax_n2.set_title(f'N2 Output (IoU: {final_iou:.2%})')
    
    ax_gt = fig.add_subplot(gs[2, 2:4], projection='3d')
    ax_gt.voxels(gt_voxels > 0.5, edgecolor='k', alpha=0.5, facecolors='cyan')
    ax_gt.set_title('Ground Truth')
    
    output_path = PROJECT_ROOT / 'outputs' / 'debug_pipeline.png'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: {output_path}")
    
    if final_iou < 0.70:
        print()
        print("⚠️  WARNING: IoU < 0.70 - Model may not have loaded correctly!")
        print("    Check that the checkpoint architecture matches N2PolicyOptimized")


if __name__ == "__main__":
    main()
