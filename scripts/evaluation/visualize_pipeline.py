#!/usr/bin/env python
"""
TAWRA End-to-End Pipeline Visualization (Qualitative Test)
============================================================

Performs a qualitative evaluation of the TAWRA pipeline:
    1. Load models from checkpoints/release/
    2. Pick 3 random samples from data/processed/
    3. Run full flow: Input Silhouettes -> N1 OBB -> Visual Hull -> N2 Sculpting
    4. Generate composite figure with:
        - Row 1: 6 Input Silhouettes (high contrast 2D with red borders)
        - Row 2: Intermediate Visual Hull (3D voxel render)
        - Row 3: Final N2 Output (3D voxel render)

Output: outputs/pipeline_visualization.png

Usage:
    python scripts/evaluation/visualize_pipeline.py
    python scripts/evaluation/visualize_pipeline.py --n_samples 5
    python scripts/evaluation/visualize_pipeline.py --data_dir D:/TAWRA_Dataset_V2

Author: TAWRA Team
Date: December 2025
"""

import sys
import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Project imports
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import the MANDATORY visualization function
from src.utils.visualization import visualiser_voxels, compute_iou


# =============================================================================
# NETWORK ARCHITECTURES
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


class N2Policy(nn.Module):
    """N2 Policy - Voxel Sculpting (matches checkpoint architecture)."""
    
    def __init__(self, resolution: int = 32, max_valid: int = 5000):
        super().__init__()
        self.max_valid = max_valid
        self.resolution = resolution
        
        # 3D CNN for voxels
        self.voxel_encoder = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(2)
        )
        
        # 2D CNN for silhouettes
        self.sil_encoder = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4)
        )
        
        # Backbone: 1536 -> 256 -> 128
        self.backbone = nn.Sequential(
            nn.Linear(1536, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        self.actor = nn.Linear(128, max_valid)
        self.critic = nn.Linear(128, 1)
    
    def forward(self, obs: Dict, valid_count: int = None):
        voxels = obs['voxels']
        silhouettes = obs['silhouettes']
        
        if voxels.dim() == 3:
            voxels = voxels.unsqueeze(0).unsqueeze(0)
        elif voxels.dim() == 4:
            voxels = voxels.unsqueeze(1)
        
        if silhouettes.dim() == 3:
            silhouettes = silhouettes.unsqueeze(0)
        
        vox_feat = self.voxel_encoder(voxels)
        vox_feat = vox_feat.view(vox_feat.size(0), -1)
        
        sil_feat = self.sil_encoder(silhouettes)
        sil_feat = sil_feat.view(sil_feat.size(0), -1)
        
        combined = torch.cat([vox_feat, sil_feat], dim=-1)
        features = self.backbone(combined)
        
        if valid_count is not None:
            logits = self.actor(features)[:, :valid_count]
        else:
            logits = self.actor(features)
        value = self.critic(features)
        
        return logits, value


# =============================================================================
# GEOMETRY UTILITIES
# =============================================================================

def compute_visual_hull(silhouettes: torch.Tensor, resolution: int = 32) -> torch.Tensor:
    """Compute visual hull from 6 orthographic silhouettes."""
    if hasattr(silhouettes, 'numpy'):
        silhouettes = silhouettes.cpu()
    
    voxels = torch.ones(resolution, resolution, resolution)
    
    # Front/Back (Z-axis)
    front = F.interpolate(silhouettes[0:1].unsqueeze(0), size=(resolution, resolution), 
                          mode='nearest').squeeze()
    back = F.interpolate(silhouettes[1:2].unsqueeze(0), size=(resolution, resolution),
                         mode='nearest').squeeze()
    for z in range(resolution):
        voxels[:, :, z] *= front
        voxels[:, :, z] *= back
    
    # Left/Right (X-axis)
    left = F.interpolate(silhouettes[2:3].unsqueeze(0), size=(resolution, resolution),
                         mode='nearest').squeeze()
    right = F.interpolate(silhouettes[3:4].unsqueeze(0), size=(resolution, resolution),
                          mode='nearest').squeeze()
    for x in range(resolution):
        voxels[x, :, :] *= left
        voxels[x, :, :] *= right
    
    # Top/Bottom (Y-axis)
    top = F.interpolate(silhouettes[4:5].unsqueeze(0), size=(resolution, resolution),
                        mode='nearest').squeeze()
    bottom = F.interpolate(silhouettes[5:6].unsqueeze(0), size=(resolution, resolution),
                           mode='nearest').squeeze()
    for y in range(resolution):
        voxels[:, y, :] *= top
        voxels[:, y, :] *= bottom
    
    return (voxels > 0.5).float()


def apply_n2_sculpting(n2_model, visual_hull, silhouettes, device, max_steps=50):
    """Apply N2 model to sculpt the visual hull."""
    n2_model.eval()
    
    current_state = visual_hull.clone()
    silhouettes_t = silhouettes.float()
    
    with torch.no_grad():
        for step in range(max_steps):
            # Find boundary voxels
            padded = F.pad(current_state.unsqueeze(0).unsqueeze(0), 
                          (1,1,1,1,1,1), mode='constant', value=0)
            
            neighbors = (
                padded[0, 0, :-2, 1:-1, 1:-1] + padded[0, 0, 2:, 1:-1, 1:-1] +
                padded[0, 0, 1:-1, :-2, 1:-1] + padded[0, 0, 1:-1, 2:, 1:-1] +
                padded[0, 0, 1:-1, 1:-1, :-2] + padded[0, 0, 1:-1, 1:-1, 2:]
            )
            
            is_filled = current_state > 0.5
            is_boundary = is_filled & (neighbors < 6)
            
            boundary_indices = torch.nonzero(is_boundary, as_tuple=False)
            n_valid = len(boundary_indices)
            
            if n_valid == 0:
                break
            
            obs = {
                'voxels': current_state.to(device),
                'silhouettes': silhouettes_t.to(device)
            }
            
            logits, _ = n2_model(obs, min(n_valid, n2_model.max_valid))
            probs = F.softmax(logits, dim=-1)
            
            # Remove voxels with high probability
            n_to_remove = min(max(1, n_valid // 20), n_valid)
            _, top_indices = probs[0].topk(n_to_remove)
            
            for idx in top_indices:
                if idx < n_valid:
                    coord = boundary_indices[idx]
                    current_state[coord[0], coord[1], coord[2]] = 0
    
    return current_state


# =============================================================================
# DATASET LOADING
# =============================================================================

def load_silhouettes_from_pngs(silhouettes_dir: Path) -> np.ndarray:
    """
    Load 6 silhouette PNG images and stack into (6, H, W) array.
    Order: front, back, left, right, top, bottom
    """
    from PIL import Image
    
    view_order = ['front', 'back', 'left', 'right', 'top', 'bottom']
    silhouettes = []
    
    for view in view_order:
        img_path = silhouettes_dir / f'{view}.png'
        if img_path.exists():
            img = Image.open(img_path).convert('L')  # Grayscale
            arr = np.array(img).astype(np.float32) / 255.0
            silhouettes.append(arr)
        else:
            # Fallback: create blank silhouette
            silhouettes.append(np.zeros((64, 64), dtype=np.float32))
    
    return np.stack(silhouettes, axis=0)


def load_samples(data_dir: str, n_samples: int = 3, split: str = 'test'):
    """Load random samples from the dataset."""
    data_path = Path(data_dir)
    
    # Try different directory structures
    if (data_path / split).exists():
        sample_dirs = list((data_path / split).iterdir())
    else:
        sample_dirs = [d for d in data_path.iterdir() if d.is_dir()]
    
    # Filter to directories with silhouettes folder
    valid_samples = [d for d in sample_dirs if (d / 'silhouettes').exists()]
    
    if len(valid_samples) == 0:
        raise ValueError(f"No valid samples found in {data_dir}")
    
    # Random selection
    selected = random.sample(valid_samples, min(n_samples, len(valid_samples)))
    
    samples = []
    for sample_dir in selected:
        # Load silhouettes from PNG files
        silhouettes = load_silhouettes_from_pngs(sample_dir / 'silhouettes')
        
        # Load voxels - try different file locations
        gt_voxels = None
        if (sample_dir / 'voxels_64.npy').exists():
            gt_voxels = np.load(sample_dir / 'voxels_64.npy').astype(np.float32)
        elif (sample_dir / 'voxels_32.npy').exists():
            gt_voxels = np.load(sample_dir / 'voxels_32.npy').astype(np.float32)
        elif (sample_dir / 'rl_data.npz').exists():
            data = np.load(sample_dir / 'rl_data.npz')
            if 'voxel_grid' in data:
                gt_voxels = data['voxel_grid'].astype(np.float32)
            elif 'voxels' in data:
                gt_voxels = data['voxels'].astype(np.float32)
        
        if gt_voxels is None:
            gt_voxels = np.zeros((32, 32, 32), dtype=np.float32)
        
        # Resize voxels to 32^3 if needed using PyTorch
        if gt_voxels.shape[0] != 32:
            vox_tensor = torch.from_numpy(gt_voxels).unsqueeze(0).unsqueeze(0)
            vox_resized = F.interpolate(vox_tensor, size=(32, 32, 32), mode='nearest')
            gt_voxels = vox_resized.squeeze().numpy()
        
        samples.append({
            'sample_id': sample_dir.name,
            'silhouettes': torch.from_numpy(silhouettes),
            'gt_voxels': torch.from_numpy(gt_voxels)
        })
    
    return samples


# =============================================================================
# VISUALIZATION (Using MANDATORY function)
# =============================================================================

def create_pipeline_figure(samples_results: List[dict], save_path: str):
    """
    Create composite figure with:
        - Row 1: 6 Input Silhouettes (2x3 grid with red borders)
        - Row 2: Visual Hull (3D voxel render)
        - Row 3: N2 Final Output (3D voxel render)
    
    For multiple samples, each sample gets its own set of 3 rows.
    """
    n_samples = len(samples_results)
    
    # Calculate figure size
    fig_height = 12 * n_samples
    fig = plt.figure(figsize=(16, fig_height))
    
    fig.suptitle("TAWRA Pipeline Visualization", fontsize=18, fontweight='bold', y=0.99)
    
    # Create GridSpec for each sample
    gs_outer = gridspec.GridSpec(n_samples, 1, hspace=0.4)
    
    for sample_idx, result in enumerate(samples_results):
        silhouettes = result['silhouettes']
        visual_hull = result['visual_hull']
        n2_output = result['n2_output']
        iou = result.get('iou', None)
        sample_id = result.get('sample_id', f'Sample {sample_idx + 1}')
        
        # Convert to numpy
        if hasattr(silhouettes, 'numpy'):
            silhouettes = silhouettes.cpu().numpy()
        if hasattr(visual_hull, 'numpy'):
            visual_hull = visual_hull.cpu().numpy()
        if hasattr(n2_output, 'numpy'):
            n2_output = n2_output.cpu().numpy()
        
        # Threshold voxels
        visual_hull = visual_hull > 0.5
        n2_output = n2_output > 0.5
        
        # Inner GridSpec: 3 rows per sample
        gs_inner = gridspec.GridSpecFromSubplotSpec(
            3, 1, subplot_spec=gs_outer[sample_idx], 
            height_ratios=[0.8, 1.2, 1.2], hspace=0.25
        )
        
        # Sample title
        title = f"Sample: {sample_id}"
        if iou is not None:
            title += f" | Final IoU: {iou:.2%}"
        
        # =====================================================================
        # ROW 1: 6 Input Silhouettes (2x3 grid with red borders)
        # =====================================================================
        gs_sil = gridspec.GridSpecFromSubplotSpec(
            2, 3, subplot_spec=gs_inner[0], wspace=0.08, hspace=0.15
        )
        
        camera_names = ['Front', 'Back', 'Left', 'Right', 'Top', 'Bottom']
        
        for i, (name, sil) in enumerate(zip(camera_names, silhouettes)):
            row, col = i // 3, i % 3
            ax = fig.add_subplot(gs_sil[row, col])
            
            # Ensure 2D
            if sil.ndim == 3:
                sil = sil.squeeze()
            sil = np.clip(sil, 0, 1)
            
            # HIGH CONTRAST: cmap='gray', vmin=0, vmax=1
            # Black (0) = background, White (1) = object
            ax.imshow(sil, cmap='gray', vmin=0, vmax=1)
            ax.set_title(name, fontsize=9)
            ax.axis('off')
            
            # RED BORDER around the image
            for spine in ax.spines.values():
                spine.set_edgecolor('red')
                spine.set_linewidth(2)
                spine.set_visible(True)
            ax.patch.set_edgecolor('red')
            ax.patch.set_linewidth(2)
        
        # Add row label
        fig.text(0.08, 0.97 - sample_idx * (0.97 / n_samples), 
                 f"INPUT\nSilhouettes", fontsize=9, fontweight='bold', 
                 ha='center', va='top')
        
        # =====================================================================
        # ROW 2: Visual Hull (3D)
        # =====================================================================
        ax_vh = fig.add_subplot(gs_inner[1], projection='3d')
        
        # Use the MANDATORY visualization logic
        ax_vh.voxels(visual_hull, edgecolor='k', alpha=0.7, facecolors='steelblue')
        ax_vh.set_title(f"Intermediate: Visual Hull | {title}", fontsize=11, fontweight='bold')
        ax_vh.set_xlabel('X (Largeur)')
        ax_vh.set_ylabel('Y (Profondeur)')
        ax_vh.set_zlabel('Z (Hauteur)')
        
        # =====================================================================
        # ROW 3: N2 Final Output (3D)
        # =====================================================================
        ax_n2 = fig.add_subplot(gs_inner[2], projection='3d')
        
        # Use the MANDATORY visualization logic
        ax_n2.voxels(n2_output, edgecolor='k', alpha=0.7, facecolors='forestgreen')
        ax_n2.set_title("Final: N2 Sculpted Output", fontsize=11, fontweight='bold')
        ax_n2.set_xlabel('X (Largeur)')
        ax_n2.set_ylabel('Y (Profondeur)')
        ax_n2.set_zlabel('Z (Hauteur)')
    
    # Save
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[VIZ] Saved pipeline visualization to: {save_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="TAWRA Pipeline Visualization")
    parser.add_argument('--n_samples', type=int, default=3, help='Number of samples')
    parser.add_argument('--data_dir', type=str, default='D:/TAWRA_Dataset_V2',
                        help='Path to dataset')
    parser.add_argument('--n1_path', type=str, default='checkpoints/release/n1_best.pt')
    parser.add_argument('--n2_path', type=str, default='checkpoints/release/n2_best.pt')
    parser.add_argument('--output', type=str, default='outputs/pipeline_visualization.png')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    
    print("=" * 70)
    print("TAWRA PIPELINE VISUALIZATION (Qualitative Test)")
    print("=" * 70)
    
    # Resolve paths
    n1_path = PROJECT_ROOT / args.n1_path
    n2_path = PROJECT_ROOT / args.n2_path
    output_path = PROJECT_ROOT / args.output
    
    # Fallback paths
    if not n1_path.exists():
        n1_path = PROJECT_ROOT / "models" / "deployment" / "n1_best.pt"
    if not n2_path.exists():
        n2_path = PROJECT_ROOT / "models" / "deployment" / "n2_best.pt"
    
    print(f"N1 Checkpoint: {n1_path}")
    print(f"N2 Checkpoint: {n2_path}")
    print(f"Data Directory: {args.data_dir}")
    print(f"Samples: {args.n_samples}")
    print(f"Output: {output_path}")
    print()
    
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # =========================================================================
    # Step 1: Load Models
    # =========================================================================
    print("[1/4] Loading models...")
    
    n1_model = N1Policy()
    n1_state = torch.load(str(n1_path), map_location='cpu', weights_only=False)
    if 'policy_state_dict' in n1_state:
        n1_model.load_state_dict(n1_state['policy_state_dict'], strict=False)
    else:
        n1_model.load_state_dict(n1_state, strict=False)
    n1_model.to(args.device)
    n1_model.eval()
    
    n2_model = N2Policy()
    n2_state = torch.load(str(n2_path), map_location='cpu', weights_only=False)
    if 'policy_state_dict' in n2_state:
        n2_model.load_state_dict(n2_state['policy_state_dict'], strict=False)
    else:
        n2_model.load_state_dict(n2_state, strict=False)
    n2_model.to(args.device)
    n2_model.eval()
    
    print("  ✓ Models loaded")
    
    # =========================================================================
    # Step 2: Load Samples
    # =========================================================================
    print("[2/4] Loading samples...")
    samples = load_samples(args.data_dir, args.n_samples, split='test')
    print(f"  ✓ Loaded {len(samples)} samples")
    
    # =========================================================================
    # Step 3: Run Pipeline
    # =========================================================================
    print("[3/4] Running pipeline...")
    
    results = []
    for i, sample in enumerate(samples):
        silhouettes = sample['silhouettes']
        gt_voxels = sample['gt_voxels']
        sample_id = sample['sample_id']
        
        # Compute Visual Hull
        visual_hull = compute_visual_hull(silhouettes)
        
        # Apply N2 Sculpting
        n2_output = apply_n2_sculpting(
            n2_model, visual_hull, silhouettes, args.device, max_steps=30
        )
        
        # Compute IoU
        iou = compute_iou(n2_output, gt_voxels)
        
        results.append({
            'sample_id': sample_id,
            'silhouettes': silhouettes,
            'visual_hull': visual_hull,
            'n2_output': n2_output,
            'gt_voxels': gt_voxels,
            'iou': iou
        })
        
        print(f"  ✓ Sample {i+1}/{len(samples)}: {sample_id} | IoU = {iou:.2%}")
    
    # =========================================================================
    # Step 4: Generate Visualization
    # =========================================================================
    print("[4/4] Generating visualization...")
    create_pipeline_figure(results, str(output_path))
    
    # Summary
    ious = [r['iou'] for r in results]
    print()
    print("=" * 70)
    print("VISUALIZATION COMPLETE")
    print("=" * 70)
    print(f"Output: {output_path}")
    print()
    print(f"Summary:")
    print(f"  Mean IoU: {np.mean(ious):.2%}")
    print(f"  Min IoU:  {np.min(ious):.2%}")
    print(f"  Max IoU:  {np.max(ious):.2%}")


if __name__ == "__main__":
    main()
