#!/usr/bin/env python
"""
N2 Sculpting Results Visualization
====================================

Visualize 3D sculpted results vs Ground Truth with silhouette comparison.

Author: TAWRA Team
Date: December 2025
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import TAWRADataset
from core.geometry.visual_hull import compute_visual_hull


# =============================================================================
# N1 POLICY (for OBB generation)
# =============================================================================

class N1Policy(torch.nn.Module):
    """N1 Policy for OBB prediction."""
    
    def __init__(self, feature_dim=256, hidden_dim=128, action_dim=9):
        super().__init__()
        
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(6, 32, 3, stride=2, padding=1), torch.nn.ReLU(),
            torch.nn.Conv2d(32, 64, 3, stride=2, padding=1), torch.nn.ReLU(),
            torch.nn.Conv2d(64, 128, 3, stride=2, padding=1), torch.nn.ReLU(),
            torch.nn.Conv2d(128, 256, 3, stride=2, padding=1), torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d((2, 2))
        )
        
        self.sil_fc = torch.nn.Sequential(
            torch.nn.Linear(256 * 4, feature_dim),
            torch.nn.LayerNorm(feature_dim),
            torch.nn.ReLU()
        )
        
        self.obb_encoder = torch.nn.Sequential(
            torch.nn.Linear(9, 64),
            torch.nn.LayerNorm(64),
            torch.nn.ReLU()
        )
        
        self.backbone = torch.nn.Sequential(
            torch.nn.Linear(feature_dim + 64, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.ReLU()
        )
        
        self.actor_mean = torch.nn.Linear(hidden_dim, action_dim)
    
    def forward(self, silhouettes, obb_params):
        x = self.conv(silhouettes)
        x = x.view(x.size(0), -1)
        x = self.sil_fc(x)
        obb_feat = self.obb_encoder(obb_params)
        combined = torch.cat([x, obb_feat], dim=-1)
        features = self.backbone(combined)
        return self.actor_mean(features)


def load_n1(checkpoint_path, device='cpu'):
    """Load N1 model."""
    model = N1Policy()
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if 'policy_state_dict' in state:
        model.load_state_dict(state['policy_state_dict'], strict=False)
    else:
        model.load_state_dict(state, strict=False)
    model.eval()
    return model


def run_n1_inference(model, silhouettes, gt_voxels, device='cpu'):
    """Run N1 to get OBB."""
    sil_t = torch.from_numpy(silhouettes).float().unsqueeze(0).to(device)
    
    occupied = np.where(gt_voxels > 0.5)
    resolution = gt_voxels.shape[0]
    
    if len(occupied[0]) > 0:
        min_coords = np.array([occupied[i].min() for i in range(3)])
        max_coords = np.array([occupied[i].max() for i in range(3)])
        center = ((min_coords + max_coords) / 2.0 / resolution).astype(np.float32)
        extents = ((max_coords - min_coords + 1) / 2.0 / resolution * 1.2).astype(np.float32)
        extents = np.clip(extents, 0.05, 0.5)
    else:
        center = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        extents = np.array([0.25, 0.25, 0.25], dtype=np.float32)
    
    rotation = np.zeros(3, dtype=np.float32)
    obb = np.concatenate([center, extents, rotation])
    
    action_scales = np.array([0.05, 0.05, 0.05, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02])
    
    with torch.no_grad():
        for _ in range(50):
            obb_t = torch.from_numpy(obb).float().unsqueeze(0).to(device)
            action = model(sil_t, obb_t).squeeze().cpu().numpy()
            delta = action * action_scales
            obb[:3] = np.clip(obb[:3] + delta[:3], 0.05, 0.95)
            obb[3:6] = np.clip(obb[3:6] + delta[3:6], 0.05, 0.5)
            obb[6:9] = np.clip(obb[6:9] + delta[6:9], -np.pi/4, np.pi/4)
    
    return {'center': obb[:3], 'extents': obb[3:6], 'rotation': obb[6:9]}


def create_obb_mask(obb, resolution):
    """Create OBB voxel mask."""
    center, extents, rotation = obb['center'], obb['extents'] * 1.05, obb['rotation']
    
    coords = np.linspace(0, 1, resolution)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing='ij')
    X, Y, Z = X - center[0], Y - center[1], Z - center[2]
    
    rx, ry, rz = rotation
    cos_x, sin_x = np.cos(-rx), np.sin(-rx)
    cos_y, sin_y = np.cos(-ry), np.sin(-ry)
    cos_z, sin_z = np.cos(-rz), np.sin(-rz)
    
    X_new = X * cos_z - Y * sin_z
    Y = X * sin_z + Y * cos_z
    X = X_new
    X_new = X * cos_y + Z * sin_y
    Z = -X * sin_y + Z * cos_y
    X = X_new
    Y_new = Y * cos_x - Z * sin_x
    Z = Y * sin_x + Z * cos_x
    Y = Y_new
    
    inside = (np.abs(X) <= extents[0]) & (np.abs(Y) <= extents[1]) & (np.abs(Z) <= extents[2])
    return inside.astype(np.float32)


# =============================================================================
# SCULPTING SIMULATION (without trained N2, use heuristic)
# =============================================================================

def simulate_sculpting(visual_hull, obb_mask, gt_voxels, n_steps=100):
    """
    Simulate N2 sculpting by iteratively removing excess voxels.
    This shows what the optimal sculpting would achieve.
    """
    from scipy.ndimage import binary_dilation, binary_erosion
    
    # Start from VH ∩ OBB
    current = (visual_hull * obb_mask).copy()
    gt = gt_voxels > 0.5
    
    history = [current.copy()]
    
    for step in range(n_steps):
        filled = current > 0.5
        excess = filled & ~gt
        
        if excess.sum() == 0:
            break
        
        # Find surface excess voxels
        dilated_empty = binary_dilation(~filled)
        surface_excess = excess & dilated_empty
        
        if surface_excess.sum() == 0:
            break
        
        # Remove some surface excess voxels
        indices = np.where(surface_excess)
        n_remove = min(8, len(indices[0]))
        
        for i in range(n_remove):
            idx = np.random.randint(len(indices[0]))
            current[indices[0][idx], indices[1][idx], indices[2][idx]] = 0
        
        if step % 20 == 0:
            history.append(current.copy())
    
    history.append(current.copy())
    return current, history


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def visualize_3d_comparison(gt_voxels, sculpted_voxels, visual_hull, title="Sculpting Result"):
    """
    Create 3D visualization comparing GT, Sculpted, and Visual Hull.
    """
    fig = plt.figure(figsize=(18, 6))
    
    # 1. Ground Truth
    ax1 = fig.add_subplot(131, projection='3d')
    gt = gt_voxels > 0.5
    ax1.voxels(gt, facecolors='green', edgecolor='darkgreen', alpha=0.7, linewidth=0.1)
    ax1.set_title(f'Ground Truth\n({gt.sum()} voxels)', fontsize=12)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    
    # 2. Visual Hull (what we start with)
    ax2 = fig.add_subplot(132, projection='3d')
    vh = visual_hull > 0.5
    ax2.voxels(vh, facecolors='blue', edgecolor='darkblue', alpha=0.5, linewidth=0.1)
    ax2.set_title(f'Visual Hull (Initial)\n({vh.sum()} voxels)', fontsize=12)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    
    # 3. Sculpted Result
    ax3 = fig.add_subplot(133, projection='3d')
    sculpted = sculpted_voxels > 0.5
    
    # Color by correctness
    colors = np.zeros(sculpted.shape + (4,))
    tp = gt & sculpted
    fp = ~gt & sculpted
    
    colors[tp] = [0.2, 0.8, 0.2, 0.8]  # Green for correct
    colors[fp] = [0.8, 0.2, 0.2, 0.8]  # Red for excess (should have been carved)
    
    combined = tp | fp
    ax3.voxels(combined, facecolors=colors, edgecolor='k', linewidth=0.05)
    
    # Compute IoU
    intersection = (gt & sculpted).sum()
    union = (gt | sculpted).sum()
    iou = intersection / max(union, 1)
    
    ax3.set_title(f'Sculpted Result\nIoU: {iou:.3f} ({sculpted.sum()} voxels)', fontsize=12)
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig, iou


def visualize_with_silhouettes(gt_voxels, sculpted_voxels, silhouettes, title="Result vs Silhouettes"):
    """
    Create visualization with 3D result and 6 silhouette views.
    """
    fig = plt.figure(figsize=(16, 10))
    
    # 3D Comparison (top row, spanning 2 columns)
    ax_gt = fig.add_subplot(2, 4, 1, projection='3d')
    gt = gt_voxels > 0.5
    ax_gt.voxels(gt, facecolors='green', edgecolor='darkgreen', alpha=0.7, linewidth=0.1)
    ax_gt.set_title(f'GT ({gt.sum()} vox)', fontsize=10)
    
    ax_sculpt = fig.add_subplot(2, 4, 2, projection='3d')
    sculpted = sculpted_voxels > 0.5
    
    # Color coding
    tp = gt & sculpted
    fp = ~gt & sculpted
    fn = gt & ~sculpted
    
    colors = np.zeros(sculpted_voxels.shape + (4,))
    colors[tp] = [0.2, 0.8, 0.2, 0.8]
    colors[fp] = [0.2, 0.2, 0.9, 0.8]
    
    combined = tp | fp
    ax_sculpt.voxels(combined, facecolors=colors, edgecolor='k', linewidth=0.05)
    
    iou = (gt & sculpted).sum() / max((gt | sculpted).sum(), 1)
    ax_sculpt.set_title(f'Sculpted (IoU: {iou:.3f})', fontsize=10)
    
    # Error map 3D
    ax_error = fig.add_subplot(2, 4, 3, projection='3d')
    error_colors = np.zeros(gt_voxels.shape + (4,))
    error_colors[tp] = [0.2, 0.8, 0.2, 0.6]  # Green = correct
    error_colors[fp] = [0.2, 0.2, 0.9, 0.8]  # Blue = excess
    error_colors[fn] = [0.9, 0.2, 0.2, 0.8]  # Red = missing
    
    error_combined = tp | fp | fn
    ax_error.voxels(error_combined, facecolors=error_colors, edgecolor='k', linewidth=0.02)
    ax_error.set_title('Error Map\n🟢TP 🔵FP 🔴FN', fontsize=10)
    
    # Statistics
    ax_stats = fig.add_subplot(2, 4, 4)
    ax_stats.axis('off')
    
    precision = tp.sum() / max(sculpted.sum(), 1)
    recall = tp.sum() / max(gt.sum(), 1)
    
    stats_text = f"""
    METRICS
    ═══════════════════
    IoU:       {iou:.4f}
    Precision: {precision:.4f}
    Recall:    {recall:.4f}
    
    VOXEL COUNTS
    ═══════════════════
    GT:        {gt.sum():,}
    Sculpted:  {sculpted.sum():,}
    
    True Pos:  {tp.sum():,}
    False Pos: {fp.sum():,}
    False Neg: {fn.sum():,}
    """
    ax_stats.text(0.1, 0.9, stats_text, transform=ax_stats.transAxes, 
                  fontsize=11, verticalalignment='top', fontfamily='monospace',
                  bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Bottom row: 6 silhouettes
    view_names = ['Front (+Z)', 'Back (-Z)', 'Left (-X)', 'Right (+X)', 'Top (+Y)', 'Bottom (-Y)']
    
    for i in range(6):
        if i < 4:
            ax = fig.add_subplot(2, 4, 5 + i)
        else:
            break  # Only show 4 silhouettes to fit
        
        ax.imshow(silhouettes[i], cmap='gray', vmin=0, vmax=1)
        ax.set_title(view_names[i], fontsize=9)
        ax.axis('off')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig, iou


def visualize_sculpting_process(history, gt_voxels, title="Sculpting Process"):
    """
    Visualize the sculpting process over time.
    """
    n_frames = min(len(history), 6)
    indices = np.linspace(0, len(history) - 1, n_frames, dtype=int)
    
    fig = plt.figure(figsize=(18, 6))
    
    gt = gt_voxels > 0.5
    
    for i, idx in enumerate(indices):
        ax = fig.add_subplot(1, n_frames, i + 1, projection='3d')
        
        state = history[idx] > 0.5
        
        # Color by correctness
        tp = gt & state
        fp = ~gt & state
        
        colors = np.zeros(state.shape + (4,))
        colors[tp] = [0.2, 0.8, 0.2, 0.8]
        colors[fp] = [0.3, 0.3, 0.9, 0.6]
        
        combined = tp | fp
        ax.voxels(combined, facecolors=colors, edgecolor='k', linewidth=0.02)
        
        iou = (gt & state).sum() / max((gt | state).sum(), 1)
        excess = fp.sum()
        
        step_label = "Initial" if idx == 0 else f"Step {idx * 20}"
        if idx == len(history) - 1:
            step_label = "Final"
        
        ax.set_title(f'{step_label}\nIoU: {iou:.3f}\nExcess: {excess}', fontsize=10)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Visualize N2 Sculpting Results")
    parser.add_argument('--n1_checkpoint', type=str, default='models/deployment/n1_best.pt')
    parser.add_argument('--data_dir', type=str, default='D:/TAWRA_Dataset_V2')
    parser.add_argument('--n_samples', type=int, default=3)
    parser.add_argument('--resolution', type=int, default=32)
    parser.add_argument('--output_dir', type=str, default='outputs/visualization')
    parser.add_argument('--show', action='store_true', help='Show plots interactively')
    
    args = parser.parse_args()
    
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("N2 SCULPTING VISUALIZATION")
    print("=" * 60)
    
    # Load N1
    print(f"Loading N1 from {args.n1_checkpoint}...")
    n1_model = load_n1(args.n1_checkpoint)
    
    # Load dataset
    print(f"Loading dataset from {args.data_dir}...")
    dataset = TAWRADataset(data_dir=args.data_dir)
    print(f"Found {len(dataset)} assets")
    
    # Process samples
    results = []
    
    for sample_idx in range(args.n_samples):
        print(f"\n{'='*60}")
        print(f"SAMPLE {sample_idx + 1}/{args.n_samples}")
        print("=" * 60)
        
        # Get random sample
        silhouettes, voxels = dataset.get_random_sample()
        
        # Resize voxels
        if voxels.shape[0] != args.resolution:
            voxels_t = torch.from_numpy(voxels).unsqueeze(0).unsqueeze(0).float()
            voxels_t = F.interpolate(voxels_t, size=(args.resolution,)*3, mode='nearest')
            voxels = voxels_t.squeeze().numpy()
        
        gt_voxels = voxels.astype(np.float32)
        
        # Compute Visual Hull
        sil_t = torch.from_numpy(silhouettes).float()
        vh = compute_visual_hull(sil_t, voxel_resolution=args.resolution)
        visual_hull = vh.numpy()
        
        # Run N1 to get OBB
        print("Running N1 inference...")
        obb = run_n1_inference(n1_model, silhouettes, voxels)
        obb_mask = create_obb_mask(obb, args.resolution)
        
        # Constrained start
        constrained_vh = visual_hull * obb_mask
        
        # Stats
        vh_voxels = (visual_hull > 0.5).sum()
        constrained_voxels = (constrained_vh > 0.5).sum()
        gt_vox_count = (gt_voxels > 0.5).sum()
        
        print(f"Visual Hull: {vh_voxels} voxels")
        print(f"After OBB constraint: {constrained_voxels} voxels")
        print(f"Ground Truth: {gt_vox_count} voxels")
        
        # Simulate sculpting
        print("Simulating sculpting process...")
        sculpted, history = simulate_sculpting(visual_hull, obb_mask, gt_voxels, n_steps=200)
        
        # Compute final IoU
        pred = sculpted > 0.5
        gt = gt_voxels > 0.5
        iou = (pred & gt).sum() / max((pred | gt).sum(), 1)
        print(f"Final IoU: {iou:.4f}")
        
        results.append({
            'sample': sample_idx,
            'iou': float(iou),
            'gt_voxels': int(gt_vox_count),
            'vh_voxels': int(vh_voxels),
            'sculpted_voxels': int(pred.sum())
        })
        
        # Generate visualizations
        print("Generating visualizations...")
        
        # 1. 3D Comparison
        fig1, _ = visualize_3d_comparison(
            gt_voxels, sculpted, visual_hull,
            title=f"Sample {sample_idx + 1}: 3D Comparison"
        )
        fig1.savefig(output_path / f'sample_{sample_idx + 1}_3d_comparison.png', dpi=150, bbox_inches='tight')
        plt.close(fig1)
        
        # 2. With silhouettes
        fig2, _ = visualize_with_silhouettes(
            gt_voxels, sculpted, silhouettes,
            title=f"Sample {sample_idx + 1}: Result vs Silhouettes"
        )
        fig2.savefig(output_path / f'sample_{sample_idx + 1}_with_silhouettes.png', dpi=150, bbox_inches='tight')
        plt.close(fig2)
        
        # 3. Sculpting process
        fig3 = visualize_sculpting_process(
            history, gt_voxels,
            title=f"Sample {sample_idx + 1}: Sculpting Process"
        )
        fig3.savefig(output_path / f'sample_{sample_idx + 1}_process.png', dpi=150, bbox_inches='tight')
        plt.close(fig3)
        
        print(f"Saved to {output_path}/sample_{sample_idx + 1}_*.png")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    avg_iou = np.mean([r['iou'] for r in results])
    print(f"Average IoU: {avg_iou:.4f}")
    
    for r in results:
        print(f"  Sample {r['sample'] + 1}: IoU = {r['iou']:.4f} "
              f"(GT: {r['gt_voxels']}, Sculpted: {r['sculpted_voxels']})")
    
    print(f"\nVisualizations saved to: {output_path}")
    print("=" * 60)
    
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
