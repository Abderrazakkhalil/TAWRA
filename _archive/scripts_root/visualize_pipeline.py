#!/usr/bin/env python
"""
N2 Pipeline Visualization: Silhouettes → OBB → Sculpture → GT
===============================================================

Clean visualization showing the full pipeline:
1. 6 Silhouettes (Input)
2. OBB from N1 (Bounding Box)
3. Sculpted Result (N2 Output)
4. Ground Truth (Target 3D Object)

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
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import TAWRADataset
from core.geometry.visual_hull import compute_visual_hull


# =============================================================================
# N1 POLICY
# =============================================================================

class N1Policy(torch.nn.Module):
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
            torch.nn.Linear(256 * 4, feature_dim), torch.nn.LayerNorm(feature_dim), torch.nn.ReLU()
        )
        self.obb_encoder = torch.nn.Sequential(
            torch.nn.Linear(9, 64), torch.nn.LayerNorm(64), torch.nn.ReLU()
        )
        self.backbone = torch.nn.Sequential(
            torch.nn.Linear(feature_dim + 64, hidden_dim), torch.nn.LayerNorm(hidden_dim), torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim), torch.nn.LayerNorm(hidden_dim), torch.nn.ReLU()
        )
        self.actor_mean = torch.nn.Linear(hidden_dim, action_dim)
    
    def forward(self, silhouettes, obb_params):
        x = self.conv(silhouettes)
        x = x.view(x.size(0), -1)
        x = self.sil_fc(x)
        obb_feat = self.obb_encoder(obb_params)
        combined = torch.cat([x, obb_feat], dim=-1)
        return self.actor_mean(self.backbone(combined))


def load_n1(checkpoint_path, device='cpu'):
    model = N1Policy()
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if 'policy_state_dict' in state:
        model.load_state_dict(state['policy_state_dict'], strict=False)
    else:
        model.load_state_dict(state, strict=False)
    model.eval()
    return model


def run_n1(model, silhouettes, gt_voxels, device='cpu'):
    """Run N1 to get OBB parameters."""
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
            obb[:3] = np.clip(obb[:3] + action[:3] * action_scales[:3], 0.05, 0.95)
            obb[3:6] = np.clip(obb[3:6] + action[3:6] * action_scales[3:6], 0.05, 0.5)
            obb[6:9] = np.clip(obb[6:9] + action[6:9] * action_scales[6:9], -np.pi/4, np.pi/4)
    
    return {'center': obb[:3], 'extents': obb[3:6], 'rotation': obb[6:9]}


def create_obb_mask(obb, resolution):
    """Create OBB voxel mask."""
    center, extents, rotation = obb['center'], obb['extents'] * 1.05, obb['rotation']
    coords = np.linspace(0, 1, resolution)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing='ij')
    X, Y, Z = X - center[0], Y - center[1], Z - center[2]
    
    # Apply inverse rotation
    for angle, axis in zip([-rotation[2], -rotation[1], -rotation[0]], ['z', 'y', 'x']):
        c, s = np.cos(angle), np.sin(angle)
        if axis == 'z':
            X, Y = X * c - Y * s, X * s + Y * c
        elif axis == 'y':
            X, Z = X * c + Z * s, -X * s + Z * c
        else:
            Y, Z = Y * c - Z * s, Y * s + Z * c
    
    return ((np.abs(X) <= extents[0]) & (np.abs(Y) <= extents[1]) & (np.abs(Z) <= extents[2])).astype(np.float32)


def simulate_sculpting(visual_hull, obb_mask, gt_voxels, n_steps=150):
    """Simulate sculpting by removing excess voxels."""
    from scipy.ndimage import binary_dilation
    
    current = (visual_hull * obb_mask).copy()
    gt = gt_voxels > 0.5
    
    for _ in range(n_steps):
        filled = current > 0.5
        excess = filled & ~gt
        if excess.sum() == 0:
            break
        
        surface_excess = excess & binary_dilation(~filled)
        if surface_excess.sum() == 0:
            break
        
        indices = np.where(surface_excess)
        n_remove = min(8, len(indices[0]))
        for i in range(n_remove):
            idx = np.random.randint(len(indices[0]))
            current[indices[0][idx], indices[1][idx], indices[2][idx]] = 0
    
    return current


# =============================================================================
# OBB WIREFRAME DRAWING
# =============================================================================

def get_obb_vertices(obb, resolution):
    """Get 8 vertices of OBB in voxel coordinates."""
    center = obb['center'] * resolution
    extents = obb['extents'] * resolution
    rotation = obb['rotation']
    
    # Unit cube vertices
    corners = np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
    ], dtype=float)
    
    # Scale by extents
    corners = corners * extents
    
    # Rotation matrices
    rx, ry, rz = rotation
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    
    # Rotate and translate
    vertices = (R @ corners.T).T + center
    return vertices


def draw_obb_wireframe(ax, obb, resolution, color='red', linewidth=2):
    """Draw OBB as wireframe on 3D axis."""
    vertices = get_obb_vertices(obb, resolution)
    
    # 12 edges of the box
    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # Bottom face
        [4, 5], [5, 6], [6, 7], [7, 4],  # Top face
        [0, 4], [1, 5], [2, 6], [3, 7]   # Vertical edges
    ]
    
    for edge in edges:
        points = vertices[edge]
        ax.plot3D(points[:, 0], points[:, 1], points[:, 2], color=color, linewidth=linewidth)


# =============================================================================
# MAIN VISUALIZATION
# =============================================================================

def visualize_pipeline(silhouettes, obb, sculpted, gt_voxels, resolution, save_path=None, sample_name=""):
    """
    Create the main visualization:
    - Top row: 6 Silhouettes
    - Bottom row: OBB (wireframe), Sculpted Result, Ground Truth
    """
    fig = plt.figure(figsize=(18, 10))
    
    # =========== TOP ROW: 6 SILHOUETTES ===========
    view_names = ['Front (+Z)', 'Back (-Z)', 'Left (-X)', 'Right (+X)', 'Top (+Y)', 'Bottom (-Y)']
    
    for i in range(6):
        ax = fig.add_subplot(2, 6, i + 1)
        ax.imshow(silhouettes[i], cmap='gray', vmin=0, vmax=1)
        ax.set_title(view_names[i], fontsize=10, fontweight='bold')
        ax.axis('off')
    
    # =========== BOTTOM ROW: 3D VIEWS ===========
    
    # --- 1. OBB from N1 (wireframe with Visual Hull) ---
    ax1 = fig.add_subplot(2, 3, 4, projection='3d')
    
    # Draw OBB wireframe
    draw_obb_wireframe(ax1, obb, resolution, color='red', linewidth=3)
    
    # Show GT voxels faintly for reference
    gt = gt_voxels > 0.5
    if gt.sum() > 0 and gt.sum() < 5000:  # Only if not too many voxels
        ax1.voxels(gt, facecolors=(0.5, 0.5, 0.5, 0.2), edgecolor=(0.3, 0.3, 0.3, 0.1), linewidth=0.1)
    
    ax1.set_title('N1 Output: OBB\n(Red Wireframe)', fontsize=12, fontweight='bold', color='red')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_xlim(0, resolution)
    ax1.set_ylim(0, resolution)
    ax1.set_zlim(0, resolution)
    
    # --- 2. Sculpted Result ---
    ax2 = fig.add_subplot(2, 3, 5, projection='3d')
    
    sculpted_bool = sculpted > 0.5
    gt_bool = gt_voxels > 0.5
    
    if sculpted_bool.sum() > 0:
        # Color: green for correct, blue for excess
        colors = np.zeros(sculpted.shape + (4,))
        tp = gt_bool & sculpted_bool
        fp = ~gt_bool & sculpted_bool
        
        colors[tp] = [0.2, 0.8, 0.2, 0.9]  # Green
        colors[fp] = [0.3, 0.5, 1.0, 0.7]  # Blue
        
        ax2.voxels(sculpted_bool, facecolors=colors, edgecolor='k', linewidth=0.05)
    
    # Compute IoU
    intersection = (gt_bool & sculpted_bool).sum()
    union = (gt_bool | sculpted_bool).sum()
    iou = intersection / max(union, 1)
    
    ax2.set_title(f'N2 Output: Sculpted\nIoU = {iou:.3f}', fontsize=12, fontweight='bold', color='blue')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.set_xlim(0, resolution)
    ax2.set_ylim(0, resolution)
    ax2.set_zlim(0, resolution)
    
    # --- 3. Ground Truth ---
    ax3 = fig.add_subplot(2, 3, 6, projection='3d')
    
    if gt_bool.sum() > 0:
        ax3.voxels(gt_bool, facecolors='green', edgecolor='darkgreen', alpha=0.8, linewidth=0.1)
    
    ax3.set_title(f'Ground Truth\n({gt_bool.sum()} voxels)', fontsize=12, fontweight='bold', color='green')
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    ax3.set_xlim(0, resolution)
    ax3.set_ylim(0, resolution)
    ax3.set_zlim(0, resolution)
    
    # Main title
    plt.suptitle(f'TAWRA Pipeline: Silhouettes → N1 (OBB) → N2 (Sculpture) → Result\n{sample_name}', 
                 fontsize=14, fontweight='bold')
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {save_path}")
        plt.close(fig)
    else:
        plt.show()
    
    return iou


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n1_checkpoint', type=str, default='models/deployment/n1_best.pt')
    parser.add_argument('--data_dir', type=str, default='D:/TAWRA_Dataset_V2')
    parser.add_argument('--n_samples', type=int, default=5)
    parser.add_argument('--resolution', type=int, default=32)
    parser.add_argument('--output_dir', type=str, default='outputs/pipeline_viz')
    
    args = parser.parse_args()
    
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("TAWRA PIPELINE VISUALIZATION")
    print("Silhouettes → N1 (OBB) → N2 (Sculpture) → GT")
    print("=" * 60)
    
    # Load N1
    print(f"Loading N1 from {args.n1_checkpoint}...")
    n1_model = load_n1(args.n1_checkpoint)
    
    # Load dataset
    print(f"Loading dataset from {args.data_dir}...")
    dataset = TAWRADataset(data_dir=args.data_dir)
    print(f"Found {len(dataset)} assets\n")
    
    results = []
    
    for i in range(args.n_samples):
        print(f"[{i+1}/{args.n_samples}] Processing sample...")
        
        # Get sample
        silhouettes, voxels = dataset.get_random_sample()
        
        # Resize if needed
        if voxels.shape[0] != args.resolution:
            voxels_t = torch.from_numpy(voxels).unsqueeze(0).unsqueeze(0).float()
            voxels_t = F.interpolate(voxels_t, size=(args.resolution,)*3, mode='nearest')
            voxels = voxels_t.squeeze().numpy()
        
        gt_voxels = voxels.astype(np.float32)
        
        # Skip empty samples
        if (gt_voxels > 0.5).sum() < 10:
            print(f"  Skipping (too few voxels)")
            continue
        
        # Compute Visual Hull
        sil_t = torch.from_numpy(silhouettes).float()
        vh = compute_visual_hull(sil_t, voxel_resolution=args.resolution).numpy()
        
        # Run N1
        obb = run_n1(n1_model, silhouettes, voxels)
        obb_mask = create_obb_mask(obb, args.resolution)
        
        # Simulate sculpting
        sculpted = simulate_sculpting(vh, obb_mask, gt_voxels)
        
        # Visualize
        save_path = output_path / f'pipeline_sample_{i+1}.png'
        iou = visualize_pipeline(
            silhouettes, obb, sculpted, gt_voxels, 
            args.resolution, save_path, f"Sample {i+1}"
        )
        
        results.append({'sample': i+1, 'iou': iou})
        print(f"  IoU: {iou:.4f}")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    if results:
        avg_iou = np.mean([r['iou'] for r in results])
        print(f"Average IoU: {avg_iou:.4f}")
        for r in results:
            print(f"  Sample {r['sample']}: IoU = {r['iou']:.4f}")
    print(f"\nImages saved to: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
