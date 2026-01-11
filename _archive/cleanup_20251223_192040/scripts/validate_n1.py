"""
TAWRA N1 Validation Script - "The Gatekeeper"
==============================================

Validates N1 (Smart Packer) based on SAFETY metrics, not volume comparison.

Key Insight:
- OBB is a convex box, VH is a tighter non-convex shape
- Volume(OBB) >= Volume(VH) is MATHEMATICALLY NORMAL
- What matters is: Does the OBB CONTAIN the object?

Metrics:
1. Coverage/Recall: GT voxels inside OBB / Total GT voxels (Target: >98%)
2. Axis Alignment Benefit: Volume(OBB) < Volume(AABB) means rotation helps

Usage:
    python scripts/validate_n1.py --n1_checkpoint models/deployment/n1_best.pt --n_samples 10

Author: TAWRA Team
Date: December 2025
"""

import sys
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from src.data.dataset import TAWRADataset, VIEW_NAMES


# =============================================================================
# N1 POLICY (for loading checkpoint)
# =============================================================================

class N1Policy(nn.Module):
    """N1 Policy network for inference."""
    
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
        x = self.conv(silhouettes)
        x = x.view(x.size(0), -1)
        x = self.sil_fc(x)
        
        obb_feat = self.obb_encoder(obb_params)
        combined = torch.cat([x, obb_feat], dim=-1)
        features = self.backbone(combined)
        
        return self.actor_mean(features)


# =============================================================================
# OBB GEOMETRY UTILITIES
# =============================================================================

def obb_to_voxel_mask(
    center: np.ndarray,
    extents: np.ndarray, 
    rotation: np.ndarray,
    resolution: int = 64
) -> np.ndarray:
    """
    Convert OBB parameters to a 3D voxel mask.
    
    NOTE: N1 uses coordinates in [0, 1] range (center around 0.5)
    
    Args:
        center: (3,) center in [0, 1]
        extents: (3,) half-dimensions [0, 0.5]
        rotation: (3,) Euler angles in radians
        resolution: Voxel grid resolution
    
    Returns:
        mask: (resolution, resolution, resolution) binary mask
    """
    # Create rotation matrix from Euler angles
    rx, ry, rz = rotation
    
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(rx), -np.sin(rx)],
        [0, np.sin(rx), np.cos(rx)]
    ])
    Ry = np.array([
        [np.cos(ry), 0, np.sin(ry)],
        [0, 1, 0],
        [-np.sin(ry), 0, np.cos(ry)]
    ])
    Rz = np.array([
        [np.cos(rz), -np.sin(rz), 0],
        [np.sin(rz), np.cos(rz), 0],
        [0, 0, 1]
    ])
    R = Rz @ Ry @ Rx
    R_inv = R.T  # Inverse rotation
    
    # Create voxel grid coordinates in [0, 1] range (matching N1 training)
    coords = np.linspace(0, 1, resolution)
    xx, yy, zz = np.meshgrid(coords, coords, coords, indexing='ij')
    
    # Shift to OBB center
    xx_shifted = xx - center[0]
    yy_shifted = yy - center[1]
    zz_shifted = zz - center[2]
    
    # Stack and apply inverse rotation to get local OBB coordinates
    points = np.stack([xx_shifted.ravel(), yy_shifted.ravel(), zz_shifted.ravel()], axis=0)
    local_points = R_inv @ points
    
    # Check if inside box (in local frame, box is axis-aligned)
    inside_x = np.abs(local_points[0]) <= extents[0]
    inside_y = np.abs(local_points[1]) <= extents[1]
    inside_z = np.abs(local_points[2]) <= extents[2]
    inside = inside_x & inside_y & inside_z
    
    mask = inside.reshape(resolution, resolution, resolution).astype(np.float32)
    return mask


def compute_aabb_from_voxels(voxels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Axis-Aligned Bounding Box from voxel grid.
    
    Uses [0, 1] coordinate system to match N1 training.
    
    Returns:
        center: (3,) center in [0, 1]
        extents: (3,) half-dimensions
    """
    occupied = np.where(voxels > 0.5)
    
    if len(occupied[0]) == 0:
        return np.array([0.5, 0.5, 0.5]), np.ones(3) * 0.1
    
    resolution = voxels.shape[0]
    
    # Get bounds in voxel coordinates
    min_coords = np.array([occupied[i].min() for i in range(3)])
    max_coords = np.array([occupied[i].max() for i in range(3)])
    
    # Convert to normalized coordinates [0, 1]
    center = ((min_coords + max_coords) / 2.0 / resolution).astype(np.float32)
    extents = ((max_coords - min_coords + 1) / 2.0 / resolution).astype(np.float32)
    
    return center, extents


def compute_obb_volume(extents: np.ndarray) -> float:
    """Compute OBB volume from extents."""
    return 8.0 * extents[0] * extents[1] * extents[2]


def compute_aabb_volume(extents: np.ndarray) -> float:
    """Compute AABB volume from extents."""
    return 8.0 * extents[0] * extents[1] * extents[2]


# =============================================================================
# N1 VALIDATION METRICS
# =============================================================================

def compute_coverage(gt_voxels: np.ndarray, obb_mask: np.ndarray) -> float:
    """
    Compute Coverage/Recall: What fraction of GT is inside the OBB?
    
    Formula: (GT & OBB).sum() / GT.sum()
    Target: > 98%
    """
    gt_binary = gt_voxels > 0.5
    obb_binary = obb_mask > 0.5
    
    gt_total = gt_binary.sum()
    if gt_total == 0:
        return 1.0
    
    intersection = (gt_binary & obb_binary).sum()
    coverage = intersection / gt_total
    
    return float(coverage)


def compute_precision(gt_voxels: np.ndarray, obb_mask: np.ndarray) -> float:
    """
    Compute Precision: What fraction of OBB contains actual object?
    
    Formula: (GT & OBB).sum() / OBB.sum()
    """
    gt_binary = gt_voxels > 0.5
    obb_binary = obb_mask > 0.5
    
    obb_total = obb_binary.sum()
    if obb_total == 0:
        return 0.0
    
    intersection = (gt_binary & obb_binary).sum()
    precision = intersection / obb_total
    
    return float(precision)


def check_orientation_benefit(
    obb_extents: np.ndarray,
    aabb_extents: np.ndarray
) -> Dict:
    """
    Check if OBB rotation provides volume reduction vs AABB.
    
    If Volume(OBB) < Volume(AABB), N1 is successfully optimizing orientation.
    """
    vol_obb = compute_obb_volume(obb_extents)
    vol_aabb = compute_aabb_volume(aabb_extents)
    
    ratio = vol_obb / max(vol_aabb, 1e-6)
    benefit = vol_aabb - vol_obb
    
    return {
        'obb_volume': vol_obb,
        'aabb_volume': vol_aabb,
        'volume_ratio': ratio,
        'volume_saved': benefit,
        'orientation_helps': ratio < 1.0
    }


# =============================================================================
# N1 INFERENCE
# =============================================================================

def run_n1_inference(
    model: N1Policy,
    silhouettes: np.ndarray,
    gt_voxels: np.ndarray,
    max_steps: int = 50,
    device: str = 'cpu'
) -> Dict:
    """Run N1 to predict OBB parameters - matches training env."""
    model.eval()
    
    sil_t = torch.from_numpy(silhouettes).float().unsqueeze(0).to(device)
    
    # Initialize from GT voxel bounding box (like training env does)
    occupied = np.where(gt_voxels > 0.5)
    resolution = gt_voxels.shape[0]
    
    if len(occupied[0]) > 0:
        min_coords = np.array([occupied[i].min() for i in range(3)])
        max_coords = np.array([occupied[i].max() for i in range(3)])
        
        # Center and extents in [0, 1] normalized space
        center = ((min_coords + max_coords) / 2.0 / resolution).astype(np.float32)
        extents = ((max_coords - min_coords + 1) / 2.0 / resolution).astype(np.float32)
        extents = np.clip(extents, 0.05, 0.5)
    else:
        center = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        extents = np.array([0.2, 0.2, 0.2], dtype=np.float32)
    
    rotation = np.zeros(3, dtype=np.float32)
    
    # Build OBB params
    obb = np.concatenate([center, extents, rotation])
    
    # Action scales matching training
    action_scales = np.array([0.05, 0.05, 0.05, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02])
    
    with torch.no_grad():
        for step in range(max_steps):
            obb_t = torch.from_numpy(obb).float().unsqueeze(0).to(device)
            action = model(sil_t, obb_t).squeeze().cpu().numpy()
            
            # Apply scaled actions
            delta = action * action_scales
            
            # Update OBB with proper clamps (matching training env)
            obb[:3] = np.clip(obb[:3] + delta[:3], 0.05, 0.95)  # center
            obb[3:6] = np.clip(obb[3:6] + delta[3:6], 0.05, 0.5)  # extents
            obb[6:9] = np.clip(obb[6:9] + delta[6:9], -np.pi/4, np.pi/4)  # rotation
    
    return {
        'center': obb[:3],
        'extents': obb[3:6],
        'rotation': obb[6:9],
        'obb_params': obb
    }


# =============================================================================
# VISUALIZATION
# =============================================================================

def visualize_n1_validation(
    gt_voxels: np.ndarray,
    obb_center: np.ndarray,
    obb_extents: np.ndarray,
    obb_rotation: np.ndarray,
    coverage: float,
    asset_name: str,
    save_path: Optional[str] = None
):
    """
    Generate "Proof of Life" visualization.
    
    - Grey: Ground Truth voxels
    - Red Wireframe: OBB around GT
    """
    fig = plt.figure(figsize=(12, 5))
    
    # --- 3D View ---
    ax1 = fig.add_subplot(121, projection='3d')
    
    # Plot GT voxels (grey)
    occupied = np.where(gt_voxels > 0.5)
    if len(occupied[0]) > 0:
        # Subsample for speed
        n_points = len(occupied[0])
        if n_points > 2000:
            indices = np.random.choice(n_points, 2000, replace=False)
            x = occupied[0][indices]
            y = occupied[1][indices]
            z = occupied[2][indices]
        else:
            x, y, z = occupied
        
        resolution = gt_voxels.shape[0]
        # Use [0, 1] coordinates
        x_norm = x / resolution
        y_norm = y / resolution
        z_norm = z / resolution
        
        ax1.scatter(x_norm, y_norm, z_norm, c='gray', alpha=0.3, s=1, label='GT Voxels')
    
    # Plot OBB wireframe (red)
    vertices = get_obb_vertices(obb_center, obb_extents, obb_rotation)
    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # Bottom face
        [4, 5], [5, 6], [6, 7], [7, 4],  # Top face
        [0, 4], [1, 5], [2, 6], [3, 7]   # Vertical edges
    ]
    
    for edge in edges:
        pts = vertices[edge]
        ax1.plot3D(pts[:, 0], pts[:, 1], pts[:, 2], 'r-', linewidth=2)
    
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title(f'{asset_name}\nCoverage: {coverage:.1%}')
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_zlim(0, 1)
    
    # --- 2D Projections ---
    ax2 = fig.add_subplot(122)
    
    # Project GT and OBB to XY plane
    gt_proj = gt_voxels.max(axis=2)
    obb_mask = obb_to_voxel_mask(obb_center, obb_extents, obb_rotation, gt_voxels.shape[0])
    obb_proj = obb_mask.max(axis=2)
    
    # Overlay
    overlay = np.zeros((*gt_proj.shape, 3))
    overlay[:, :, 0] = obb_proj * 0.5  # Red for OBB
    overlay[:, :, 1] = gt_proj * 0.8    # Green for GT
    overlay[:, :, 2] = gt_proj * 0.8    # Blue for GT (makes it grey-ish)
    
    ax2.imshow(overlay.transpose(1, 0, 2), origin='lower')
    ax2.set_title('XY Projection\nGreen=GT, Red=OBB')
    ax2.axis('off')
    
    # Status
    status = "✓ N1 PASSED" if coverage >= 0.98 else "⚠ N1 CHECK"
    fig.suptitle(f"N1 Validation: {status}", fontsize=14, fontweight='bold',
                 color='green' if coverage >= 0.98 else 'orange')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def get_obb_vertices(center: np.ndarray, extents: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Get the 8 vertices of an OBB."""
    # Local vertices (axis-aligned box)
    local_vertices = np.array([
        [-1, -1, -1],
        [+1, -1, -1],
        [+1, +1, -1],
        [-1, +1, -1],
        [-1, -1, +1],
        [+1, -1, +1],
        [+1, +1, +1],
        [-1, +1, +1],
    ], dtype=np.float32)
    
    # Scale by extents
    local_vertices = local_vertices * extents
    
    # Rotation matrix
    rx, ry, rz = rotation
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    
    # Rotate and translate
    world_vertices = (R @ local_vertices.T).T + center
    
    return world_vertices


# =============================================================================
# MAIN VALIDATION ROUTINE
# =============================================================================

def validate_n1(
    checkpoint_path: str,
    data_dir: str,
    n_samples: int = 10,
    output_dir: str = 'outputs/n1_validation',
    device: str = 'cpu',
    coverage_threshold: float = 0.98
) -> Dict:
    """
    Run N1 validation on a batch of assets.
    
    Returns:
        Report with per-asset and aggregate metrics
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("N1 VALIDATION - The Gatekeeper")
    print("=" * 70)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Data: {data_dir}")
    print(f"Samples: {n_samples}")
    print(f"Coverage threshold: {coverage_threshold:.0%}")
    print("=" * 70)
    
    # Load model
    model = N1Policy()
    if Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if 'policy_state_dict' in state:
            model.load_state_dict(state['policy_state_dict'], strict=False)
        else:
            model.load_state_dict(state, strict=False)
        print(f"✓ Model loaded from {checkpoint_path}")
    else:
        print(f"✗ Checkpoint not found: {checkpoint_path}")
        return {'status': 'FAILED', 'reason': 'Checkpoint not found'}
    
    model.to(device)
    model.eval()
    
    # Load dataset
    dataset = TAWRADataset(data_dir=data_dir)
    print(f"✓ Dataset loaded: {len(dataset)} assets")
    
    # Validate samples
    results = []
    
    for i in range(min(n_samples, len(dataset))):
        silhouettes, gt_voxels = dataset[i]
        asset_name = f"asset_{i:04d}"
        
        # Run N1 (pass gt_voxels for proper initialization)
        obb_result = run_n1_inference(model, silhouettes, gt_voxels, device=device)
        
        # Create OBB mask
        obb_mask = obb_to_voxel_mask(
            obb_result['center'],
            obb_result['extents'],
            obb_result['rotation'],
            resolution=gt_voxels.shape[0]
        )
        
        # Compute metrics
        coverage = compute_coverage(gt_voxels, obb_mask)
        precision = compute_precision(gt_voxels, obb_mask)
        
        # Compute AABB for comparison
        aabb_center, aabb_extents = compute_aabb_from_voxels(gt_voxels)
        orientation_check = check_orientation_benefit(obb_result['extents'], aabb_extents)
        
        # Status
        passed = coverage >= coverage_threshold
        status = "SUCCESS" if passed else "CHECK"
        
        result = {
            'asset': asset_name,
            'coverage': float(coverage),
            'precision': float(precision),
            'obb_volume': float(orientation_check['obb_volume']),
            'aabb_volume': float(orientation_check['aabb_volume']),
            'volume_ratio': float(orientation_check['volume_ratio']),
            'orientation_helps': bool(orientation_check['orientation_helps']),
            'passed': bool(passed)
        }
        results.append(result)
        
        # Print result
        orientation_symbol = "↻" if orientation_check['orientation_helps'] else "□"
        print(f"{asset_name}: Coverage = {coverage:.1%} -> N1 {status} {orientation_symbol}")
        
        # Generate visualization
        viz_path = output_path / f"{asset_name}_validation.png"
        visualize_n1_validation(
            gt_voxels,
            obb_result['center'],
            obb_result['extents'],
            obb_result['rotation'],
            coverage,
            asset_name,
            save_path=str(viz_path)
        )
    
    # Aggregate metrics
    coverages = [r['coverage'] for r in results]
    precisions = [r['precision'] for r in results]
    passed_count = sum(1 for r in results if r['passed'])
    orientation_helps_count = sum(1 for r in results if r['orientation_helps'])
    
    print("\n" + "=" * 70)
    print("AGGREGATE RESULTS")
    print("=" * 70)
    print(f"Average Coverage:   {np.mean(coverages):.1%} (Target: >{coverage_threshold:.0%})")
    print(f"Min Coverage:       {np.min(coverages):.1%}")
    print(f"Max Coverage:       {np.max(coverages):.1%}")
    print(f"Average Precision:  {np.mean(precisions):.1%}")
    print(f"Passed:             {passed_count}/{len(results)} assets")
    print(f"Orientation Helps:  {orientation_helps_count}/{len(results)} assets")
    print("=" * 70)
    
    # Final verdict
    all_passed = passed_count == len(results)
    if all_passed:
        print("\n" + "=" * 70)
        print("✓ ✓ ✓  N1 STATUS: PASSED  ✓ ✓ ✓")
        print("The N1 Smart Packer is validated. Do NOT modify N1.")
        print("Proceed to debugging N2 (Sculptor) reward function.")
        print("=" * 70)
    else:
        print("\n" + "=" * 70)
        print(f"⚠ N1 STATUS: {passed_count}/{len(results)} PASSED")
        print("Review failed assets before proceeding.")
        print("=" * 70)
    
    # Save report
    report = {
        'status': 'PASSED' if all_passed else 'PARTIAL',
        'coverage_threshold': coverage_threshold,
        'samples_tested': len(results),
        'samples_passed': passed_count,
        'average_coverage': float(np.mean(coverages)),
        'min_coverage': float(np.min(coverages)),
        'max_coverage': float(np.max(coverages)),
        'average_precision': float(np.mean(precisions)),
        'orientation_benefit_rate': orientation_helps_count / len(results),
        'results': results
    }
    
    report_path = output_path / 'validation_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved: {report_path}")
    
    return report


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='N1 Validation - The Gatekeeper')
    parser.add_argument('--n1_checkpoint', type=str, 
                        default='models/deployment/n1_best.pt',
                        help='Path to N1 checkpoint')
    parser.add_argument('--data_dir', type=str, 
                        default='D:/TAWRA_Dataset_V2',
                        help='Dataset path')
    parser.add_argument('--n_samples', type=int, default=10,
                        help='Number of samples to validate')
    parser.add_argument('--output_dir', type=str, 
                        default='outputs/n1_validation',
                        help='Output directory for visualizations')
    parser.add_argument('--coverage_threshold', type=float, default=0.98,
                        help='Minimum coverage to pass (default: 0.98)')
    parser.add_argument('--device', type=str, default='cpu')
    
    args = parser.parse_args()
    
    validate_n1(
        checkpoint_path=args.n1_checkpoint,
        data_dir=args.data_dir,
        n_samples=args.n_samples,
        output_dir=args.output_dir,
        coverage_threshold=args.coverage_threshold,
        device=args.device
    )


if __name__ == "__main__":
    main()
