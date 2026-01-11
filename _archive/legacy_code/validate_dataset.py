"""
Test N1 (Visual Hull) and N2 (Sculpting) with TAWRA Dataset V2
==============================================================

Validates that the regenerated dataset produces proper Visual Hulls
with distinct views and good ground truth coverage.

Author: TAWRA Team
Date: December 2025
"""

import sys
import numpy as np
from pathlib import Path
import torch
import torch.nn.functional as F

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def load_asset_v2(asset_dir: Path, voxel_resolution: int = 32):
    """Load asset from TAWRA Dataset V2 format.
    
    IMPORTANT: Silhouettes and VH are computed at NATIVE resolution (64³),
    then the result is downsampled to target resolution.
    """
    from PIL import Image
    
    # Load ground truth voxels at NATIVE resolution first
    rl_data_path = asset_dir / 'rl_data.npz'
    data = np.load(rl_data_path, allow_pickle=True)
    gt_voxels_native = data['voxel_grid'].astype(np.float32)
    native_res = gt_voxels_native.shape[0]  # Usually 64
    
    # Load silhouettes at NATIVE resolution (they were generated from 64³ voxels)
    sil_dir = asset_dir / 'silhouettes'
    VIEW_NAMES = ['front', 'back', 'left', 'right', 'top', 'bottom']
    
    silhouettes = []
    for view_name in VIEW_NAMES:
        sil_path = sil_dir / f'{view_name}.png'
        if sil_path.exists():
            img = Image.open(sil_path).convert('L').resize(
                (native_res, native_res), Image.NEAREST  # Resize to native voxel res
            )
            sil = np.array(img).astype(np.float32) / 255.0
            silhouettes.append(sil)
        else:
            silhouettes.append(np.zeros((native_res, native_res), dtype=np.float32))
    
    # Return at native resolution - VH will be computed at this res
    # then downsampled along with GT
    return np.stack(silhouettes), gt_voxels_native, native_res


def compute_visual_hull(silhouettes: np.ndarray, resolution: int = 32) -> np.ndarray:
    """
    Compute Visual Hull from 6 orthographic silhouettes.
    
    Order: front, back, left, right, top, bottom
    
    IMPORTANT: The flips must match how silhouettes were generated from voxels!
    - front/back: flip horizontal (axis=1) for back
    - left/right: flip horizontal (axis=1) for right  
    - top/bottom: flip VERTICAL (axis=0) for bottom
    """
    # Start with all voxels filled
    visual_hull = np.ones((resolution, resolution, resolution), dtype=np.float32)
    
    # Front/Back: project along Z axis (axis=2)
    # Left/Right: project along X axis (axis=0)
    # Top/Bottom: project along Y axis (axis=1)
    
    # (view_idx, projection_axis, flip_horizontal, flip_vertical)
    view_configs = [
        (0, 2, False, False),   # front: project Z
        (1, 2, True, False),    # back: project Z, flip H
        (2, 0, False, False),   # left: project X
        (3, 0, True, False),    # right: project X, flip H
        (4, 1, False, False),   # top: project Y
        (5, 1, False, True),    # bottom: project Y, flip V (NOT H!)
    ]
    
    for view_idx, axis, flip_h, flip_v in view_configs:
        sil = silhouettes[view_idx]
        if flip_h:
            sil = np.flip(sil, axis=1)
        if flip_v:
            sil = np.flip(sil, axis=0)
        
        # Expand silhouette along the projection axis
        sil_binary = (sil > 0.5).astype(np.float32)
        
        if axis == 0:  # X axis (left/right)
            mask_3d = sil_binary[np.newaxis, :, :]
            mask_3d = np.broadcast_to(mask_3d, (resolution, resolution, resolution)).copy()
        elif axis == 1:  # Y axis (top/bottom)
            mask_3d = sil_binary[:, np.newaxis, :]
            mask_3d = np.broadcast_to(mask_3d, (resolution, resolution, resolution)).copy()
        else:  # axis == 2, Z axis (front/back)
            mask_3d = sil_binary[:, :, np.newaxis]
            mask_3d = np.broadcast_to(mask_3d, (resolution, resolution, resolution)).copy()
        
        # Intersect with current hull
        visual_hull = visual_hull * mask_3d
    
    return visual_hull


def compute_metrics(visual_hull: np.ndarray, gt_voxels: np.ndarray):
    """Compute IoU and coverage metrics."""
    vh_binary = visual_hull > 0.5
    gt_binary = gt_voxels > 0.5
    
    intersection = np.logical_and(vh_binary, gt_binary).sum()
    union = np.logical_or(vh_binary, gt_binary).sum()
    
    iou = intersection / max(union, 1)
    
    # Coverage: how much of GT is inside VH
    gt_in_vh = np.logical_and(gt_binary, vh_binary).sum()
    coverage = gt_in_vh / max(gt_binary.sum(), 1)
    
    return {
        'iou': float(iou),
        'coverage': float(coverage),
        'vh_volume': int(vh_binary.sum()),
        'gt_volume': int(gt_binary.sum())
    }


def check_view_uniqueness(silhouettes: np.ndarray):
    """Check if all 6 views are unique."""
    views = [(silhouettes[i] > 0.5).astype(np.uint8) for i in range(6)]
    unique_views = len(set(v.tobytes() for v in views))
    
    # Compute pairwise IoU
    view_names = ['front', 'back', 'left', 'right', 'top', 'bottom']
    max_similarity = 0
    most_similar_pair = None
    
    for i in range(6):
        for j in range(i+1, 6):
            inter = np.logical_and(views[i], views[j]).sum()
            union = np.logical_or(views[i], views[j]).sum()
            iou = inter / max(union, 1)
            if iou > max_similarity:
                max_similarity = iou
                most_similar_pair = (view_names[i], view_names[j])
    
    return {
        'unique_views': unique_views,
        'max_similarity': float(max_similarity),
        'most_similar_pair': most_similar_pair
    }


def test_dataset_v2(dataset_dir: Path, num_samples: int = 20, voxel_res: int = 32):
    """Test Visual Hull quality on Dataset V2."""
    
    print("=" * 70)
    print("TESTING N1 (VISUAL HULL) WITH TAWRA DATASET V2")
    print("=" * 70)
    print()
    print(f"Dataset: {dataset_dir}")
    print(f"Voxel resolution: {voxel_res}³")
    print(f"Testing {num_samples} samples")
    print()
    
    # Find assets
    asset_dirs = sorted([d for d in dataset_dir.iterdir() 
                        if d.is_dir() and (d / 'rl_data.npz').exists()])
    
    if not asset_dirs:
        print("ERROR: No assets found!")
        return
    
    print(f"Found {len(asset_dirs)} assets total")
    print()
    
    # Sample evenly
    step = max(1, len(asset_dirs) // num_samples)
    samples = asset_dirs[::step][:num_samples]
    
    results = []
    
    print(f"{'Asset':<50} | {'Views':<6} | {'IoU':<8} | {'Coverage':<10}")
    print("-" * 80)
    
    for asset_dir in samples:
        try:
            # Load asset at native resolution
            silhouettes, gt_voxels, native_res = load_asset_v2(asset_dir, voxel_res)
            
            # Check view uniqueness
            uniqueness = check_view_uniqueness(silhouettes)
            
            # Compute Visual Hull at NATIVE resolution
            visual_hull = compute_visual_hull(silhouettes, native_res)
            
            # Compute metrics at native resolution
            metrics = compute_metrics(visual_hull, gt_voxels)
            
            results.append({
                'asset': asset_dir.name,
                **uniqueness,
                **metrics
            })
            
            status = "✓" if metrics['coverage'] > 0.9 else "⚠" if metrics['coverage'] > 0.5 else "✗"
            print(f"{asset_dir.name[:48]:<50} | {uniqueness['unique_views']}/6   | "
                  f"{metrics['iou']:.3f}   | {metrics['coverage']:.1%} {status}")
            
        except Exception as e:
            print(f"{asset_dir.name[:48]:<50} | ERROR: {e}")
    
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    if results:
        avg_iou = np.mean([r['iou'] for r in results])
        avg_coverage = np.mean([r['coverage'] for r in results])
        avg_unique = np.mean([r['unique_views'] for r in results])
        
        good_coverage = sum(1 for r in results if r['coverage'] > 0.9)
        
        print(f"Average IoU: {avg_iou:.3f}")
        print(f"Average Coverage: {avg_coverage:.1%}")
        print(f"Average Unique Views: {avg_unique:.1f}/6")
        print(f"Assets with >90% coverage: {good_coverage}/{len(results)}")
        print()
        
        # N2 Compatibility
        print("N2 (SCULPTING) COMPATIBILITY:")
        if avg_coverage > 0.9:
            print("  ✓ EXCELLENT - Visual Hull contains >90% of GT")
            print("  ✓ N2 agent can safely sculpt (remove excess)")
        elif avg_coverage > 0.7:
            print("  ⚠ GOOD - Visual Hull contains >70% of GT")
            print("  ⚠ N2 agent can sculpt but some GT will be lost")
        else:
            print("  ✗ POOR - Visual Hull misses too much GT")
            print("  ✗ Need to fix silhouette/voxel alignment")
    
    return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Test N1/N2 with Dataset V2")
    parser.add_argument('--dataset', type=str, default='D:/TAWRA_Dataset_V2',
                       help='Path to Dataset V2')
    parser.add_argument('--samples', type=int, default=20,
                       help='Number of samples to test')
    parser.add_argument('--resolution', type=int, default=32,
                       help='Voxel resolution')
    
    args = parser.parse_args()
    
    dataset_dir = Path(args.dataset)
    if not dataset_dir.exists():
        print(f"ERROR: Dataset not found: {dataset_dir}")
        sys.exit(1)
    
    test_dataset_v2(dataset_dir, args.samples, args.resolution)


if __name__ == "__main__":
    main()
