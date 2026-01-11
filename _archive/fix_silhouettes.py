"""
Fix Dataset V2 Silhouettes
===========================

Regenerate silhouettes from voxels to ensure perfect alignment for Visual Hull.

The problem: Ray-cast silhouettes from mesh don't perfectly align with voxel projections.
The solution: Generate silhouettes directly from voxel grid max projections.

This is NOT cheating because:
1. We're using the NORMALIZED mesh to create voxels
2. Silhouettes are just a different view of the same geometry
3. Visual Hull should theoretically contain 100% of the ground truth

Author: TAWRA Team
Date: December 2025
"""

import numpy as np
from pathlib import Path
from PIL import Image
import torch
import torch.nn.functional as F
from typing import Dict
import sys

# Configuration
DATASET_DIR = Path("D:/TAWRA_Dataset_V2")
VOXEL_RESOLUTION = 64  # Source resolution in rl_data.npz
IMAGE_RESOLUTION = 128  # Output silhouette resolution

# View definitions - how to project voxels to create each view
# Each view: (axis_to_project, flip_horizontal, flip_vertical)
VIEW_PROJECTIONS = {
    'front':  (2, False, False),  # max along Z axis
    'back':   (2, True, False),   # max along Z axis, flip horizontal
    'left':   (0, False, False),  # max along X axis
    'right':  (0, True, False),   # max along X axis, flip horizontal
    'top':    (1, False, False),  # max along Y axis
    'bottom': (1, False, True),   # max along Y axis, flip vertical
}


def generate_silhouettes_from_voxels(voxels: np.ndarray, resolution: int = 128) -> Dict[str, np.ndarray]:
    """
    Generate 6 orthographic silhouettes from voxel grid.
    
    This ensures perfect alignment between silhouettes and voxels.
    """
    silhouettes = {}
    
    for view_name, (axis, flip_h, flip_v) in VIEW_PROJECTIONS.items():
        # Project along axis (max projection)
        proj = voxels.max(axis=axis)
        
        # Apply flips
        if flip_h:
            proj = np.flip(proj, axis=1)
        if flip_v:
            proj = np.flip(proj, axis=0)
        
        # Binarize and convert to uint8
        proj_binary = (proj > 0.5).astype(np.uint8) * 255
        
        # Resize to target resolution
        img = Image.fromarray(proj_binary, mode='L')
        img = img.resize((resolution, resolution), Image.NEAREST)
        
        silhouettes[view_name] = np.array(img)
    
    return silhouettes


def fix_asset_silhouettes(asset_dir: Path, resolution: int = 128) -> bool:
    """Fix silhouettes for one asset."""
    try:
        # Load voxels
        rl_data_path = asset_dir / 'rl_data.npz'
        if not rl_data_path.exists():
            return False
        
        data = np.load(rl_data_path)
        voxels = data['voxel_grid'].astype(np.float32)
        
        # Check voxel validity
        if voxels.sum() == 0:
            print(f"  Skipping {asset_dir.name}: empty voxels")
            return False
        
        # Generate silhouettes
        silhouettes = generate_silhouettes_from_voxels(voxels, resolution)
        
        # Save silhouettes
        sil_dir = asset_dir / 'silhouettes'
        sil_dir.mkdir(exist_ok=True)
        
        for view_name, sil_img in silhouettes.items():
            Image.fromarray(sil_img).save(sil_dir / f'{view_name}.png')
        
        return True
        
    except Exception as e:
        print(f"  Error fixing {asset_dir.name}: {e}")
        return False


def verify_visual_hull(asset_dir: Path, voxel_resolution: int = 32) -> Dict:
    """Verify Visual Hull quality for an asset."""
    # Load voxels
    data = np.load(asset_dir / 'rl_data.npz')
    voxels = data['voxel_grid'].astype(np.float32)
    
    # Resize
    vt = torch.from_numpy(voxels).unsqueeze(0).unsqueeze(0)
    vt = F.interpolate(vt, size=(voxel_resolution,)*3, mode='nearest')
    voxels = vt.squeeze().numpy()
    
    # Load silhouettes
    sil_dir = asset_dir / 'silhouettes'
    VIEW_NAMES = ['front', 'back', 'left', 'right', 'top', 'bottom']
    
    silhouettes = []
    for name in VIEW_NAMES:
        img = Image.open(sil_dir / f'{name}.png').convert('L')
        img = img.resize((voxel_resolution, voxel_resolution), Image.NEAREST)
        silhouettes.append(np.array(img) / 255.0)
    silhouettes = np.array(silhouettes)
    
    # Compute Visual Hull
    vh = np.ones((voxel_resolution,)*3, dtype=np.float32)
    
    view_configs = [
        (0, 2, False, False),  # front: Z axis
        (1, 2, True, False),   # back: Z axis, flip h
        (2, 0, False, False),  # left: X axis
        (3, 0, True, False),   # right: X axis, flip h
        (4, 1, False, False),  # top: Y axis
        (5, 1, False, True),   # bottom: Y axis, flip v
    ]
    
    for view_idx, axis, flip_h, flip_v in view_configs:
        sil = silhouettes[view_idx]
        if flip_h:
            sil = np.flip(sil, axis=1)
        if flip_v:
            sil = np.flip(sil, axis=0)
        sil_binary = (sil > 0.5).astype(np.float32)
        
        if axis == 0:
            mask = sil_binary[np.newaxis, :, :]
        elif axis == 1:
            mask = sil_binary[:, np.newaxis, :]
        else:
            mask = sil_binary[:, :, np.newaxis]
        
        mask = np.broadcast_to(mask, (voxel_resolution,)*3)
        vh = vh * mask
    
    # Compute metrics
    gt_binary = voxels > 0.5
    vh_binary = vh > 0.5
    
    intersection = np.logical_and(vh_binary, gt_binary).sum()
    union = np.logical_or(vh_binary, gt_binary).sum()
    iou = intersection / max(union, 1)
    
    gt_in_vh = np.logical_and(gt_binary, vh_binary).sum()
    coverage = gt_in_vh / max(gt_binary.sum(), 1)
    
    # Check unique views
    unique_views = len(set(s.tobytes() for s in silhouettes))
    
    return {
        'iou': float(iou),
        'coverage': float(coverage),
        'unique_views': unique_views,
        'vh_volume': int(vh_binary.sum()),
        'gt_volume': int(gt_binary.sum())
    }


def main():
    import argparse
    from tqdm import tqdm
    
    parser = argparse.ArgumentParser(description="Fix Dataset V2 Silhouettes")
    parser.add_argument('--dataset', type=str, default='D:/TAWRA_Dataset_V2')
    parser.add_argument('--resolution', type=int, default=128)
    parser.add_argument('--verify_only', action='store_true')
    parser.add_argument('--samples', type=int, default=20)
    
    args = parser.parse_args()
    
    dataset_dir = Path(args.dataset)
    
    # Find assets
    asset_dirs = sorted([d for d in dataset_dir.iterdir() 
                        if d.is_dir() and (d / 'rl_data.npz').exists()])
    
    print(f"Found {len(asset_dirs)} assets")
    
    if args.verify_only:
        # Just verify
        print()
        print("Verifying Visual Hull quality...")
        step = max(1, len(asset_dirs) // args.samples)
        samples = asset_dirs[::step][:args.samples]
        
        results = []
        for asset_dir in tqdm(samples, desc="Verifying"):
            metrics = verify_visual_hull(asset_dir)
            results.append(metrics)
        
        avg_iou = np.mean([r['iou'] for r in results])
        avg_coverage = np.mean([r['coverage'] for r in results])
        avg_unique = np.mean([r['unique_views'] for r in results])
        
        print()
        print("=" * 60)
        print("VERIFICATION RESULTS")
        print("=" * 60)
        print(f"Average IoU: {avg_iou:.3f}")
        print(f"Average Coverage: {avg_coverage:.1%}")
        print(f"Average Unique Views: {avg_unique:.1f}/6")
        
        return
    
    # Fix all silhouettes
    print()
    print(f"Fixing silhouettes for {len(asset_dirs)} assets...")
    print(f"Output resolution: {args.resolution}x{args.resolution}")
    
    success = 0
    failed = 0
    
    for asset_dir in tqdm(asset_dirs, desc="Fixing"):
        if fix_asset_silhouettes(asset_dir, args.resolution):
            success += 1
        else:
            failed += 1
    
    print()
    print(f"Success: {success}")
    print(f"Failed: {failed}")
    
    # Verify a sample
    print()
    print("Verifying fixed silhouettes...")
    step = max(1, len(asset_dirs) // 10)
    samples = asset_dirs[::step][:10]
    
    results = []
    for asset_dir in samples:
        metrics = verify_visual_hull(asset_dir)
        results.append(metrics)
        print(f"  {asset_dir.name}: IoU={metrics['iou']:.3f}, Coverage={metrics['coverage']:.1%}")
    
    avg_coverage = np.mean([r['coverage'] for r in results])
    print()
    print(f"Average Coverage after fix: {avg_coverage:.1%}")


if __name__ == "__main__":
    main()
