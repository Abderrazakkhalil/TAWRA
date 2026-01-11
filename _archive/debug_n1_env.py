"""
Debug script for N1 Environment
================================
Diagnose why coverage is 0%
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from PIL import Image

# Local imports
from core.geometry.projections import DifferentiableProjector
from core.geometry.transformations import compute_aabb_from_voxels


def load_asset(asset_path: Path):
    """Load asset data."""
    # Load voxels from rl_data.npz
    npz_path = asset_path / 'rl_data.npz'
    if npz_path.exists():
        data = np.load(npz_path)
        # Try different key names
        if 'voxel_grid' in data:
            voxels = data['voxel_grid'].astype(np.float32)
        elif 'voxels' in data:
            voxels = data['voxels'].astype(np.float32)
        else:
            voxels = np.zeros((64, 64, 64), dtype=np.float32)
    else:
        voxels = np.zeros((64, 64, 64), dtype=np.float32)
    
    # Load silhouettes
    sil_dir = asset_path / 'silhouettes'
    silhouettes = np.zeros((6, 64, 64), dtype=np.float32)
    
    if sil_dir.exists():
        view_names = ['front', 'back', 'left', 'right', 'top', 'bottom']
        for i, name in enumerate(view_names):
            sil_path = sil_dir / f'{name}.png'
            if sil_path.exists():
                img = Image.open(sil_path).convert('L').resize((64, 64))
                # Invert: silhouettes typically have black object on white background
                # We want white=object, so invert
                silhouettes[i] = 1.0 - (np.array(img) / 255.0)
    
    return silhouettes, voxels


def main():
    print("=" * 60)
    print("N1 Environment Debug")
    print("=" * 60)
    
    # Find an asset
    data_dir = Path("data/rl_assets")
    asset_paths = sorted([p for p in data_dir.iterdir() if p.is_dir()])
    
    if not asset_paths:
        print("ERROR: No assets found!")
        return
    
    asset_path = asset_paths[0]
    print(f"\nLoading asset: {asset_path.name}")
    
    silhouettes, voxels = load_asset(asset_path)
    
    print(f"\n[1] Silhouettes")
    print(f"    Shape: {silhouettes.shape}")
    for i, name in enumerate(['front', 'back', 'left', 'right', 'top', 'bottom']):
        coverage = (silhouettes[i] > 0.5).mean() * 100
        print(f"    {name}: {coverage:.2f}% coverage")
    
    print(f"\n[2] Voxels")
    print(f"    Shape: {voxels.shape}")
    occupancy = (voxels > 0.5).mean() * 100
    print(f"    Occupancy: {occupancy:.2f}%")
    
    # Compute AABB from voxels
    voxels_t = torch.from_numpy(voxels).float()
    
    print(f"\n[3] AABB from voxels (normalized)")
    center, extents = compute_aabb_from_voxels(voxels_t, normalize=True)
    print(f"    Center: {center.numpy()}")
    print(f"    Extents: {extents.numpy()}")
    
    print(f"\n[4] AABB from voxels (not normalized)")
    center_raw, extents_raw = compute_aabb_from_voxels(voxels_t, normalize=False)
    print(f"    Center (raw): {center_raw.numpy()}")
    print(f"    Extents (raw): {extents_raw.numpy()}")
    
    # Test projection
    print(f"\n[5] Test Projection")
    projector = DifferentiableProjector(image_size=64, softness=15.0)
    
    rotation = torch.zeros(3)
    proj_sil = projector(center, extents, rotation)
    
    print(f"    Projected shape: {proj_sil.shape}")
    for i, name in enumerate(['front', 'back', 'left', 'right', 'top', 'bottom']):
        coverage = (proj_sil[i] > 0.5).float().mean() * 100
        print(f"    {name}: {coverage:.2f}% coverage")
    
    # Compare with GT
    print(f"\n[6] GT vs Projected Comparison")
    gt_sil = torch.from_numpy(silhouettes).float()
    
    for i, name in enumerate(['front', 'back', 'left', 'right', 'top', 'bottom']):
        gt_white = (gt_sil[i] > 0.5).float().sum()
        proj_white = (proj_sil[i] > 0.5).float().sum()
        
        # Intersection
        intersection = ((gt_sil[i] > 0.5) & (proj_sil[i] > 0.5)).float().sum()
        
        # Uncovered (in GT but not in projection)
        uncovered = ((gt_sil[i] > 0.5) & (proj_sil[i] <= 0.5)).float().sum()
        
        if gt_white > 0:
            p_out = uncovered / gt_white
            coverage = intersection / gt_white
        else:
            p_out = 0
            coverage = 0
        
        print(f"    {name}: GT={int(gt_white):4d}px, Proj={int(proj_white):4d}px, "
              f"Intersect={int(intersection):4d}px, P_out={p_out:.2%}")
    
    # Test with enlarged OBB
    print(f"\n[7] Test with larger OBB (extents * 2)")
    extents_large = extents * 2.0
    proj_sil_large = projector(center, extents_large, rotation)
    
    total_p_out = 0
    for i in range(6):
        gt_white = (gt_sil[i] > 0.5).float().sum()
        uncovered = ((gt_sil[i] > 0.5) & (proj_sil_large[i] <= 0.5)).float().sum()
        if gt_white > 0:
            total_p_out += (uncovered / gt_white).item()
    
    avg_p_out = total_p_out / 6
    print(f"    Average P_out: {avg_p_out:.2%}")
    print(f"    Average Coverage: {1 - avg_p_out:.2%}")
    
    # Check if projector world_scale matters
    print(f"\n[8] Test with different world_scale")
    for ws in [0.5, 1.0, 2.0, 4.0]:
        projector_ws = DifferentiableProjector(image_size=64, softness=15.0, world_scale=ws)
        proj_test = projector_ws(center, extents, rotation)
        
        total_coverage = 0
        for i in range(6):
            gt_white = (gt_sil[i] > 0.5).float().sum()
            intersection = ((gt_sil[i] > 0.5) & (proj_test[i] > 0.5)).float().sum()
            if gt_white > 0:
                total_coverage += (intersection / gt_white).item()
        
        avg_cov = total_coverage / 6
        print(f"    world_scale={ws}: coverage={avg_cov:.2%}")


    # Test with silhouette-estimated AABB
    print(f"\n[9] Test with silhouette-estimated AABB")
    
    def estimate_aabb_from_silhouettes(sils):
        """Estimate AABB from silhouettes."""
        H, W = sils.shape[1], sils.shape[2]
        
        def get_bbox(sil):
            white = np.where(sil > 0.5)
            if len(white[0]) == 0:
                return 0, 0, 0, 0
            y_min, y_max = white[0].min(), white[0].max()
            x_min, x_max = white[1].min(), white[1].max()
            return (
                (x_min / W) * 2 - 1,
                (x_max / W) * 2 - 1,
                (y_min / H) * 2 - 1,
                (y_max / H) * 2 - 1
            )
        
        front_bbox = get_bbox(sils[0])
        back_bbox = get_bbox(sils[1])
        left_bbox = get_bbox(sils[2])
        right_bbox = get_bbox(sils[3])
        top_bbox = get_bbox(sils[4])
        bottom_bbox = get_bbox(sils[5])
        
        x_min = np.mean([front_bbox[0], back_bbox[0], top_bbox[0], bottom_bbox[0]])
        x_max = np.mean([front_bbox[1], back_bbox[1], top_bbox[1], bottom_bbox[1]])
        y_min = np.mean([front_bbox[2], back_bbox[2], left_bbox[2], right_bbox[2]])
        y_max = np.mean([front_bbox[3], back_bbox[3], left_bbox[3], right_bbox[3]])
        z_min = np.mean([left_bbox[0], right_bbox[0], top_bbox[2], bottom_bbox[2]])
        z_max = np.mean([left_bbox[1], right_bbox[1], top_bbox[3], bottom_bbox[3]])
        
        center = np.array([(x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2])
        extents = np.array([(x_max - x_min) / 2, (y_max - y_min) / 2, (z_max - z_min) / 2])
        extents = np.maximum(extents, 0.1)
        
        return center, extents
    
    center_est, extents_est = estimate_aabb_from_silhouettes(silhouettes)
    print(f"    Estimated center: {center_est}")
    print(f"    Estimated extents: {extents_est}")
    
    center_t = torch.from_numpy(center_est).float()
    extents_t = torch.from_numpy(extents_est).float()
    rotation_t = torch.zeros(3)
    
    proj_est = projector(center_t, extents_t, rotation_t)
    
    total_p_out = 0
    total_coverage = 0
    for i, name in enumerate(['front', 'back', 'left', 'right', 'top', 'bottom']):
        gt_white = (gt_sil[i] > 0.5).float().sum()
        proj_white = (proj_est[i] > 0.5).float().sum()
        uncovered = ((gt_sil[i] > 0.5) & (proj_est[i] <= 0.5)).float().sum()
        intersection = ((gt_sil[i] > 0.5) & (proj_est[i] > 0.5)).float().sum()
        
        if gt_white > 0:
            p_out = uncovered / gt_white
            cov = intersection / gt_white
        else:
            p_out = 0
            cov = 0
        
        total_p_out += p_out.item()
        total_coverage += cov.item()
        print(f"    {name}: GT={int(gt_white):4d}px, Proj={int(proj_white):4d}px, P_out={p_out:.2%}")
    
    print(f"\n    Average P_out: {total_p_out/6:.2%}")
    print(f"    Average Coverage: {total_coverage/6:.2%}")


if __name__ == "__main__":
    main()
