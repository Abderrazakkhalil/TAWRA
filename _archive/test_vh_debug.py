"""Debug Visual Hull computation - Test Synthetic Sphere/Ellipsoid/Cylinder."""
import sys
sys.path.insert(0, '.')
import numpy as np
import torch
from core.geometry.visual_hull import compute_visual_hull, compute_visual_hull_stats

print("="*60)
print("Testing Synthetic Sphere/Ellipsoid/Cylinder Shapes")
print("="*60)

res = 32
np.random.seed(42)

# Create coordinate grid
x = np.linspace(-1, 1, res)
y = np.linspace(-1, 1, res)
z = np.linspace(-1, 1, res)
X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

for shape_type in ['sphere', 'ellipsoid', 'cylinder']:
    print(f"\n--- Shape: {shape_type} ---")
    
    ox, oy, oz = 0, 0, 0  # Center
    
    if shape_type == 'sphere':
        radius = 0.4
        dist = np.sqrt((X-ox)**2 + (Y-oy)**2 + (Z-oz)**2)
        voxels = (dist < radius).astype(np.float32)
    elif shape_type == 'ellipsoid':
        rx, ry, rz = 0.4, 0.3, 0.35
        dist = ((X-ox)/rx)**2 + ((Y-oy)/ry)**2 + ((Z-oz)/rz)**2
        voxels = (dist < 1.0).astype(np.float32)
    else:  # cylinder along Z
        radius = 0.3
        height = 0.7
        dist_2d = np.sqrt((X-ox)**2 + (Y-oy)**2)
        in_height = np.abs(Z-oz) < height/2
        voxels = ((dist_2d < radius) & in_height).astype(np.float32)
    
    # Generate silhouettes
    silhouettes = np.zeros((6, res, res), dtype=np.float32)
    silhouettes[0] = silhouettes[1] = voxels.max(axis=2)
    silhouettes[2] = silhouettes[3] = voxels.max(axis=0)
    silhouettes[4] = silhouettes[5] = voxels.max(axis=1)
    
    # Compute Visual Hull
    sil_tensor = torch.from_numpy(silhouettes).float()
    vox_tensor = torch.from_numpy(voxels).float()
    
    vh = compute_visual_hull(sil_tensor, voxel_resolution=res)
    stats = compute_visual_hull_stats(vh, vox_tensor)
    
    print(f"GT Voxels: occupancy={voxels.mean():.4f} ({int(voxels.sum())} voxels)")
    print(f"VH: occupancy={vh.mean():.4f} ({int(vh.sum().item())} voxels)")
    print(f"IoU: {stats['iou']:.4f}, Coverage: {stats['coverage']:.4f}")
    print(f"Excess ratio: {stats['excess_ratio']:.4f} (voxels to carve: {int(stats['excess_voxels'])})")
    print(f"Volume ratio: {stats['volume_ratio']:.2f}x")
    
    if stats['coverage'] > 0.99 and stats['excess_ratio'] > 0.1:
        print("✓ Perfect for N2 training: VH contains GT and has excess to carve!")
    elif stats['coverage'] > 0.99:
        print("✓ VH contains GT (but no excess to carve)")
    else:
        print(f"✗ VH doesn't fully contain GT")



