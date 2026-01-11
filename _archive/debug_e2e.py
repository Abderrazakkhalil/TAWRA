"""
End-to-end test of N1 training loop - single episode.
"""
import torch
import numpy as np
from pathlib import Path
from PIL import Image
import sys
sys.path.insert(0, '.')

from core.envs.n1_smart_packer import N1SmartPackerEnv, CURRICULUM_PHASES
from core.geometry.projections import DifferentiableProjector

print("=" * 60)
print("N1 End-to-End Test")
print("=" * 60)

# Load real silhouettes
asset_dir = Path('D:/TAWRA_Dataset_V2/00000002_1ffb81a71e5b402e966b9341_trimesh_001')
sil_dir = asset_dir / 'silhouettes'
view_names = ['front', 'back', 'left', 'right', 'top', 'bottom']

silhouettes = np.zeros((6, 64, 64), dtype=np.float32)
for i, name in enumerate(view_names):
    img = Image.open(sil_dir / f'{name}.png').convert('L').resize((64, 64))
    silhouettes[i] = np.array(img) / 255.0

print("\nGround Truth silhouettes:")
for i, name in enumerate(view_names):
    cov = (silhouettes[i] > 0.5).mean()
    print(f'  {name}: {cov:.1%} white pixels')

# Load voxels
data = np.load(asset_dir / 'rl_data.npz')
voxels = data['voxel_grid'].astype(np.float32)
print(f"\nVoxels: {voxels.shape}, {(voxels > 0.5).mean():.1%} occupied")

# Create environment
env = N1SmartPackerEnv(silhouette_size=64, device='cpu')
env.set_curriculum_phase('A')

# Load asset
env.load_asset(silhouettes, voxels)

print("\n--- Asset loaded ---")
print(f"Initial center: {env.initial_center}")
print(f"Initial extents: {env.initial_extents}")

# Reset
obs, info = env.reset()

print("\n--- After reset ---")
print(f"OBB center: {env.obb['center']}")
print(f"OBB extents: {env.obb['extents']}")
print(f"OBB rotation: {env.obb['rotation']}")

# Check initial silhouette projection
proj = DifferentiableProjector(image_size=64, softness=15.0)
center = torch.from_numpy(env.obb['center']).float()
extents = torch.from_numpy(env.obb['extents']).float()
rotation = torch.from_numpy(env.obb['rotation']).float()

proj_sils = proj(center, extents, rotation)
print("\nProjected OBB silhouettes:")
for i, name in enumerate(view_names):
    cov = (proj_sils[i] > 0.5).float().mean().item()
    print(f'  {name}: {cov:.1%} pixels')

# Check overlap
gt_tensor = torch.from_numpy(silhouettes)
print("\nOverlap analysis:")
for i, name in enumerate(view_names):
    gt_mask = gt_tensor[i] > 0.5
    pred_mask = proj_sils[i] > 0.5
    
    intersection = (gt_mask & pred_mask).float().sum()
    gt_total = gt_mask.float().sum()
    
    if gt_total > 0:
        coverage = intersection / gt_total
        uncovered = gt_total - intersection
        p_out = uncovered / gt_total
    else:
        coverage = 0
        p_out = 1
        
    print(f'  {name}: Coverage={coverage:.1%}, P_out={p_out:.1%}')

# Run one step
print("\n--- Running one step ---")
action = np.zeros(3)  # No movement
obs, reward, done, truncated, info = env.step(action)

print(f"Reward: {reward:.3f}")
print(f"Coverage: {info.get('coverage', 'N/A')}")
print(f"P_out: {info.get('p_out', 'N/A')}")
print(f"R_fit: {info.get('r_fit', 'N/A')}")
print(f"R_volume: {info.get('r_volume', 'N/A')}")

# Run 10 steps with random actions
print("\n--- Running 10 random steps ---")
for step in range(10):
    action = np.random.uniform(-0.1, 0.1, 3)
    obs, reward, done, truncated, info = env.step(action)
    
    print(f"Step {step+1}: Reward={reward:+.3f}, Coverage={info.get('coverage', 0):.1%}")
    
    if done or truncated:
        print("Episode ended!")
        break

print("\n✓ Test complete")
