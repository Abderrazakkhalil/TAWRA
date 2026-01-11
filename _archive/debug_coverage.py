"""
Debug script to understand the coverage calculation.
"""
import torch
import numpy as np
from pathlib import Path
from PIL import Image
import sys
sys.path.insert(0, '.')

from core.geometry.projections import DifferentiableProjector
from core.rewards import N1RewardCalculator, N1RewardConfig

# Load real silhouettes
asset_dir = Path('D:/TAWRA_Dataset_V2/00000002_1ffb81a71e5b402e966b9341_trimesh_001')
sil_dir = asset_dir / 'silhouettes'
view_names = ['front', 'back', 'left', 'right', 'top', 'bottom']

gt_silhouettes = torch.zeros((6, 64, 64))
for i, name in enumerate(view_names):
    img = Image.open(sil_dir / f'{name}.png').convert('L').resize((64, 64))
    gt_silhouettes[i] = torch.from_numpy(np.array(img) / 255.0)

print('Ground Truth silhouettes:')
for i, name in enumerate(view_names):
    cov = (gt_silhouettes[i] > 0.5).float().mean().item()
    print(f'  {name}: {cov:.1%} white pixels')

# Project OBB
proj = DifferentiableProjector(image_size=64, softness=15.0)

center = torch.tensor([-0.015625, -0.03125, -0.015625])
extents = torch.tensor([0.6484375 * 1.2, 0.9375 * 1.2, 0.6484375 * 1.2])  # Scaled 1.2x
rotation = torch.tensor([0.0, 0.0, 0.0])

pred_silhouettes = proj(center, extents, rotation)

print()
print('Projected OBB silhouettes:')
for i, name in enumerate(view_names):
    cov = (pred_silhouettes[i] > 0.5).float().mean().item()
    print(f'  {name}: {cov:.1%} pixels')

# Now check coverage calculation
calc = N1RewardCalculator(N1RewardConfig())
r_fit, metrics = calc.compute_r_fit(
    gt_silhouettes.unsqueeze(0),
    pred_silhouettes.unsqueeze(0)
)

print()
print('R_fit metrics:')
print(f'  p_out: {metrics["p_out"].item():.3f}')
print(f'  coverage: {metrics["coverage"].item():.3f}')
print(f'  r_fit: {r_fit.item():.3f}')

# Check overlap per view
print()
print('Per-view overlap analysis:')
for i, name in enumerate(view_names):
    gt = gt_silhouettes[i]
    pred = pred_silhouettes[i]
    
    gt_mask = gt > 0.5
    pred_mask = pred > 0.5
    
    intersection = (gt_mask & pred_mask).float().sum()
    gt_total = gt_mask.float().sum()
    pred_total = pred_mask.float().sum()
    
    if gt_total > 0:
        coverage = intersection / gt_total
    else:
        coverage = 0
        
    if pred_total > 0:
        p_out = (pred_mask & ~gt_mask).float().sum() / pred_total
    else:
        p_out = 0
        
    print(f'  {name}: GT={gt_total.item():.0f}px, Pred={pred_total.item():.0f}px, '
          f'Overlap={intersection.item():.0f}px, Coverage={coverage:.1%}, P_out={p_out:.1%}')
