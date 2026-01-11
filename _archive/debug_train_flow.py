"""
Debug N1 training - exact same flow as train_n1.py but with verbose output.
"""
import sys
sys.path.insert(0, '.')

import numpy as np
import torch
from pathlib import Path
from PIL import Image

from core.envs.n1_smart_packer import N1SmartPackerEnv, CURRICULUM_PHASES
from core.geometry.projections import DifferentiableProjector

# Import loader from train_n1
import importlib.util
spec = importlib.util.spec_from_file_location('train_n1', 'scripts/train_n1.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

AssetLoader = module.AssetLoader
N1Policy = module.N1Policy

print("=" * 60)
print("N1 Training Debug - Step by Step")
print("=" * 60)

# Setup (exactly like train_n1)
device = 'cpu'
loader = AssetLoader('D:/TAWRA_Dataset_V2')
env = N1SmartPackerEnv(silhouette_size=64, device=device)
policy = N1Policy(silhouette_size=64)

# Set phase A
env.set_curriculum_phase('A')
policy.set_action_dim(env.action_dim)
policy.to(device)
policy.eval()

# Load one batch
print("\n--- Loading asset ---")
silhouettes, voxels = loader.load_batch(1)

print(f"Silhouettes shape: {silhouettes.shape}")
print("Silhouette values per view:")
view_names = ['front', 'back', 'left', 'right', 'top', 'bottom']
for i, name in enumerate(view_names):
    white = (silhouettes[0, i] > 0.5).mean()
    print(f"  {name}: min={silhouettes[0,i].min():.3f}, max={silhouettes[0,i].max():.3f}, white={white:.1%}")

# Load into env
env.load_asset(silhouettes[0], voxels[0])

print(f"\nInitial center: {env.initial_center}")
print(f"Initial extents: {env.initial_extents}")

# Reset
obs, info = env.reset()

print(f"\nAfter reset:")
print(f"  OBB center: {env.obb['center']}")
print(f"  OBB extents: {env.obb['extents']}")

# Check gt_silhouettes in env
print(f"\nenv.gt_silhouettes shape: {env.gt_silhouettes.shape}")
for i, name in enumerate(view_names):
    white = (env.gt_silhouettes[i] > 0.5).float().mean().item()
    print(f"  {name}: {white:.1%} white pixels")

# Project OBB
proj = DifferentiableProjector(image_size=64, softness=15.0)
center = torch.from_numpy(env.obb['center']).float()
extents = torch.from_numpy(env.obb['extents']).float()
rotation = torch.from_numpy(env.obb['rotation']).float()

proj_sils = proj(center, extents, rotation)
print("\nProjected silhouettes:")
for i, name in enumerate(view_names):
    white = (proj_sils[i] > 0.5).float().mean().item()
    print(f"  {name}: {white:.1%}")

# Run 10 steps like training
print("\n--- Running 10 steps like training ---")
total_reward = 0

for step in range(10):
    # Convert observation to tensors (exactly like train_n1.py)
    sil_tensor = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0).to(device)
    obb_tensor = torch.from_numpy(obs['obb_params']).float().unsqueeze(0).to(device)
    
    # Get action from policy
    with torch.no_grad():
        action, log_prob, value = policy.get_action(sil_tensor, obb_tensor)
    
    action_np = action.cpu().numpy().squeeze()
    
    # Step environment
    next_obs, reward, terminated, truncated, info = env.step(action_np)
    
    total_reward += reward
    
    print(f"Step {step+1}: action={action_np}, reward={reward:.3f}, coverage={info.get('coverage', 0):.1%}")
    
    if terminated or truncated:
        print(f"Episode ended after {step+1} steps")
        break
    
    obs = next_obs

print(f"\nTotal reward after 10 steps: {total_reward:.3f}")
print(f"Expected if coverage ~93%: ~{-0.05 * 10:.3f}")
print(f"Actual if coverage 0%: ~{-10 * 10:.3f}")
