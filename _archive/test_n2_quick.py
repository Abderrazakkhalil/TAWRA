"""Quick N2 debug test."""
import sys
sys.path.insert(0, '.')
import numpy as np
import torch
from scripts.step3_train_n2 import N2AssetLoader, N2Policy, SculptorConfig
from core.envs.n2_sculptor import N2SculptorEnv

print('Testing N2 training loop...')

# Setup
loader = N2AssetLoader(None, voxel_resolution=32)
config = SculptorConfig(voxel_resolution=32, max_steps_per_episode=10)
env = N2SculptorEnv(config=config, device='cpu')

policy = N2Policy(max_valid_voxels=32**2*10, actions_per_step=8)

# Load asset
silhouettes, voxels = loader.load_single()
print(f'Loaded: voxels={voxels.shape}, sil={silhouettes.shape}')
print(f'Voxel occupancy: {voxels.mean():.4f}')

# Load into env
env.load_asset(silhouettes, voxels)

# Reset
obs, info = env.reset()
print(f'Info: {info}')
print(f'Obs keys: {obs.keys()}')
print(f'Num valid actions: {obs["num_valid"][0]}')
print(f'Boundary mask sum: {obs["boundary_mask"].sum()}')
print(f'VH (state) occupancy: {obs["voxels"].mean():.4f}')

# Single step
voxels_t = torch.from_numpy(obs['voxels']).float().unsqueeze(0)
mask_t = torch.from_numpy(obs['boundary_mask']).float().unsqueeze(0)
sil_t = torch.from_numpy(obs['silhouettes']).float().unsqueeze(0)

action_mask = np.zeros(policy.max_valid_voxels, dtype=bool)
num_valid = obs['num_valid'][0]
action_mask[:num_valid] = True
action_mask_t = torch.from_numpy(action_mask).unsqueeze(0)

print(f'Getting action with num_valid={num_valid}...')
with torch.no_grad():
    actions, log_probs, value = policy.get_action(
        voxels_t, mask_t, sil_t, action_mask_t, num_valid
    )
print(f'Actions: {actions}')

actions_np = actions.cpu().numpy()
next_obs, reward, terminated, truncated, step_info = env.step(actions_np)
print(f'Step: reward={reward:.2f}, iou={step_info.get("iou", 0):.4f}')
print('Done!')
