#!/usr/bin/env python3
"""
Visualiser résultats d'entraînement N1 avec le checkpointsexistants
====================================================================
"""

import sys
import os
# Fix encoding on Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import matplotlib.pyplot as plt

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.rl.policies import CNNPolicy, ActorCritic
from utils.visualization import visualiser_voxels, visualiser_voxels_comparison


def test_model_on_sample(checkpoint_path, data_dir="D:/TAWRA_Dataset_V2"):
    """Test un modèle entraîné sur un échantillon."""
    
    print("\n" + "=" * 80)
    print("TESTING TRAINED N1 MODEL")
    print("=" * 80)
    
    device = "cpu"
    
    # Load checkpoint
    if not Path(checkpoint_path).exists():
        print(f"[FAIL] Checkpoint not found: {checkpoint_path}")
        return
    
    print(f"[OK] Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Create model
    cnn = CNNPolicy(in_channels=6, feature_dim=256)
    actor_critic = ActorCritic(feature_dim=256, action_dim=9)
    
    # Combine into a module for loading
    class PolicyWrapper(nn.Module):
        def __init__(self, cnn, actor_critic):
            super().__init__()
            self.cnn = cnn
            self.actor_critic = actor_critic
        
        def forward(self, x):
            features = self.cnn(x)
            return self.actor_critic(features)
    
    policy = PolicyWrapper(cnn, actor_critic)
    
    try:
        policy.load_state_dict(checkpoint['model_state_dict'])
        print(f"[OK] Model loaded successfully")
    except Exception as e:
        print(f"[WARN] Error loading model: {e}")
        return
    
    policy.eval()
    
    # Load a test sample
    asset_dir = Path(data_dir) / "00000002_1ffb81a71e5b402e966b9341_trimesh_001"
    
    if not asset_dir.exists():
        print(f"[WARN] Asset not found: {asset_dir}")
        print(f"  Using smaller test instead...")
        return
    
    print(f"[OK] Loading sample: {asset_dir.name}")
    
    try:
        data = np.load(asset_dir / "rl_data.npz", allow_pickle=True)
        silhouettes = data['silhouettes']  # (6, 64, 64)
        voxel_grid = data['voxel_grid']
        
        print(f"  Silhouettes shape: {silhouettes.shape}")
        print(f"  Voxel grid shape: {voxel_grid.shape}")
        
        # Convert to tensor
        input_tensor = torch.FloatTensor(silhouettes).unsqueeze(0).to(device)  # (1, 6, 64, 64)
        
        # Forward pass
        with torch.no_grad():
            features = policy.cnn(input_tensor)
            mean, log_std, value = policy.actor_critic(features)
        
        # Get action
        action = mean[0].cpu().numpy()
        value_pred = value[0].cpu().item()
        std = torch.exp(log_std[0]).cpu().numpy()
        
        print(f"\n[OK] Model Prediction:")
        print(f"  Value estimate: {value_pred:.4f}")
        print(f"  Translation (tx, ty, tz): [{action[0]:.4f}, {action[1]:.4f}, {action[2]:.4f}]")
        print(f"  Scale (sx, sy, sz):       [{action[3]:.4f}, {action[4]:.4f}, {action[5]:.4f}]")
        print(f"  Rotation (rx, ry, rz):    [{action[6]:.4f}, {action[7]:.4f}, {action[8]:.4f}]")
        print(f"\n  Action std dev: [{std[0]:.4f}, {std[1]:.4f}, {std[2]:.4f}, ...]")
        
        # Visualize voxels
        print(f"\n[OK] Visualizing voxel grid...")
        voxels_binary = (voxel_grid > 0.5).astype(np.uint8)
        print(f"  Voxel occupancy: {voxels_binary.mean():.1%}")
        
        # Create visualization
        visualiser_voxels(voxels_binary, titre=f"Visual Hull - {asset_dir.name}\nOccupancy: {voxels_binary.mean():.1%}")
        
    except Exception as e:
        print(f"[WARN] Error processing sample: {e}")
        import traceback
        traceback.print_exc()


def analyze_training_results():
    """Analyze all available training results."""
    
    print("\n" + "=" * 80)
    print("ANALYZING AVAILABLE TRAINING RESULTS")
    print("=" * 80)
    
    results_dir = Path("outputs")
    
    training_dirs = [
        "n1_direct",
        "n1_training", 
        "n1_training_full",
        "n1_optimized",
        "n1_progressive",
    ]
    
    results = {}
    
    for dir_name in training_dirs:
        dir_path = results_dir / dir_name
        checkpoint_path = dir_path / "n1_final.pt"
        
        if checkpoint_path.exists():
            file_size = checkpoint_path.stat().st_size / (1024 * 1024)  # MB
            results[dir_name] = {
                "checkpoint": str(checkpoint_path),
                "size_mb": f"{file_size:.2f}",
                "exists": True
            }
            print(f"\n[OK] {dir_name}")
            print(f"    Checkpoint: {file_size:.2f} MB")
        else:
            results[dir_name] = {"exists": False}
    
    return results


def main():
    print("=" * 80)
    print("N1 TRAINING RESULTS VISUALIZATION")
    print("=" * 80)
    
    # Analyze available results
    results = analyze_training_results()
    
    # Test the best checkpoint
    best_checkpoint = "outputs/n1_direct/n1_final.pt"
    
    if Path(best_checkpoint).exists():
        test_model_on_sample(best_checkpoint)
    else:
        print(f"\n❌ Best checkpoint not found: {best_checkpoint}")
        print("Available checkpoints:")
        for name, info in results.items():
            if info.get('exists'):
                print(f"  - {name}")
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
