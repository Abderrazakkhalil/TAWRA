#!/usr/bin/env python3
"""
Analyse et visualisation des résultats d'entraînement N1
==========================================================

Charge les checkpoints et affiche les résultats visuels.
"""

import sys
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt

# Add project to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.rl.policies import CNNPolicy, ActorCritic
from utils.visualization import visualiser_voxels, visualiser_voxels_comparison


def load_checkpoint(checkpoint_path: str, device: str = "cpu"):
    """Load a trained model checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Recreate model architecture
    cnn = CNNPolicy(in_channels=6, feature_dim=256)
    actor_critic = ActorCritic(feature_dim=256, action_dim=9)
    policy = nn.Sequential(cnn, actor_critic)
    
    policy.load_state_dict(checkpoint['model_state_dict'])
    policy.eval()
    
    return policy, checkpoint


def load_training_metrics(output_dir: str):
    """Load training metrics from output directory."""
    metrics_path = Path(output_dir) / "metrics.json"
    
    if metrics_path.exists():
        with open(metrics_path, 'r') as f:
            return json.load(f)
    return None


def plot_training_curves(output_dir: str):
    """Plot coverage and loss curves during training."""
    metrics = load_training_metrics(output_dir)
    
    if not metrics:
        print(f"No metrics found in {output_dir}")
        return
    
    steps = metrics.get('steps', [])
    coverages = metrics.get('coverages', [])
    losses = metrics.get('losses', [])
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Coverage curve
    ax1.plot(steps, coverages, 'b-', linewidth=2, label='Coverage')
    ax1.axhline(y=90, color='r', linestyle='--', label='Target (90%)')
    ax1.set_xlabel('Training Steps')
    ax1.set_ylabel('Coverage (%)')
    ax1.set_title('N1 Training - Coverage Over Time')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Loss curve
    ax2.plot(steps, losses, 'g-', linewidth=2, label='Loss')
    ax2.set_xlabel('Training Steps')
    ax2.set_ylabel('Loss')
    ax2.set_title('N1 Training - Loss Over Time')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "training_curves.png", dpi=100, bbox_inches='tight')
    print(f"✓ Saved training curves to {Path(output_dir) / 'training_curves.png'}")
    plt.show()


def visualize_sample_prediction(checkpoint_path: str, data_dir: str = "D:/TAWRA_Dataset_V2"):
    """Load a sample and visualize the model's prediction."""
    # Load model
    device = "cpu"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    policy = CNNPolicy(in_channels=6, feature_dim=256)
    policy.load_state_dict(checkpoint['model_state_dict'])
    policy.eval()
    
    # Load a sample asset
    asset_dir = Path(data_dir) / "00000002_1ffb81a71e5b402e966b9341_trimesh_001"
    data = np.load(asset_dir / "rl_data.npz")
    
    voxel_grid = data['voxel_grid']
    silhouettes = data['silhouettes']  # (6, 64, 64)
    
    # Convert to 6-channel input (all 6 views)
    input_tensor = torch.FloatTensor(silhouettes).unsqueeze(0).to(device)  # (1, 6, 64, 64)
    
    with torch.no_grad():
        features = policy.cnn(input_tensor)
        mean, log_std, value = policy.actor_critic(features)
    
    # Get predicted action
    action = mean[0].cpu().numpy()
    print(f"\n✓ Sample Prediction")
    print(f"  Asset: {asset_dir.name}")
    print(f"  Predicted action (9D):")
    print(f"    Translation: {action[:3]}")
    print(f"    Scale: {action[3:6]}")
    print(f"    Rotation: {action[6:9]}")
    
    # Visualize ground truth voxels
    print(f"\n✓ Visualizing ground truth voxels...")
    voxels_binary = (voxel_grid > 0.5).astype(np.uint8)
    visualiser_voxels(voxels_binary, titre=f"Ground Truth - {asset_dir.name}")


def generate_summary_report(output_dir: str):
    """Generate a summary report of training results."""
    output_path = Path(output_dir)
    checkpoint_path = output_path / "n1_final.pt"
    
    if not checkpoint_path.exists():
        print(f"❌ No checkpoint found at {checkpoint_path}")
        return
    
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    
    report = {
        "checkpoint": str(checkpoint_path),
        "training_steps": checkpoint.get('step', 'unknown'),
        "model_config": {
            "in_channels": 6,
            "feature_dim": 256,
            "action_dim": 9
        },
        "hyperparameters": {
            "lr": 3e-4,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "log_std_init": -3.0
        }
    }
    
    # Add metrics if available
    metrics_path = output_path / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
            report["final_metrics"] = {
                "best_coverage": max(metrics.get('coverages', [0])),
                "final_coverage": metrics.get('coverages', [0])[-1] if metrics.get('coverages') else 0,
                "avg_coverage": np.mean(metrics.get('coverages', [0]))
            }
    
    # Save report
    report_path = output_path / "analysis_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n✓ Analysis Report Generated:")
    print(f"  {json.dumps(report, indent=2)}")
    print(f"\n  Saved to: {report_path}")


if __name__ == "__main__":
    import torch.nn as nn
    
    output_dir = "outputs/n1_training_full"
    
    print("=" * 80)
    print("N1 TRAINING ANALYSIS & VISUALIZATION")
    print("=" * 80)
    
    # Generate summary report
    generate_summary_report(output_dir)
    
    # Plot training curves if metrics exist
    print("\n" + "=" * 80)
    print("Attempting to plot training curves...")
    print("=" * 80)
    try:
        plot_training_curves(output_dir)
    except Exception as e:
        print(f"⚠ Could not plot curves: {e}")
    
    # Visualize sample prediction
    print("\n" + "=" * 80)
    print("Loading checkpoint and visualizing sample prediction...")
    print("=" * 80)
    checkpoint_path = Path(output_dir) / "n1_final.pt"
    
    if checkpoint_path.exists():
        try:
            visualize_sample_prediction(str(checkpoint_path))
        except Exception as e:
            print(f"⚠ Could not visualize sample: {e}")
    else:
        print(f"❌ Checkpoint not found: {checkpoint_path}")
    
    print("\n" + "=" * 80)
    print("Analysis complete!")
    print("=" * 80)
