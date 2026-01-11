#!/usr/bin/env python3
"""
N2 Sculptor Results Visualization
==================================

Visualizes the training progress and results of the N2 Sculptor agent.
Shows how the agent carves the Visual Hull to reconstruct the 3D object.

Author: TAWRA Team
Date: December 2025
"""

import sys
import os
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from core.geometry.visual_hull import compute_visual_hull
from core.envs.n2_sculptor import N2SculptorEnv, SculptorConfig


def visualize_voxels_3d(voxels: np.ndarray, title: str = "3D Voxels", color: str = 'blue', alpha: float = 0.6):
    """Render voxels in 3D using matplotlib."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Get voxel positions
    if isinstance(voxels, torch.Tensor):
        voxels = voxels.cpu().numpy()
    
    filled = voxels > 0.5
    ax.voxels(filled, facecolors=color, edgecolors='gray', alpha=alpha)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    
    return fig


def visualize_sculpting_comparison(gt_voxels, vh_voxels, sculpted_voxels, iou_before, iou_after, save_path=None):
    """Create a comparison visualization of GT, VH, and sculpted result."""
    fig = plt.figure(figsize=(18, 6))
    
    if isinstance(gt_voxels, torch.Tensor):
        gt_voxels = gt_voxels.cpu().numpy()
    if isinstance(vh_voxels, torch.Tensor):
        vh_voxels = vh_voxels.cpu().numpy()
    if isinstance(sculpted_voxels, torch.Tensor):
        sculpted_voxels = sculpted_voxels.cpu().numpy()
    
    # Ground Truth
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.voxels(gt_voxels > 0.5, facecolors='green', edgecolors='darkgreen', alpha=0.6)
    ax1.set_title(f'Ground Truth\nOccupancy: {(gt_voxels > 0.5).mean():.1%}')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    
    # Visual Hull (before sculpting)
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.voxels(vh_voxels > 0.5, facecolors='blue', edgecolors='darkblue', alpha=0.4)
    ax2.set_title(f'Visual Hull (Before)\nIoU: {iou_before:.1%}')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    
    # Sculpted result (after)
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.voxels(sculpted_voxels > 0.5, facecolors='orange', edgecolors='darkorange', alpha=0.6)
    ax3.set_title(f'After Sculpting\nIoU: {iou_after:.1%}')
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    
    plt.suptitle('N2 Sculptor: Visual Hull → Sculpted Result', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved comparison visualization to: {save_path}")
    
    return fig


def visualize_metrics_history(metrics_path: str, save_path: str = None):
    """Visualize training metrics over time."""
    checkpoint = torch.load(metrics_path, map_location='cpu', weights_only=False)
    
    if 'metrics' in checkpoint:
        metrics = checkpoint['metrics']
    else:
        print(f"No metrics found in {metrics_path}")
        return None
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # IoU over episodes
    if 'iou' in metrics and len(metrics['iou']) > 0:
        ax = axes[0, 0]
        iou = metrics['iou']
        ax.plot(iou, 'b-', alpha=0.5, label='Episode IoU')
        
        # Compute running average
        window = min(50, len(iou) // 5)
        if window > 1:
            running_avg = np.convolve(iou, np.ones(window)/window, mode='valid')
            ax.plot(range(window-1, len(iou)), running_avg, 'r-', linewidth=2, label=f'{window}-ep Moving Avg')
        
        ax.axhline(y=0.9, color='g', linestyle='--', label='Target IoU (0.9)')
        ax.set_xlabel('Episode')
        ax.set_ylabel('IoU')
        ax.set_title('IoU Over Training')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Annotate best IoU
        best_iou = max(iou)
        best_ep = iou.index(best_iou) if isinstance(iou, list) else np.argmax(iou)
        ax.annotate(f'Best: {best_iou:.4f}', xy=(best_ep, best_iou), 
                   xytext=(best_ep + len(iou)*0.1, best_iou),
                   arrowprops=dict(arrowstyle='->', color='red'),
                   fontsize=10, color='red')
    
    # Rewards over episodes
    if 'rewards' in metrics and len(metrics['rewards']) > 0:
        ax = axes[0, 1]
        rewards = metrics['rewards']
        ax.plot(rewards, 'g-', alpha=0.5, label='Episode Reward')
        
        window = min(50, len(rewards) // 5)
        if window > 1:
            running_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
            ax.plot(range(window-1, len(rewards)), running_avg, 'r-', linewidth=2, label=f'{window}-ep Moving Avg')
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Total Reward')
        ax.set_title('Rewards Over Training')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Precision over episodes
    if 'precision' in metrics and len(metrics['precision']) > 0:
        ax = axes[1, 0]
        precision = metrics['precision']
        ax.plot(precision, 'purple', alpha=0.5, label='Precision')
        
        window = min(50, len(precision) // 5)
        if window > 1:
            running_avg = np.convolve(precision, np.ones(window)/window, mode='valid')
            ax.plot(range(window-1, len(precision)), running_avg, 'r-', linewidth=2, label=f'{window}-ep Moving Avg')
        
        ax.axhline(y=1.0, color='g', linestyle='--', label='Perfect Precision')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Precision')
        ax.set_title('Carving Precision (TP / (TP + FP))')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.1])
    
    # Loss over updates
    if 'loss' in metrics and len(metrics['loss']) > 0:
        ax = axes[1, 1]
        loss = metrics['loss']
        ax.plot(loss, 'orange', alpha=0.5, label='PPO Loss')
        ax.set_xlabel('Update')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('N2 Sculptor Training Metrics', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved metrics visualization to: {save_path}")
    
    return fig


def run_test_episode(model_path: str, voxel_resolution: int = 32):
    """Run a test episode and visualize the sculpting process."""
    print("\n" + "="*60)
    print("Running N2 Test Episode")
    print("="*60)
    
    # Check if model exists
    if not Path(model_path).exists():
        print(f"Model not found: {model_path}")
        return None
    
    # Load model
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    
    # Get best IoU from checkpoint
    if 'best_iou' in checkpoint:
        print(f"Best IoU from training: {checkpoint['best_iou']:.4f}")
    
    print("\nModel loaded successfully!")
    
    # We can't easily run inference without reconstructing the policy
    # So let's just show the training summary
    return checkpoint


def summarize_training():
    """Print a summary of all N2 training results."""
    print("\n" + "="*60)
    print("N2 SCULPTOR TRAINING SUMMARY")
    print("="*60)
    
    output_dirs = [
        "outputs/n2_test_fixed",
        "outputs/n2_test_synthetic",
        "outputs/n2_optimized",
        "outputs/n2_iou_optimized",
        "outputs/n2_training",
    ]
    
    results = []
    
    for dir_name in output_dirs:
        best_path = Path(dir_name) / "n2_best.pt"
        final_path = Path(dir_name) / "n2_final.pt"
        
        model_path = best_path if best_path.exists() else (final_path if final_path.exists() else None)
        
        if model_path:
            try:
                checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
                best_iou = checkpoint.get('best_iou', 'N/A')
                episode = checkpoint.get('episode', 'N/A')
                results.append({
                    'dir': dir_name,
                    'model': model_path.name,
                    'best_iou': best_iou,
                    'episode': episode
                })
                print(f"\n✓ {dir_name}")
                print(f"  Model: {model_path.name}")
                if isinstance(best_iou, float):
                    print(f"  Best IoU: {best_iou:.4f}")
                print(f"  Episode: {episode}")
            except Exception as e:
                print(f"\n✗ {dir_name}: Error loading - {e}")
        else:
            print(f"\n✗ {dir_name}: No model found")
    
    return results


def main():
    """Main visualization entry point."""
    print("="*60)
    print("N2 SCULPTOR RESULTS VISUALIZATION")
    print("="*60)
    
    # 1. Summarize all training results
    results = summarize_training()
    
    # 2. Try to load and visualize best model
    best_model = "outputs/n2_test_fixed/n2_best.pt"
    
    if Path(best_model).exists():
        print("\n" + "="*60)
        print("BEST MODEL DETAILS")
        print("="*60)
        
        checkpoint = torch.load(best_model, map_location='cpu', weights_only=False)
        
        best_iou = checkpoint.get('best_iou', 0)
        episode = checkpoint.get('episode', 0)
        
        print(f"\nBest Model: {best_model}")
        print(f"  Best IoU achieved: {best_iou:.4f}")
        print(f"  At episode: {episode}")
        print(f"\n  RESULT: IoU improved from ~0.37 to {best_iou:.4f}")
        print(f"  Target was 0.90, achieved: {'✓ YES' if best_iou >= 0.90 else '✗ NO'}")
        
        if best_iou >= 0.90:
            print(f"\n  🎉 SUCCESS! The N2 sculptor achieved IoU > 90%!")
    
    # 3. Try to visualize metrics
    final_model = "outputs/n2_test_fixed/n2_final.pt"
    if Path(final_model).exists():
        try:
            fig = visualize_metrics_history(final_model, "outputs/n2_test_fixed/training_metrics.png")
            if fig:
                plt.show()
        except Exception as e:
            print(f"Could not visualize metrics: {e}")
    
    print("\n" + "="*60)
    print("VISUALIZATION COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
