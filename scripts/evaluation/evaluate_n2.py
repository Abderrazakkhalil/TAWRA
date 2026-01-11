#!/usr/bin/env python
"""
Evaluate N2 model on test set and visualize results.
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.train_n2_optimized import (
    N2PolicyOptimized, N2EnvOptimized, TAWRADataset, load_n1, Config
)


def evaluate_and_visualize(
    n1_checkpoint: str,
    n2_checkpoint: str,
    data_dir: str,
    output_dir: str,
    n_samples: int = 20,
    device: str = 'cpu'
):
    """Evaluate N2 on test set and visualize results."""
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("N2 EVALUATION AND VISUALIZATION")
    print("=" * 70)
    
    # Load test dataset
    test_dataset = TAWRADataset(data_dir, split='test')
    print(f"[DATA] Test samples: {len(test_dataset)}")
    
    # Load N1 policy
    n1_policy = load_n1(n1_checkpoint, device=device)
    
    # Create config
    config = Config()
    
    # Create environment
    env = N2EnvOptimized(
        n1_model=n1_policy,
        config=config,
        device=device
    )
    
    # Load N2 policy
    config = Config()
    policy = N2PolicyOptimized(config).to(device)
    checkpoint = torch.load(n2_checkpoint, map_location=device)
    policy.load_state_dict(checkpoint['policy_state_dict'])
    policy.eval()
    print(f"[N2] Loaded from {n2_checkpoint}")
    
    # Evaluate
    n_test = min(n_samples, len(test_dataset))
    results = []
    
    print(f"\nEvaluating on {n_test} test samples...")
    
    for i in range(n_test):
        sil, vox = test_dataset[i]
        env.load_asset(sil, vox)
        obs, _ = env.reset()
        
        # Store initial state
        initial_voxels = env.current_state.copy()
        initial_iou = env._compute_iou()
        
        done = False
        step_count = 0
        
        while not done:
            with torch.no_grad():
                obs_t = {
                    'voxels': torch.from_numpy(obs['voxels']).float().to(device),
                    'boundary_mask': torch.from_numpy(obs['boundary_mask']).float().to(device),
                    'silhouettes': torch.from_numpy(obs['silhouettes']).float().to(device),
                    'surface_dist': torch.from_numpy(obs['surface_dist']).float().to(device),
                    'obb_params': torch.from_numpy(obs['obb_params']).float().to(device),
                }
                valid_count = obs['n_valid']
                
                if valid_count == 0:
                    break
                
                logits, _ = policy.forward(obs_t, valid_count)
                probs = F.softmax(logits[:, :valid_count], dim=-1).squeeze(0)
                n_actions = min(8, valid_count)
                action = torch.multinomial(probs, n_actions, replacement=False).cpu().numpy()
            
            obs, _, done, _, info = env.step(action)
            step_count += 1
        
        final_iou = info.get('iou', 0)
        final_precision = info.get('precision', 0)
        final_voxels = env.current_state.copy()
        
        results.append({
            'sample_idx': i,
            'initial_iou': float(initial_iou),
            'final_iou': float(final_iou),
            'precision': float(final_precision),
            'steps': step_count,
            'improvement': float(final_iou - initial_iou),
            'initial_voxels': initial_voxels,
            'final_voxels': final_voxels,
            'target_voxels': env.gt_voxels.copy(),
        })
        
        print(f"  Sample {i+1:3d}/{n_test}: IoU {initial_iou:.3f} → {final_iou:.3f} "
              f"(Δ={final_iou-initial_iou:+.3f}), Steps: {step_count}")
    
    # Summary statistics
    ious = [r['final_iou'] for r in results]
    improvements = [r['improvement'] for r in results]
    
    print("\n" + "=" * 70)
    print("TEST SET SUMMARY")
    print("=" * 70)
    print(f"  Samples evaluated: {n_test}")
    print(f"  Mean IoU: {np.mean(ious):.4f} ± {np.std(ious):.4f}")
    print(f"  Min IoU: {np.min(ious):.4f}")
    print(f"  Max IoU: {np.max(ious):.4f}")
    print(f"  Mean Improvement: {np.mean(improvements):+.4f}")
    print("=" * 70)
    
    # Save numeric results
    summary = {
        'n_samples': n_test,
        'mean_iou': float(np.mean(ious)),
        'std_iou': float(np.std(ious)),
        'min_iou': float(np.min(ious)),
        'max_iou': float(np.max(ious)),
        'mean_improvement': float(np.mean(improvements)),
        'individual_results': [
            {'sample': r['sample_idx'], 'initial_iou': r['initial_iou'], 
             'final_iou': r['final_iou'], 'improvement': r['improvement']}
            for r in results
        ]
    }
    
    with open(output_path / 'test_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to: {output_path / 'test_results.json'}")
    
    # Visualize best and worst results
    visualize_results(results, output_path)
    
    return results


def visualize_results(results, output_path):
    """Visualize sculpting results."""
    
    # Sort by final IoU
    sorted_results = sorted(results, key=lambda x: x['final_iou'], reverse=True)
    
    # Pick best, worst, and some middle samples
    n_viz = min(6, len(results))
    viz_indices = []
    if len(results) >= 6:
        viz_indices = [0, 1, len(results)//3, 2*len(results)//3, -2, -1]
    else:
        viz_indices = list(range(n_viz))
    
    samples_to_viz = [sorted_results[i] for i in viz_indices[:n_viz]]
    
    # Create visualization figure
    fig, axes = plt.subplots(n_viz, 4, figsize=(16, 3 * n_viz))
    if n_viz == 1:
        axes = axes.reshape(1, -1)
    
    for row, sample in enumerate(samples_to_viz):
        # Get middle slice
        mid = 16
        
        target = sample['target_voxels'][mid]
        initial = sample['initial_voxels'][mid]
        final = sample['final_voxels'][mid]
        
        # Target
        axes[row, 0].imshow(target, cmap='Blues', vmin=0, vmax=1)
        axes[row, 0].set_title(f'Target (Sample {sample["sample_idx"]})')
        axes[row, 0].axis('off')
        
        # Initial (N1 output)
        axes[row, 1].imshow(initial, cmap='Oranges', vmin=0, vmax=1)
        axes[row, 1].set_title(f'N1 Output (IoU: {sample["initial_iou"]:.3f})')
        axes[row, 1].axis('off')
        
        # Final (N2 sculpted)
        axes[row, 2].imshow(final, cmap='Greens', vmin=0, vmax=1)
        axes[row, 2].set_title(f'N2 Sculpted (IoU: {sample["final_iou"]:.3f})')
        axes[row, 2].axis('off')
        
        # Overlay comparison
        rgb = np.zeros((32, 32, 3))
        # Target in blue
        rgb[:, :, 2] = target * 0.5
        # Final prediction in green where it matches
        rgb[:, :, 1] = (final * target) * 0.8
        # Errors in red
        rgb[:, :, 0] = (final * (1 - target)) * 0.8  # False positive
        rgb[:, :, 0] += ((1 - final) * target) * 0.5  # False negative (dimmer)
        
        axes[row, 3].imshow(np.clip(rgb, 0, 1))
        axes[row, 3].set_title(f'Overlay (Δ={sample["improvement"]:+.3f})')
        axes[row, 3].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path / 'n2_evaluation_samples.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Visualization saved to: {output_path / 'n2_evaluation_samples.png'}")
    
    # IoU distribution histogram
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    ious = [r['final_iou'] for r in results]
    improvements = [r['improvement'] for r in results]
    
    axes[0].hist(ious, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].axvline(np.mean(ious), color='red', linestyle='--', label=f'Mean: {np.mean(ious):.3f}')
    axes[0].set_xlabel('Final IoU')
    axes[0].set_ylabel('Count')
    axes[0].set_title('IoU Distribution on Test Set')
    axes[0].legend()
    
    axes[1].hist(improvements, bins=20, edgecolor='black', alpha=0.7, color='green')
    axes[1].axvline(np.mean(improvements), color='red', linestyle='--', 
                    label=f'Mean: {np.mean(improvements):+.3f}')
    axes[1].set_xlabel('IoU Improvement (Final - Initial)')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Improvement Distribution')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(output_path / 'n2_iou_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Distribution plot saved to: {output_path / 'n2_iou_distribution.png'}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate N2 model")
    parser.add_argument('--n1_checkpoint', type=str, default='models/deployment/n1_best.pt')
    parser.add_argument('--n2_checkpoint', type=str, default='outputs/n2_final_v2/n2_best.pt')
    parser.add_argument('--data_dir', type=str, default='D:/TAWRA_Dataset_V2')
    parser.add_argument('--output_dir', type=str, default='outputs/n2_final_v2/evaluation')
    parser.add_argument('--n_samples', type=int, default=50)
    parser.add_argument('--device', type=str, default='cpu')
    
    args = parser.parse_args()
    
    evaluate_and_visualize(
        n1_checkpoint=args.n1_checkpoint,
        n2_checkpoint=args.n2_checkpoint,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        n_samples=args.n_samples,
        device=args.device
    )


if __name__ == "__main__":
    main()
