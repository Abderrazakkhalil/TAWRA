#!/usr/bin/env python
"""
TAWRA Quantitative Benchmarking Script
========================================

Performs quantitative evaluation of the TAWRA pipeline:
    1. Iterate over the Test Set
    2. Compute metrics: IoU, Precision, Recall, Inference Time
    3. Save CSV report to outputs/benchmark_results.csv
    4. Print summary table to console (Mean/Std Dev)

Output: 
    - outputs/benchmark_results.csv
    - outputs/benchmark_results.json

Usage:
    python scripts/evaluation/benchmark_stats.py
    python scripts/evaluation/benchmark_stats.py --n_samples 100
    python scripts/evaluation/benchmark_stats.py --data_dir D:/TAWRA_Dataset_V2

Author: TAWRA Team
Date: December 2025
"""

import sys
import argparse
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Try pandas import
try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False
    print("[WARN] pandas not installed. CSV output will be simplified.")

# Project imports
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import correct visual hull from src/core
from src.core.visual_hull import compute_visual_hull as compute_visual_hull_core


# =============================================================================
# RESULT DATA CLASS
# =============================================================================

@dataclass
class SampleResult:
    """Results for a single sample."""
    sample_id: str
    
    # IoU Metrics
    iou_vh: float           # Visual Hull IoU
    iou_final: float        # After N2 sculpting
    
    # Precision / Recall
    precision: float
    recall: float
    f1_score: float
    
    # Volume metrics
    volume_gt: int
    volume_vh: int
    volume_final: int
    compression_ratio: float
    
    # Timing (milliseconds)
    time_vh_ms: float
    time_n1_ms: float
    time_n2_ms: float
    time_total_ms: float


# =============================================================================
# NETWORK ARCHITECTURES (same as visualize_pipeline.py)
# =============================================================================

class N1Policy(nn.Module):
    """N1 Policy - OBB Parameter Prediction."""
    
    def __init__(self, feature_dim: int = 256, hidden_dim: int = 128, action_dim: int = 9):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2))
        )
        
        self.sil_fc = nn.Sequential(
            nn.Linear(256 * 4, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU()
        )
        
        self.obb_encoder = nn.Sequential(
            nn.Linear(9, 64),
            nn.LayerNorm(64),
            nn.ReLU()
        )
        
        self.backbone = nn.Sequential(
            nn.Linear(feature_dim + 64, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
    
    def forward(self, silhouettes: torch.Tensor, obb_params: torch.Tensor) -> torch.Tensor:
        x = self.conv(silhouettes)
        x = x.view(x.size(0), -1)
        x = self.sil_fc(x)
        obb_feat = self.obb_encoder(obb_params)
        combined = torch.cat([x, obb_feat], dim=-1)
        features = self.backbone(combined)
        return self.actor_mean(features)


class N2Policy(nn.Module):
    """N2 Policy - Voxel Sculpting (Simple architecture matching n2_simple checkpoint)."""
    
    def __init__(self, resolution: int = 32, max_valid: int = 5000):
        super().__init__()
        self.max_valid = max_valid
        
        # Architecture matching n2_simple checkpoint
        self.voxel_encoder = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv3d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv3d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool3d(2)
        )
        
        self.sil_encoder = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4)
        )
        
        # 64*8 (voxel) + 64*16 (sil) = 512 + 1024 = 1536
        self.backbone = nn.Sequential(
            nn.Linear(1536, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU()
        )
        
        self.actor = nn.Linear(128, max_valid)
        self.critic = nn.Linear(128, 1)
    
    def forward(self, obs: Dict, valid_count: int = None):
        voxels = obs['voxels']
        silhouettes = obs['silhouettes']
        
        if voxels.dim() == 3:
            voxels = voxels.unsqueeze(0).unsqueeze(0)
        elif voxels.dim() == 4:
            voxels = voxels.unsqueeze(1)
        if silhouettes.dim() == 3:
            silhouettes = silhouettes.unsqueeze(0)
        
        vox_feat = self.voxel_encoder(voxels).view(voxels.size(0), -1)
        sil_feat = self.sil_encoder(silhouettes).view(silhouettes.size(0), -1)
        combined = torch.cat([vox_feat, sil_feat], dim=-1)
        features = self.backbone(combined)
        
        logits = self.actor(features)
        if valid_count:
            logits = logits[:, :valid_count]
        return logits, self.critic(features)


# =============================================================================
# METRICS
# =============================================================================

def compute_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    """
    Compute IoU, Precision, Recall, F1.
    
    Args:
        pred: predicted voxels (binary)
        target: ground truth voxels (binary)
    
    Returns:
        dict with metrics
    """
    pred = pred > 0.5
    target = target > 0.5
    
    intersection = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    
    pred_sum = pred.sum()
    target_sum = target.sum()
    
    # IoU
    iou = intersection / union if union > 0 else 1.0
    
    # Precision = TP / (TP + FP) = intersection / pred_sum
    precision = intersection / pred_sum if pred_sum > 0 else 1.0
    
    # Recall = TP / (TP + FN) = intersection / target_sum
    recall = intersection / target_sum if target_sum > 0 else 1.0
    
    # F1
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    
    return {
        'iou': float(iou),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'volume_pred': int(pred_sum),
        'volume_target': int(target_sum)
    }


# =============================================================================
# GEOMETRY
# =============================================================================

def compute_visual_hull(silhouettes: torch.Tensor, resolution: int = 32) -> torch.Tensor:
    """Compute visual hull using the correct function from src/core."""
    return compute_visual_hull_core(silhouettes, voxel_resolution=resolution)


def apply_n2_sculpting(n2_model, visual_hull, silhouettes, device, max_steps=30):
    """Apply N2 model to sculpt the visual hull."""
    n2_model.eval()
    current_state = visual_hull.clone()
    
    with torch.no_grad():
        for _ in range(max_steps):
            padded = F.pad(current_state.unsqueeze(0).unsqueeze(0), 
                          (1,1,1,1,1,1), mode='constant', value=0)
            neighbors = (
                padded[0, 0, :-2, 1:-1, 1:-1] + padded[0, 0, 2:, 1:-1, 1:-1] +
                padded[0, 0, 1:-1, :-2, 1:-1] + padded[0, 0, 1:-1, 2:, 1:-1] +
                padded[0, 0, 1:-1, 1:-1, :-2] + padded[0, 0, 1:-1, 1:-1, 2:]
            )
            is_boundary = (current_state > 0.5) & (neighbors < 6)
            boundary_indices = torch.nonzero(is_boundary, as_tuple=False)
            n_valid = len(boundary_indices)
            
            if n_valid == 0:
                break
            
            obs = {'voxels': current_state.to(device), 'silhouettes': silhouettes.to(device)}
            logits, _ = n2_model(obs, min(n_valid, n2_model.max_valid))
            probs = F.softmax(logits, dim=-1)
            
            n_to_remove = min(max(1, n_valid // 20), n_valid)
            _, top_indices = probs[0].topk(n_to_remove)
            
            for idx in top_indices:
                if idx < n_valid:
                    c = boundary_indices[idx]
                    current_state[c[0], c[1], c[2]] = 0
    
    return current_state


# =============================================================================
# DATASET
# =============================================================================

def load_silhouettes_from_pngs(silhouettes_dir: Path, target_size: int = 128) -> np.ndarray:
    """
    Load 6 silhouette PNG images and stack into (6, H, W) array.
    Order: front, back, left, right, top, bottom
    """
    from PIL import Image
    
    view_order = ['front', 'back', 'left', 'right', 'top', 'bottom']
    silhouettes = []
    
    for view in view_order:
        img_path = silhouettes_dir / f'{view}.png'
        if img_path.exists():
            img = Image.open(img_path).convert('L')  # Grayscale
            img = img.resize((target_size, target_size), Image.NEAREST)
            arr = np.array(img).astype(np.float32) / 255.0
            silhouettes.append(arr)
        else:
            silhouettes.append(np.zeros((target_size, target_size), dtype=np.float32))
    
    return np.stack(silhouettes, axis=0)


def load_test_samples(data_dir: str, n_samples: Optional[int] = None):
    """Load test samples."""
    data_path = Path(data_dir)
    
    if (data_path / 'test').exists():
        sample_dirs = list((data_path / 'test').iterdir())
    else:
        sample_dirs = [d for d in data_path.iterdir() if d.is_dir()]
    
    # Filter to directories with silhouettes folder
    valid_samples = [d for d in sample_dirs if (d / 'silhouettes').exists()]
    
    if n_samples and n_samples < len(valid_samples):
        import random
        valid_samples = random.sample(valid_samples, n_samples)
    
    samples = []
    for sample_dir in valid_samples:
        # Load silhouettes from PNG files
        silhouettes = load_silhouettes_from_pngs(sample_dir / 'silhouettes')
        
        # Load voxels - try different file locations
        gt_voxels = None
        if (sample_dir / 'voxels_64.npy').exists():
            gt_voxels = np.load(sample_dir / 'voxels_64.npy').astype(np.float32)
        elif (sample_dir / 'voxels_32.npy').exists():
            gt_voxels = np.load(sample_dir / 'voxels_32.npy').astype(np.float32)
        elif (sample_dir / 'rl_data.npz').exists():
            data = np.load(sample_dir / 'rl_data.npz')
            if 'voxel_grid' in data:
                gt_voxels = data['voxel_grid'].astype(np.float32)
            elif 'voxels' in data:
                gt_voxels = data['voxels'].astype(np.float32)
        
        if gt_voxels is None:
            gt_voxels = np.zeros((32, 32, 32), dtype=np.float32)
        
        # Resize voxels to 32^3 if needed using PyTorch
        if gt_voxels.shape[0] != 32:
            vox_tensor = torch.from_numpy(gt_voxels).unsqueeze(0).unsqueeze(0)
            vox_resized = F.interpolate(vox_tensor, size=(32, 32, 32), mode='nearest')
            gt_voxels = vox_resized.squeeze().numpy()
        
        samples.append({
            'sample_id': sample_dir.name,
            'silhouettes': torch.from_numpy(silhouettes),
            'gt_voxels': torch.from_numpy(gt_voxels)
        })
    
    return samples


# =============================================================================
# MAIN BENCHMARK
# =============================================================================

def run_benchmark(args):
    """Run full benchmark."""
    
    print("=" * 70)
    print("TAWRA QUANTITATIVE BENCHMARK")
    print("=" * 70)
    
    # Paths
    n1_path = PROJECT_ROOT / args.n1_path
    n2_path = PROJECT_ROOT / args.n2_path
    
    if not n1_path.exists():
        n1_path = PROJECT_ROOT / "models" / "deployment" / "n1_best.pt"
    if not n2_path.exists():
        n2_path = PROJECT_ROOT / "models" / "deployment" / "n2_best.pt"
    
    print(f"N1: {n1_path}")
    print(f"N2: {n2_path}")
    print(f"Data: {args.data_dir}")
    print()
    
    # Load models
    print("[1/3] Loading models...")
    
    n1_model = N1Policy()
    n1_state = torch.load(str(n1_path), map_location='cpu', weights_only=False)
    n1_model.load_state_dict(n1_state.get('policy_state_dict', n1_state), strict=False)
    n1_model.to(args.device).eval()
    
    n2_model = N2Policy()
    n2_state = torch.load(str(n2_path), map_location='cpu', weights_only=False)
    n2_model.load_state_dict(n2_state.get('policy_state_dict', n2_state), strict=False)
    n2_model.to(args.device).eval()
    
    print("  ✓ Models loaded")
    
    # Load data
    print("[2/3] Loading test data...")
    samples = load_test_samples(args.data_dir, args.n_samples)
    print(f"  ✓ {len(samples)} samples")
    
    # Run benchmark
    print("[3/3] Running benchmark...")
    
    results: List[SampleResult] = []
    
    for i, sample in enumerate(samples):
        silhouettes = sample['silhouettes']
        gt_voxels = sample['gt_voxels'].numpy()
        sample_id = sample['sample_id']
        
        # Timing: Visual Hull
        t0 = time.perf_counter()
        visual_hull = compute_visual_hull(silhouettes)
        time_vh = (time.perf_counter() - t0) * 1000
        
        # Timing: N1 (just inference, not OBB application for simplicity)
        t0 = time.perf_counter()
        with torch.no_grad():
            obb_params = torch.zeros(1, 9)
            _ = n1_model(silhouettes.unsqueeze(0).to(args.device), obb_params.to(args.device))
        time_n1 = (time.perf_counter() - t0) * 1000
        
        # Timing: N2 Sculpting
        t0 = time.perf_counter()
        n2_output = apply_n2_sculpting(n2_model, visual_hull, silhouettes, args.device)
        time_n2 = (time.perf_counter() - t0) * 1000
        
        # Convert to numpy
        vh_np = visual_hull.numpy()
        final_np = n2_output.numpy()
        
        # Metrics
        vh_metrics = compute_metrics(vh_np, gt_voxels)
        final_metrics = compute_metrics(final_np, gt_voxels)
        
        # Compression ratio
        vol_vh = vh_np.sum()
        vol_final = final_np.sum()
        compression = vol_vh / vol_final if vol_final > 0 else 1.0
        
        result = SampleResult(
            sample_id=sample_id,
            iou_vh=vh_metrics['iou'],
            iou_final=final_metrics['iou'],
            precision=final_metrics['precision'],
            recall=final_metrics['recall'],
            f1_score=final_metrics['f1'],
            volume_gt=int(gt_voxels.sum()),
            volume_vh=int(vol_vh),
            volume_final=int(vol_final),
            compression_ratio=float(compression),
            time_vh_ms=time_vh,
            time_n1_ms=time_n1,
            time_n2_ms=time_n2,
            time_total_ms=time_vh + time_n1 + time_n2
        )
        results.append(result)
        
        if (i + 1) % 10 == 0 or i == 0 or i == len(samples) - 1:
            print(f"  [{i+1:4d}/{len(samples)}] VH IoU: {result.iou_vh:.3f} | "
                  f"N2 IoU: {result.iou_final:.3f} | Time: {result.time_total_ms:.1f}ms")
    
    return results


def save_results(results: List[SampleResult], output_dir: Path):
    """Save results to CSV and JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert to dicts
    data = [asdict(r) for r in results]
    
    # CSV
    csv_path = output_dir / "benchmark_results.csv"
    if HAS_PANDAS:
        df = pd.DataFrame(data)
        df.to_csv(csv_path, index=False)
    else:
        # Simple CSV
        with open(csv_path, 'w') as f:
            if data:
                f.write(','.join(data[0].keys()) + '\n')
                for row in data:
                    f.write(','.join(str(v) for v in row.values()) + '\n')
    
    print(f"  ✓ CSV: {csv_path}")
    
    # JSON with summary
    summary = {
        'n_samples': len(results),
        'iou_final': {
            'mean': float(np.mean([r.iou_final for r in results])),
            'std': float(np.std([r.iou_final for r in results])),
            'min': float(np.min([r.iou_final for r in results])),
            'max': float(np.max([r.iou_final for r in results]))
        },
        'precision': {
            'mean': float(np.mean([r.precision for r in results])),
            'std': float(np.std([r.precision for r in results]))
        },
        'recall': {
            'mean': float(np.mean([r.recall for r in results])),
            'std': float(np.std([r.recall for r in results]))
        },
        'timing_ms': {
            'vh': float(np.mean([r.time_vh_ms for r in results])),
            'n1': float(np.mean([r.time_n1_ms for r in results])),
            'n2': float(np.mean([r.time_n2_ms for r in results])),
            'total': float(np.mean([r.time_total_ms for r in results]))
        }
    }
    
    json_path = output_dir / "benchmark_results.json"
    with open(json_path, 'w') as f:
        json.dump({'summary': summary, 'samples': data}, f, indent=2)
    
    print(f"  ✓ JSON: {json_path}")


def print_summary(results: List[SampleResult]):
    """Print summary table to console."""
    
    print()
    print("=" * 70)
    print("BENCHMARK SUMMARY")
    print("=" * 70)
    
    # IoU
    ious = [r.iou_final for r in results]
    print(f"\n┌{'─' * 68}┐")
    print(f"│{'IoU METRICS':^68}│")
    print(f"├{'─' * 68}┤")
    print(f"│  Mean IoU:       {np.mean(ious):6.4f} ± {np.std(ious):.4f}                          │")
    print(f"│  Min IoU:        {np.min(ious):6.4f}                                        │")
    print(f"│  Max IoU:        {np.max(ious):6.4f}                                        │")
    print(f"│  Median IoU:     {np.median(ious):6.4f}                                        │")
    print(f"└{'─' * 68}┘")
    
    # Precision / Recall
    precs = [r.precision for r in results]
    recs = [r.recall for r in results]
    f1s = [r.f1_score for r in results]
    print(f"\n┌{'─' * 68}┐")
    print(f"│{'PRECISION / RECALL':^68}│")
    print(f"├{'─' * 68}┤")
    print(f"│  Precision:      {np.mean(precs):6.4f} ± {np.std(precs):.4f}                          │")
    print(f"│  Recall:         {np.mean(recs):6.4f} ± {np.std(recs):.4f}                          │")
    print(f"│  F1 Score:       {np.mean(f1s):6.4f} ± {np.std(f1s):.4f}                          │")
    print(f"└{'─' * 68}┘")
    
    # Timing
    times = [r.time_total_ms for r in results]
    print(f"\n┌{'─' * 68}┐")
    print(f"│{'INFERENCE TIME (ms)':^68}│")
    print(f"├{'─' * 68}┤")
    print(f"│  Visual Hull:    {np.mean([r.time_vh_ms for r in results]):6.1f} ms                                   │")
    print(f"│  N1 Inference:   {np.mean([r.time_n1_ms for r in results]):6.1f} ms                                   │")
    print(f"│  N2 Sculpting:   {np.mean([r.time_n2_ms for r in results]):6.1f} ms                                   │")
    print(f"│  Total:          {np.mean(times):6.1f} ms                                   │")
    print(f"└{'─' * 68}┘")
    
    # IoU Distribution
    bins = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 1.01)]
    print(f"\n┌{'─' * 68}┐")
    print(f"│{'IoU DISTRIBUTION':^68}│")
    print(f"├{'─' * 68}┤")
    for lo, hi in bins:
        count = sum(1 for iou in ious if lo <= iou < hi)
        pct = count / len(ious) * 100
        bar = '█' * int(pct / 5)
        label = f"{lo:.2f}-{hi:.2f}" if hi < 1.0 else f"{lo:.2f}-1.00"
        print(f"│  {label}: {count:4d} ({pct:5.1f}%) {bar:20s}    │")
    print(f"└{'─' * 68}┘")


def main():
    parser = argparse.ArgumentParser(description="TAWRA Benchmark")
    parser.add_argument('--n_samples', type=int, default=None, help='Number of samples (None=all)')
    parser.add_argument('--data_dir', type=str, default='D:/TAWRA_Dataset_V2')
    parser.add_argument('--n1_path', type=str, default='checkpoints/release/n1_best.pt')
    parser.add_argument('--n2_path', type=str, default='checkpoints/release/n2_best.pt')
    parser.add_argument('--output_dir', type=str, default='outputs')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    
    # Run benchmark
    results = run_benchmark(args)
    
    # Save results
    output_dir = PROJECT_ROOT / args.output_dir
    print()
    print("Saving results...")
    save_results(results, output_dir)
    
    # Print summary
    print_summary(results)
    
    print()
    print("=" * 70)
    print("BENCHMARK COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
