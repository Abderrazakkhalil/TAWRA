#!/usr/bin/env python
"""
FORENSIC TEST: N2 Checkpoint "Lie Detector"
============================================

This script tests ALL N2 checkpoints using HONEST inference:
- NO GT masking - all boundary voxels are presented
- If model carves everything → CHEATER (trained with GT-mask)
- If model preserves reasonable shape → VALID

Author: TAWRA Forensic Auditor
Date: December 2025
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, List
import os
from scipy.ndimage import binary_erosion, binary_dilation, distance_transform_edt

from src.data.dataset import TAWRADataset
from src.core.visual_hull import compute_visual_hull


# =============================================================================
# MODEL ARCHITECTURES (Both variants to handle any checkpoint)
# =============================================================================

class N2PolicySimple(nn.Module):
    """Simple N2 architecture: 1-channel voxel, no OBB."""
    
    def __init__(self, max_valid: int = 5000):
        super().__init__()
        self.max_valid = max_valid
        
        self.voxel_encoder = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(4)
        )
        
        self.sil_encoder = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4)
        )
        
        self.backbone = nn.Sequential(
            nn.Linear(1536, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        self.actor = nn.Linear(128, max_valid)
        self.critic = nn.Linear(128, 1)
    
    def forward(self, obs: Dict, valid_count: int = None):
        voxels = obs['voxels']
        silhouettes = obs['silhouettes']
        
        if voxels.dim() == 4:
            voxels = voxels.unsqueeze(0)
        if voxels.dim() == 4:
            voxels = voxels.unsqueeze(1)
        if silhouettes.dim() == 3:
            silhouettes = silhouettes.unsqueeze(0)
        
        # Only use first channel if multi-channel
        if voxels.size(1) > 1:
            voxels = voxels[:, :1]
        
        vox_feat = self.voxel_encoder(voxels)
        vox_feat = vox_feat.view(vox_feat.size(0), -1)
        
        sil_feat = self.sil_encoder(silhouettes)
        sil_feat = sil_feat.view(sil_feat.size(0), -1)
        
        # Truncate/pad vox_feat to match expected size
        if vox_feat.size(1) > 512:
            vox_feat = vox_feat[:, :512]
        
        combined = torch.cat([vox_feat, sil_feat], dim=-1)
        
        if combined.size(1) < 1536:
            combined = F.pad(combined, (0, 1536 - combined.size(1)))
        elif combined.size(1) > 1536:
            combined = combined[:, :1536]
        
        features = self.backbone(combined)
        logits = self.actor(features)
        
        if valid_count is not None:
            logits[:, valid_count:] = float('-inf')
        
        return logits, self.critic(features)


class N2PolicyOptimized(nn.Module):
    """Optimized N2 architecture: 3-channel voxel + OBB encoder."""
    
    def __init__(self, max_valid: int = 5000):
        super().__init__()
        self.max_valid = max_valid
        
        self.voxel_conv1 = nn.Sequential(
            nn.Conv3d(3, 32, 3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(2)
        )
        self.voxel_conv2 = nn.Sequential(
            nn.Conv3d(32, 64, 3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(2)
        )
        self.voxel_conv3 = nn.Sequential(
            nn.Conv3d(64, 128, 3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(2)
        )
        
        self.sil_encoder = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(2)
        )
        
        self.obb_encoder = nn.Sequential(
            nn.Linear(9, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )
        
        self.backbone = nn.Sequential(
            nn.Linear(1600, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU()
        )
        
        self.actor = nn.Linear(256, max_valid)
        self.critic = nn.Linear(256, 1)
    
    def forward(self, obs: Dict, valid_count: int = None):
        voxels = obs['voxels']
        silhouettes = obs['silhouettes']
        obb_params = obs.get('obb_params', torch.zeros(1, 9))
        
        if voxels.dim() == 4:
            voxels = voxels.unsqueeze(0)
        if silhouettes.dim() == 3:
            silhouettes = silhouettes.unsqueeze(0)
        if obb_params.dim() == 1:
            obb_params = obb_params.unsqueeze(0)
        
        v = self.voxel_conv1(voxels)
        v = self.voxel_conv2(v)
        v = self.voxel_conv3(v)
        vox_feat = v.view(v.size(0), -1)
        
        s = self.sil_encoder(silhouettes)
        sil_feat = s.view(s.size(0), -1)
        
        obb_feat = self.obb_encoder(obb_params)
        
        combined = torch.cat([vox_feat, sil_feat, obb_feat], dim=-1)
        features = self.backbone(combined)
        logits = self.actor(features)
        
        if valid_count is not None:
            logits[:, valid_count:] = float('-inf')
        
        return logits, self.critic(features)


# =============================================================================
# HONEST BOUNDARY (NO GT MASKING)
# =============================================================================

def get_honest_boundary(voxels: np.ndarray) -> np.ndarray:
    """
    HONEST boundary computation - NO GT information.
    Returns ALL surface voxels, not just excess.
    """
    filled = voxels > 0.5
    eroded = binary_erosion(filled)
    boundary = filled & ~eroded  # Surface voxels only
    return boundary.astype(np.float32)


def detect_architecture(state_dict: dict) -> str:
    """Detect which architecture the checkpoint uses."""
    keys = list(state_dict.keys())
    
    # Check for optimized architecture markers
    if any('voxel_conv1' in k for k in keys):
        return 'optimized'
    if any('obb_encoder' in k for k in keys):
        return 'optimized'
    if any('voxel_encoder' in k for k in keys):
        return 'simple'
    
    # Check backbone input size
    for k, v in state_dict.items():
        if 'backbone.0.weight' in k:
            if v.shape[1] == 1600:
                return 'optimized'
            elif v.shape[1] == 1536:
                return 'simple'
    
    return 'unknown'


# =============================================================================
# FORENSIC TEST RUNNER
# =============================================================================

def run_forensic_test(
    checkpoint_path: str,
    silhouettes: np.ndarray,
    gt_voxels: np.ndarray,
    resolution: int = 32,
    max_steps: int = 100
) -> Dict:
    """
    Run forensic test on a single checkpoint using HONEST inference.
    
    Returns:
        - output_volume: Final voxel count
        - iou: IoU with ground truth
        - status: CHEATER or VALID
    """
    device = 'cpu'
    
    # Load checkpoint
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except Exception as e:
        return {
            'error': str(e),
            'status': 'LOAD_ERROR'
        }
    
    # Get state dict
    if 'policy_state_dict' in ckpt:
        state_dict = ckpt['policy_state_dict']
    elif 'model_state_dict' in ckpt:
        state_dict = ckpt['model_state_dict']
    else:
        return {'error': 'No state dict found', 'status': 'LOAD_ERROR'}
    
    # Detect architecture
    arch = detect_architecture(state_dict)
    
    # Create model
    try:
        if arch == 'optimized':
            model = N2PolicyOptimized(max_valid=5000)
        else:
            model = N2PolicySimple(max_valid=5000)
        
        model.load_state_dict(state_dict)
        model.eval()
    except Exception as e:
        return {
            'error': f'Model load failed: {str(e)[:50]}',
            'arch': arch,
            'status': 'ARCH_ERROR'
        }
    
    # Compute Visual Hull
    sil_tensor = torch.from_numpy(silhouettes).float()
    vh = compute_visual_hull(sil_tensor, voxel_resolution=resolution)
    current = vh.numpy().copy()
    
    initial_volume = int((current > 0.5).sum())
    
    # Resize GT if needed
    if gt_voxels.shape[0] != resolution:
        from scipy.ndimage import zoom
        scale = resolution / gt_voxels.shape[0]
        gt_scaled = zoom(gt_voxels, scale, order=0) > 0.5
    else:
        gt_scaled = gt_voxels > 0.5
    
    gt_volume = int(gt_scaled.sum())
    
    # Run HONEST inference (no GT masking)
    steps = 0
    actions_per_step = 8
    
    for step in range(max_steps):
        # HONEST boundary - ALL surface voxels
        boundary = get_honest_boundary(current)
        valid_indices = np.where(boundary.flatten() > 0.5)[0]
        
        if len(valid_indices) == 0:
            break
        
        # Prepare observation
        if arch == 'optimized':
            # 3-channel input
            surface_dist = distance_transform_edt(current > 0.5)
            surface_dist = surface_dist / (surface_dist.max() + 1e-6)
            voxels_3ch = np.stack([current, boundary, surface_dist], axis=0)
            voxels_t = torch.from_numpy(voxels_3ch).float().unsqueeze(0)
        else:
            # 1-channel input
            voxels_t = torch.from_numpy(current).float().unsqueeze(0).unsqueeze(0)
        
        sil_t = torch.from_numpy(silhouettes).float().unsqueeze(0)
        obb_t = torch.zeros(1, 9)
        
        obs = {
            'voxels': voxels_t,
            'silhouettes': sil_t,
            'obb_params': obb_t
        }
        
        with torch.no_grad():
            logits, _ = model(obs, len(valid_indices))
            probs = F.softmax(logits[:, :len(valid_indices)], dim=-1)
            
            n_actions = min(actions_per_step, len(valid_indices))
            if n_actions == 0:
                break
            
            actions = torch.multinomial(probs.squeeze(0), n_actions, replacement=False)
            actions = actions.cpu().numpy()
        
        # Execute carving
        for idx in actions:
            if idx < len(valid_indices):
                flat_idx = valid_indices[idx]
                pos = np.unravel_index(flat_idx, current.shape)
                current[pos] = 0.0
        
        steps += 1
    
    # Compute final metrics
    final_volume = int((current > 0.5).sum())
    
    pred = current > 0.5
    intersection = int((pred & gt_scaled).sum())
    union = int((pred | gt_scaled).sum())
    iou = intersection / max(union, 1)
    
    # Determine status
    volume_ratio = final_volume / max(initial_volume, 1)
    
    if final_volume == 0 or volume_ratio < 0.1:
        status = "🔴 CHEATER"
    elif iou >= 0.60:
        status = "🟢 VALID"
    elif iou >= 0.40:
        status = "🟡 MARGINAL"
    else:
        status = "🔴 CHEATER"
    
    return {
        'arch': arch,
        'checkpoint_iou': ckpt.get('best_iou', 'N/A'),
        'initial_volume': initial_volume,
        'final_volume': final_volume,
        'gt_volume': gt_volume,
        'volume_ratio': volume_ratio,
        'iou': iou,
        'steps': steps,
        'status': status
    }


def find_all_n2_checkpoints(root_dir: str) -> List[str]:
    """Find all N2 checkpoint files."""
    checkpoints = []
    for root, dirs, files in os.walk(root_dir):
        for f in files:
            if f.endswith('.pt') and 'n2' in f.lower():
                checkpoints.append(os.path.join(root, f))
    return checkpoints


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Forensic Test for N2 Checkpoints')
    parser.add_argument('--data_dir', type=str, required=True, help='Dataset path')
    parser.add_argument('--sample_idx', type=int, default=0, help='Test sample index')
    args = parser.parse_args()
    
    print("=" * 80)
    print("N2 CHECKPOINT FORENSIC TEST - 'LIE DETECTOR'")
    print("=" * 80)
    print(f"Dataset: {args.data_dir}")
    print(f"Test Sample: #{args.sample_idx}")
    print("=" * 80)
    
    # Load test sample
    dataset = TAWRADataset(args.data_dir, split='test')
    sil, vox = dataset[args.sample_idx]
    silhouettes = sil.numpy() if hasattr(sil, 'numpy') else np.array(sil)
    gt_voxels = vox.numpy() if hasattr(vox, 'numpy') else np.array(vox)
    
    print(f"✓ Test sample loaded: GT volume = {int((gt_voxels > 0.5).sum())} voxels")
    
    # Find all checkpoints
    project_root = Path(__file__).parent.parent.parent
    checkpoints = find_all_n2_checkpoints(str(project_root))
    
    print(f"\nFound {len(checkpoints)} N2 checkpoints to test:\n")
    
    # Run forensic tests
    results = []
    
    print("-" * 80)
    print(f"{'Checkpoint':<50} {'Size':>8} {'Arch':>10} {'IoU':>8} {'Status'}")
    print("-" * 80)
    
    for ckpt_path in sorted(checkpoints):
        # Get relative path and file size
        rel_path = os.path.relpath(ckpt_path, project_root)
        if len(rel_path) > 48:
            rel_path = "..." + rel_path[-45:]
        
        try:
            file_size = os.path.getsize(ckpt_path) / (1024 * 1024)  # MB
        except:
            file_size = 0
        
        # Run test
        result = run_forensic_test(
            ckpt_path,
            silhouettes,
            gt_voxels,
            resolution=32,
            max_steps=100
        )
        
        result['path'] = ckpt_path
        result['rel_path'] = rel_path
        result['file_size_mb'] = file_size
        results.append(result)
        
        # Print row
        iou_str = f"{result.get('iou', 0):.3f}" if 'iou' in result else "ERROR"
        arch_str = result.get('arch', 'N/A')[:10]
        status_str = result.get('status', 'ERROR')
        
        print(f"{rel_path:<50} {file_size:>7.2f}MB {arch_str:>10} {iou_str:>8} {status_str}")
    
    print("-" * 80)
    
    # Summary
    valid = [r for r in results if 'VALID' in r.get('status', '')]
    cheaters = [r for r in results if 'CHEATER' in r.get('status', '')]
    errors = [r for r in results if 'ERROR' in r.get('status', '')]
    
    print(f"\n{'='*80}")
    print("FORENSIC SUMMARY")
    print("=" * 80)
    print(f"Total checkpoints tested: {len(results)}")
    print(f"🟢 VALID:   {len(valid)}")
    print(f"🔴 CHEATER: {len(cheaters)}")
    print(f"⚠️  ERRORS:  {len(errors)}")
    
    if valid:
        print(f"\n✅ VALID MODELS FOUND:")
        for r in valid:
            print(f"   - {r['rel_path']} (IoU: {r['iou']:.3f})")
    else:
        print(f"\n❌ NO VALID MODELS FOUND - All models are CHEATERS or errored.")
        print("   RECOMMENDATION: Retrain N2 with HONEST boundary logic.")
    
    print("=" * 80)


if __name__ == '__main__':
    main()
