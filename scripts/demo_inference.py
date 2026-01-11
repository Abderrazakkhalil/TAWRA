#!/usr/bin/env python
"""
TAWRA Inference Demo - Pure Silhouette-to-3D Pipeline
=======================================================

This script demonstrates TAWRA's Sim-to-Real capability:
    Silhouettes → N1 (OBB) → Visual Hull → N2 (Sculpting) → 3D Model

CRITICAL CONSTRAINT:
    This script STRICTLY does NOT load Ground Truth voxels for masking 
    or decision making. The model operates purely on 2D silhouettes.

The only use of GT (if available) is for POST-HOC evaluation (IoU computation),
which happens AFTER the reconstruction is complete.

Usage:
    python scripts/demo_inference.py \
        --input_dir data/samples/new_object \
        --n1_checkpoint models/deployment/n1_best.pt \
        --n2_checkpoint models/deployment/n2_best.pt \
        --output_dir outputs/inference

Author: TAWRA Team  
Date: December 2025
"""

import sys
import argparse
import time
from pathlib import Path
from typing import Dict, Tuple, Optional
import json

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_erosion


# =============================================================================
# MODEL ARCHITECTURES (must match training)
# =============================================================================

class N1Policy(nn.Module):
    """N1 Policy for OBB prediction."""
    
    def __init__(self):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2))
        )
        
        self.sil_fc = nn.Sequential(
            nn.Linear(1024, 256),
            nn.LayerNorm(256),
        )
        
        self.obb_encoder = nn.Sequential(
            nn.Linear(9, 64),
            nn.LayerNorm(64),
        )
        
        self.backbone = nn.Sequential(
            nn.Linear(320, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU()
        )
        
        self.actor_mean = nn.Linear(128, 9)
        self.actor_log_std = nn.Parameter(torch.zeros(9))
        self.critic = nn.Linear(128, 1)
    
    def forward(self, silhouettes: torch.Tensor, obb_prev: torch.Tensor = None):
        if silhouettes.dim() == 3:
            silhouettes = silhouettes.unsqueeze(0)
        
        x = self.conv(silhouettes)
        x = x.view(x.size(0), -1)
        sil_feat = self.sil_fc(x)
        
        if obb_prev is None:
            obb_prev = torch.zeros(silhouettes.size(0), 9, device=silhouettes.device)
        obb_feat = self.obb_encoder(obb_prev)
        
        combined = torch.cat([sil_feat, obb_feat], dim=-1)
        features = self.backbone(combined)
        
        return self.actor_mean(features), self.critic(features)


class N2PolicyOptimized(nn.Module):
    """N2 Policy for voxel sculpting."""
    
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
        obb_params = obs['obb_params']
        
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
        
        value = self.critic(features)
        
        return logits, value


# =============================================================================
# VISUAL HULL COMPUTATION (Pure geometry - no GT)
# =============================================================================

VIEW_CONFIG = {
    'front':  {'project_axis': 2, 'flip_h': False, 'flip_v': False},
    'back':   {'project_axis': 2, 'flip_h': True, 'flip_v': False},
    'left':   {'project_axis': 0, 'flip_h': False, 'flip_v': False},
    'right':  {'project_axis': 0, 'flip_h': True, 'flip_v': False},
    'top':    {'project_axis': 1, 'flip_h': False, 'flip_v': False},
    'bottom': {'project_axis': 1, 'flip_h': False, 'flip_v': True}
}
VIEW_ORDER = ['front', 'back', 'left', 'right', 'top', 'bottom']


def compute_visual_hull(silhouettes: torch.Tensor, resolution: int = 32) -> torch.Tensor:
    """
    Compute Visual Hull from 6 orthographic silhouettes.
    
    This is pure geometric computation - NO ground truth involved.
    """
    device = silhouettes.device
    visual_hull = torch.ones(resolution, resolution, resolution, device=device)
    
    for v, view_name in enumerate(VIEW_ORDER):
        config = VIEW_CONFIG[view_name]
        project_axis = config['project_axis']
        flip_h = config['flip_h']
        flip_v = config['flip_v']
        
        sil = silhouettes[v]
        
        if flip_h:
            sil = torch.flip(sil, dims=[1])
        if flip_v:
            sil = torch.flip(sil, dims=[0])
        
        if sil.shape[0] != resolution or sil.shape[1] != resolution:
            sil = F.interpolate(
                sil.unsqueeze(0).unsqueeze(0),
                size=(resolution, resolution),
                mode='nearest'
            ).squeeze(0).squeeze(0)
        
        # Back-project silhouette
        if project_axis == 0:
            projection = sil.unsqueeze(0).expand(resolution, -1, -1)
        elif project_axis == 1:
            projection = sil.unsqueeze(1).expand(-1, resolution, -1)
        else:
            projection = sil.unsqueeze(2).expand(-1, -1, resolution)
        
        visual_hull = visual_hull * (projection > 0.5).float()
    
    return visual_hull


# =============================================================================
# INFERENCE PIPELINE (No GT access)
# =============================================================================

class InferencePipeline:
    """
    Complete inference pipeline from silhouettes to 3D model.
    
    CONSTRAINT: This class NEVER uses ground truth voxels for any decision.
    GT is only used (if available) for post-hoc evaluation.
    """
    
    def __init__(
        self, 
        n1_checkpoint: str,
        n2_checkpoint: str,
        device: str = 'cpu',
        resolution: int = 32,
        max_n2_steps: int = 100,
        actions_per_step: int = 8
    ):
        self.device = device
        self.resolution = resolution
        self.max_n2_steps = max_n2_steps
        self.actions_per_step = actions_per_step
        
        # Load N1 (frozen)
        self.n1_model = N1Policy().to(device)
        n1_ckpt = torch.load(n1_checkpoint, map_location=device, weights_only=False)
        if 'policy_state_dict' in n1_ckpt:
            self.n1_model.load_state_dict(n1_ckpt['policy_state_dict'])
        self.n1_model.eval()
        
        # Load N2 (frozen)
        self.n2_model = N2PolicyOptimized(max_valid=5000).to(device)
        n2_ckpt = torch.load(n2_checkpoint, map_location=device, weights_only=False)
        if 'policy_state_dict' in n2_ckpt:
            self.n2_model.load_state_dict(n2_ckpt['policy_state_dict'])
        self.n2_model.eval()
        
        print(f"[PIPELINE] Loaded N1 from: {n1_checkpoint}")
        print(f"[PIPELINE] Loaded N2 from: {n2_checkpoint}")
    
    def load_silhouettes(self, input_dir: Path) -> np.ndarray:
        """Load 6 silhouette images from directory."""
        silhouettes = np.zeros((6, 64, 64), dtype=np.float32)
        
        for i, name in enumerate(VIEW_ORDER):
            # Try multiple naming conventions
            for pattern in [f'{name}.png', f'silhouette_{i}.png', f'{i}.png']:
                path = input_dir / pattern
                if path.exists():
                    img = Image.open(path).convert('L').resize((64, 64))
                    silhouettes[i] = np.array(img) / 255.0
                    break
        
        return silhouettes
    
    def run_n1(self, silhouettes: np.ndarray) -> Dict:
        """
        Run N1 to predict OBB.
        
        NO GT access - works purely from silhouettes.
        """
        sil_t = torch.from_numpy(silhouettes).float().unsqueeze(0).to(self.device)
        
        # Initialize OBB at center with moderate size
        obb = np.array([0.5, 0.5, 0.5, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0], dtype=np.float32)
        action_scales = np.array([0.05, 0.05, 0.05, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02])
        
        with torch.no_grad():
            for _ in range(50):  # N1 refinement steps
                obb_t = torch.from_numpy(obb).float().unsqueeze(0).to(self.device)
                action, _ = self.n1_model(sil_t, obb_t)
                delta = action.squeeze().cpu().numpy() * action_scales
                obb[:3] = np.clip(obb[:3] + delta[:3], 0.05, 0.95)
                obb[3:6] = np.clip(obb[3:6] + delta[3:6], 0.05, 0.5)
                obb[6:9] = np.clip(obb[6:9] + delta[6:9], -np.pi/4, np.pi/4)
        
        return {
            'center': obb[:3],
            'extents': obb[3:6],
            'rotation': obb[6:9]
        }
    
    def run_n2(
        self, 
        silhouettes: np.ndarray, 
        visual_hull: np.ndarray,
        obb: Dict
    ) -> np.ndarray:
        """
        Run N2 to sculpt the Visual Hull.
        
        CRITICAL: NO GT access. The policy makes decisions purely from:
        - Current voxel state
        - Boundary mask (computed from current state)
        - Surface distance (computed from current state)
        - Silhouettes (2D input)
        - OBB parameters
        """
        from scipy.ndimage import distance_transform_edt
        
        current_state = visual_hull.copy()
        sil_t = torch.from_numpy(silhouettes).float().to(self.device)
        obb_params = np.concatenate([obb['center'], obb['extents'], obb['rotation']])
        
        for step in range(self.max_n2_steps):
            # Compute boundary (HONEST - no GT filtering)
            filled = current_state > 0.5
            eroded = binary_erosion(filled)
            boundary_mask = (filled & ~eroded).astype(np.float32)
            
            # Get valid action indices
            valid_indices = np.where(boundary_mask.flatten() > 0.5)[0]
            n_valid = len(valid_indices)
            
            if n_valid == 0:
                break  # No more boundary voxels to carve
            
            # Compute surface distance
            if np.any(filled):
                surface_dist = distance_transform_edt(filled).astype(np.float32)
                surface_dist = surface_dist / (surface_dist.max() + 1e-6)
            else:
                surface_dist = np.zeros_like(current_state)
            
            # Build observation (3 channels)
            voxels_3ch = np.stack([current_state, boundary_mask, surface_dist], axis=0)
            
            obs_t = {
                'voxels': torch.from_numpy(voxels_3ch).float().unsqueeze(0).to(self.device),
                'silhouettes': sil_t.unsqueeze(0),
                'obb_params': torch.from_numpy(obb_params).float().unsqueeze(0).to(self.device)
            }
            
            # Get action from policy
            with torch.no_grad():
                logits, _ = self.n2_model(obs_t, n_valid)
                probs = F.softmax(logits[:, :n_valid], dim=-1).squeeze(0)
                
                n_actions = min(self.actions_per_step, n_valid)
                actions = torch.multinomial(probs, n_actions, replacement=False)
            
            # Execute carving
            for action_idx in actions.cpu().numpy():
                if action_idx < len(valid_indices):
                    flat_idx = valid_indices[action_idx]
                    pos = np.unravel_index(flat_idx, current_state.shape)
                    current_state[pos[0], pos[1], pos[2]] = 0.0
        
        return current_state
    
    def reconstruct(self, input_dir: Path) -> Dict:
        """
        Full reconstruction pipeline.
        
        Returns dict with:
            - 'silhouettes': Input silhouettes
            - 'visual_hull': Initial Visual Hull
            - 'obb': Predicted OBB
            - 'reconstruction': Final sculpted result
            - 'timings': Stage timings
        """
        timings = {}
        
        # Load silhouettes
        t0 = time.time()
        silhouettes = self.load_silhouettes(input_dir)
        timings['load'] = time.time() - t0
        
        # Run N1
        t0 = time.time()
        obb = self.run_n1(silhouettes)
        timings['n1'] = time.time() - t0
        
        # Compute Visual Hull
        t0 = time.time()
        sil_t = torch.from_numpy(silhouettes).float().to(self.device)
        vh = compute_visual_hull(sil_t, resolution=self.resolution)
        visual_hull = vh.cpu().numpy()
        timings['vh'] = time.time() - t0
        
        # Run N2
        t0 = time.time()
        reconstruction = self.run_n2(silhouettes, visual_hull, obb)
        timings['n2'] = time.time() - t0
        
        timings['total'] = sum(timings.values())
        
        return {
            'silhouettes': silhouettes,
            'visual_hull': visual_hull,
            'obb': obb,
            'reconstruction': reconstruction,
            'timings': timings
        }


# =============================================================================
# STL EXPORT (Optional)
# =============================================================================

def export_to_stl(voxels: np.ndarray, output_path: str, threshold: float = 0.5):
    """Export voxel grid to STL mesh file."""
    try:
        import trimesh
        from skimage import measure
        
        binary = voxels > threshold
        if not np.any(binary):
            print("[WARN] No voxels to export!")
            return False
        
        # Pad to avoid edge artifacts
        padded = np.pad(binary, 1, mode='constant', constant_values=0)
        
        # Marching cubes
        verts, faces, _, _ = measure.marching_cubes(padded.astype(float), level=0.5)
        
        # Remove padding offset
        verts -= 1
        
        # Create mesh
        mesh = trimesh.Trimesh(vertices=verts, faces=faces)
        mesh.export(output_path)
        print(f"[EXPORT] Saved STL to: {output_path}")
        return True
        
    except ImportError:
        print("[WARN] trimesh/scikit-image not installed. Skipping STL export.")
        return False


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='TAWRA Inference Demo')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Directory with 6 silhouette images')
    parser.add_argument('--n1_checkpoint', type=str, default='models/deployment/n1_best.pt',
                        help='Path to N1 checkpoint')
    parser.add_argument('--n2_checkpoint', type=str, default='models/deployment/n2_best.pt',
                        help='Path to N2 checkpoint')
    parser.add_argument('--output_dir', type=str, default='outputs/inference',
                        help='Output directory')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device (cpu or cuda)')
    parser.add_argument('--export_stl', action='store_true',
                        help='Export result as STL mesh')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("TAWRA INFERENCE DEMO")
    print("=" * 70)
    print()
    print("CONSTRAINT: This script uses NO ground truth data.")
    print("            Reconstruction is purely from 2D silhouettes.")
    print()
    print(f"Input: {args.input_dir}")
    print(f"N1: {args.n1_checkpoint}")
    print(f"N2: {args.n2_checkpoint}")
    print(f"Device: {args.device}")
    print("=" * 70)
    
    # Setup
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not input_dir.exists():
        print(f"[ERROR] Input directory not found: {input_dir}")
        return
    
    # Create pipeline
    pipeline = InferencePipeline(
        n1_checkpoint=args.n1_checkpoint,
        n2_checkpoint=args.n2_checkpoint,
        device=args.device
    )
    
    # Run reconstruction
    print("\n[RUNNING] Reconstruction pipeline...")
    result = pipeline.reconstruct(input_dir)
    
    # Print timings
    print("\n[TIMINGS]")
    for stage, t in result['timings'].items():
        print(f"  {stage}: {t*1000:.1f}ms")
    
    # Save results
    np.save(output_dir / 'reconstruction.npy', result['reconstruction'])
    np.save(output_dir / 'visual_hull.npy', result['visual_hull'])
    
    # Save visualization
    try:
        from src.utils.visualization import visualiser_voxels, visualiser_voxels_comparison
        
        visualiser_voxels(
            result['reconstruction'],
            titre="TAWRA Reconstruction",
            save_path=str(output_dir / 'reconstruction_3d.png')
        )
        
        visualiser_voxels_comparison(
            result['visual_hull'],
            result['reconstruction'],
            titre1="Visual Hull (Input)",
            titre2="TAWRA Output",
            save_path=str(output_dir / 'comparison.png')
        )
        print(f"\n[VIZ] Saved visualizations to {output_dir}")
    except Exception as e:
        print(f"[WARN] Visualization failed: {e}")
    
    # Export STL
    if args.export_stl:
        export_to_stl(result['reconstruction'], str(output_dir / 'reconstruction.stl'))
    
    # Save metadata
    metadata = {
        'input_dir': str(input_dir),
        'obb': {k: v.tolist() for k, v in result['obb'].items()},
        'timings': result['timings'],
        'vh_voxels': int((result['visual_hull'] > 0.5).sum()),
        'final_voxels': int((result['reconstruction'] > 0.5).sum()),
        'compression_ratio': float((result['visual_hull'] > 0.5).sum() / max((result['reconstruction'] > 0.5).sum(), 1))
    }
    
    with open(output_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("\n" + "=" * 70)
    print("INFERENCE COMPLETE")
    print("=" * 70)
    print(f"Visual Hull voxels: {metadata['vh_voxels']}")
    print(f"Final voxels: {metadata['final_voxels']}")
    print(f"Compression ratio: {metadata['compression_ratio']:.2f}x")
    print(f"Total time: {result['timings']['total']*1000:.1f}ms")
    print(f"Output saved to: {output_dir}")
    print("=" * 70)


if __name__ == '__main__':
    main()
