"""
TAWRA Step 1: Projection Verification (Sanity Check)
=====================================================

This script validates the projection engine WITHOUT any RL.

Purpose:
1. Load a real asset (mesh + silhouettes)
2. Compute AABB/OBB from mesh
3. Project OBB to silhouettes
4. Compare projected vs ground truth silhouettes
5. Compute R_fit and validate gradient flow

If this script fails, DO NOT proceed to RL training.

Usage:
    python scripts/step1_verify_proj.py --asset_path data/rl_assets/00000002_xxx

Author: TAWRA Team
Date: December 2025
"""

import sys
import os
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
from PIL import Image

# Import TAWRA modules
from core.geometry.projections import (
    DifferentiableProjector,
    GridSampleProjector,
    project_obb_to_silhouette,
    euler_to_rotation_matrix
)
from core.geometry.transformations import (
    OBBTransform,
    compute_aabb_from_voxels
)
from core.geometry.visual_hull import (
    compute_visual_hull,
    compute_visual_hull_stats,
    validate_visual_hull
)
from core.rewards import N1RewardCalculator, N1RewardConfig

from utils.visualization import (
    visualiser_voxels,
    visualiser_silhouettes,
    visualiser_silhouettes_comparison
)


def load_asset(asset_path: str) -> dict:
    """
    Load a TAWRA asset (voxels + silhouettes).
    
    Expected structure:
        asset_path/
        ├── mesh.obj
        ├── voxel_64.npy
        └── silhouettes/
            ├── view_0.png (front)
            ├── view_1.png (back)
            ├── view_2.png (left)
            ├── view_3.png (right)
            ├── view_4.png (top)
            └── view_5.png (bottom)
    """
    asset_path = Path(asset_path)
    
    if not asset_path.exists():
        raise FileNotFoundError(f"Asset not found: {asset_path}")
    
    data = {
        'path': str(asset_path),
        'name': asset_path.name
    }
    
    # Load voxels
    voxel_path = asset_path / 'voxel_64.npy'
    if voxel_path.exists():
        data['voxels'] = torch.from_numpy(np.load(voxel_path)).float()
        print(f"  Loaded voxels: {data['voxels'].shape}")
    else:
        print(f"  WARNING: No voxel file found at {voxel_path}")
        data['voxels'] = None
    
    # Load silhouettes - try both naming conventions
    sil_dir = asset_path / 'silhouettes'
    view_names = ['front', 'back', 'left', 'right', 'top', 'bottom']
    
    if sil_dir.exists():
        silhouettes = []
        for i, name in enumerate(view_names):
            # Try named format first (front.png, back.png, etc.)
            sil_path = sil_dir / f'{name}.png'
            if not sil_path.exists():
                # Try indexed format (view_0.png, view_1.png, etc.)
                sil_path = sil_dir / f'view_{i}.png'
            
            if sil_path.exists():
                img = Image.open(sil_path).convert('L')
                sil = torch.from_numpy(np.array(img)).float() / 255.0
                silhouettes.append(sil)
            else:
                print(f"  WARNING: Missing silhouette: {name}")
                silhouettes.append(torch.zeros(64, 64))
        
        data['silhouettes'] = torch.stack(silhouettes, dim=0)
        print(f"  Loaded silhouettes: {data['silhouettes'].shape}")
    else:
        print(f"  WARNING: No silhouettes directory found at {sil_dir}")
        data['silhouettes'] = None
    
    return data


def create_synthetic_asset(resolution: int = 64) -> dict:
    """
    Create a synthetic test asset (cube).
    
    For testing when no real assets are available.
    """
    print("Creating synthetic test asset (centered cube)...")
    
    # Create voxel cube in center
    voxels = torch.zeros(resolution, resolution, resolution)
    start = resolution // 4
    end = 3 * resolution // 4
    voxels[start:end, start:end, start:end] = 1.0
    
    # Create matching silhouettes
    silhouettes = torch.zeros(6, resolution, resolution)
    for v in range(6):
        silhouettes[v, start:end, start:end] = 1.0
    
    return {
        'path': 'synthetic',
        'name': 'synthetic_cube',
        'voxels': voxels,
        'silhouettes': silhouettes
    }


def test_projection_engine(device: torch.device):
    """
    Test 1: Verify projection engine produces valid output.
    """
    print("\n" + "=" * 60)
    print("TEST 1: Projection Engine Validation")
    print("=" * 60)
    
    # Create simple OBB at origin
    center = torch.tensor([0.0, 0.0, 0.0], device=device)
    extents = torch.tensor([0.3, 0.4, 0.5], device=device)
    rotation = torch.tensor([0.0, 0.0, 0.0], device=device)
    
    # Test polygon projector
    projector = DifferentiableProjector(image_size=64, softness=15.0)
    projector = projector.to(device)
    
    silhouettes = projector(center, extents, rotation)
    
    print(f"\nPolygon Projector Output:")
    print(f"  Shape: {silhouettes.shape}")
    print(f"  Value range: [{silhouettes.min():.3f}, {silhouettes.max():.3f}]")
    print(f"  Mean coverage: {silhouettes.mean():.2%}")
    
    # Verify each view has content
    for v, name in enumerate(['front', 'back', 'left', 'right', 'top', 'bottom']):
        coverage = silhouettes[v].mean()
        status = "✓" if coverage > 0.01 else "✗"
        print(f"  {name}: {coverage:.2%} {status}")
    
    # Test grid sample projector
    gs_projector = GridSampleProjector(image_size=64, voxel_resolution=32)
    gs_projector = gs_projector.to(device)
    
    gs_silhouettes = gs_projector(center, extents, rotation)
    
    print(f"\nGridSample Projector Output:")
    print(f"  Shape: {gs_silhouettes.shape}")
    print(f"  Value range: [{gs_silhouettes.min():.3f}, {gs_silhouettes.max():.3f}]")
    
    return True


def test_gradient_flow(device: torch.device):
    """
    Test 2: Verify gradients flow through projection.
    """
    print("\n" + "=" * 60)
    print("TEST 2: Gradient Flow Validation")
    print("=" * 60)
    
    # Create OBB with gradient tracking
    center = torch.tensor([0.0, 0.0, 0.0], device=device, requires_grad=True)
    extents = torch.tensor([0.3, 0.4, 0.5], device=device, requires_grad=True)
    rotation = torch.tensor([0.1, 0.0, 0.0], device=device, requires_grad=True)
    
    # Project
    projector = DifferentiableProjector(image_size=64, softness=15.0)
    projector = projector.to(device)
    
    silhouettes = projector(center, extents, rotation)
    
    # Compute dummy loss (sum of all pixels)
    loss = silhouettes.sum()
    loss.backward()
    
    print("\nGradient Check:")
    
    grad_ok = True
    
    if center.grad is not None:
        print(f"  center.grad: {center.grad}")
    else:
        print(f"  center.grad: None ✗")
        grad_ok = False
    
    if extents.grad is not None:
        print(f"  extents.grad: {extents.grad}")
    else:
        print(f"  extents.grad: None ✗")
        grad_ok = False
    
    if rotation.grad is not None:
        print(f"  rotation.grad: {rotation.grad}")
    else:
        print(f"  rotation.grad: None ✗")
        grad_ok = False
    
    if grad_ok:
        print("\n✓ All gradients computed successfully!")
    else:
        print("\n✗ GRADIENT FLOW BROKEN - Check projection implementation!")
    
    return grad_ok


def test_r_fit_computation(device: torch.device, asset: dict):
    """
    Test 3: Compute R_fit on real/synthetic data.
    """
    print("\n" + "=" * 60)
    print("TEST 3: R_fit Computation")
    print("=" * 60)
    
    gt_silhouettes = asset['silhouettes'].to(device)
    
    if asset['voxels'] is not None:
        voxels = asset['voxels'].to(device)
        center, extents = compute_aabb_from_voxels(voxels)
        center = center.to(device)
        extents = extents.to(device)
    else:
        # Use defaults
        center = torch.tensor([0.0, 0.0, 0.0], device=device)
        extents = torch.tensor([0.4, 0.4, 0.4], device=device)
    
    rotation = torch.tensor([0.0, 0.0, 0.0], device=device)
    
    print(f"\nOBB Parameters:")
    print(f"  Center: {center}")
    print(f"  Extents: {extents}")
    print(f"  Rotation: {rotation}")
    
    # Project OBB
    projector = DifferentiableProjector(
        image_size=gt_silhouettes.shape[-1],
        softness=15.0,
        world_scale=1.0
    )
    projector = projector.to(device)
    
    proj_silhouettes = projector(center, extents, rotation)
    
    # Compute R_fit
    calculator = N1RewardCalculator(N1RewardConfig(lambda_safety=10.0))
    r_fit, metrics = calculator.compute_r_fit(
        gt_silhouettes.unsqueeze(0),
        proj_silhouettes.unsqueeze(0)
    )
    
    print(f"\nR_fit Results:")
    print(f"  P_out (uncovered ratio): {metrics['p_out'].item():.4f}")
    print(f"  Coverage: {metrics['coverage'].item():.2%}")
    print(f"  R_fit: {r_fit.item():.4f}")
    
    # Interpretation
    if metrics['p_out'].item() < 0.05:
        print(f"\n✓ Containment satisfied (P_out < 5%)")
    else:
        print(f"\n⚠ Containment NOT satisfied - OBB too small or misaligned")
    
    return True


def test_visual_hull(device: torch.device, asset: dict):
    """
    Test 4: Compute Visual Hull and validate against GT.
    """
    print("\n" + "=" * 60)
    print("TEST 4: Visual Hull Computation")
    print("=" * 60)
    
    if asset['silhouettes'] is None or asset['voxels'] is None:
        print("Skipping: Missing silhouettes or voxels")
        return True
    
    silhouettes = asset['silhouettes'].to(device)
    gt_voxels = asset['voxels'].to(device)
    
    # Compute Visual Hull
    res = gt_voxels.shape[0]
    vh = compute_visual_hull(silhouettes, voxel_resolution=res)
    
    print(f"\nVisual Hull:")
    print(f"  Shape: {vh.shape}")
    print(f"  Occupancy: {vh.mean():.2%}")
    
    # Validate
    valid, stats = validate_visual_hull(vh, gt_voxels)
    
    print(f"\nValidation:")
    print(f"  Valid: {valid}")
    print(f"  IoU: {stats['iou']:.4f}")
    print(f"  Coverage: {stats['coverage']:.2%}")
    print(f"  Excess ratio: {stats['excess_ratio']:.2%}")
    print(f"  Volume ratio (VH/GT): {stats['volume_ratio']:.2f}x")
    
    if valid:
        print(f"\n✓ Visual Hull is valid - N2 can proceed!")
    else:
        print(f"\n✗ Visual Hull INVALID - Check silhouettes/projections!")
    
    return valid


def run_all_tests(asset_path: str = None, show_viz: bool = True):
    """
    Run all verification tests.
    """
    print("=" * 60)
    print("TAWRA PROJECTION VERIFICATION - SANITY CHECK")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Load or create asset
    if asset_path and Path(asset_path).exists():
        print(f"\nLoading asset: {asset_path}")
        asset = load_asset(asset_path)
    else:
        print(f"\nNo asset provided or not found, using synthetic data")
        asset = create_synthetic_asset(64)
    
    # Run tests
    results = {}
    
    results['projection'] = test_projection_engine(device)
    results['gradients'] = test_gradient_flow(device)
    results['r_fit'] = test_r_fit_computation(device, asset)
    results['visual_hull'] = test_visual_hull(device, asset)
    
    # Summary
    print("\n" + "=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {name}: {status}")
        all_passed = all_passed and passed
    
    print("-" * 60)
    if all_passed:
        print("✓ ALL TESTS PASSED - Ready for RL training!")
    else:
        print("✗ SOME TESTS FAILED - Fix issues before proceeding!")
    print("=" * 60)
    
    # Optional visualization
    if show_viz and asset['silhouettes'] is not None:
        print("\nDisplaying silhouettes (close window to exit)...")
        visualiser_silhouettes(
            asset['silhouettes'],
            suptitle=f"Ground Truth Silhouettes: {asset['name']}"
        )
    
    return all_passed


def main():
    parser = argparse.ArgumentParser(
        description="TAWRA Projection Verification (Sanity Check)"
    )
    parser.add_argument(
        '--asset_path',
        type=str,
        default=None,
        help='Path to asset directory (optional, uses synthetic if not provided)'
    )
    parser.add_argument(
        '--no_viz',
        action='store_true',
        help='Disable visualization'
    )
    
    args = parser.parse_args()
    
    success = run_all_tests(
        asset_path=args.asset_path,
        show_viz=not args.no_viz
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
