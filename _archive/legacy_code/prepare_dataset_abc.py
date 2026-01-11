"""
TAWRA ABC Dataset Preparation - Ultra-Optimized Pipeline
=========================================================

Fast, parallel processing of ABC dataset for N1 (Visual Hull) and N2 (Sculpting) training.

Features:
- Continues from where it left off (skip already processed)
- Multiprocessing for maximum CPU utilization
- Generates 6 exterior orthographic views + 3 interior slices
- Voxelization for ground truth

Author: TAWRA Team
Date: December 2025
"""

import os
import sys
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import multiprocessing as mp
from functools import partial
import traceback
import json
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    # Source: Extracted ABC dataset
    SOURCE_DIR = Path("D:/telechargement/retrieve_extracted")
    
    # Alternative source
    ALT_SOURCE_DIR = Path("D:/ABC_extracted")
    
    # Output directory
    OUTPUT_DIR = Path("D:/TAWRA_Dataset_V2")
    
    # Processing settings
    IMAGE_RESOLUTION = 128  # Fast rendering
    VOXEL_RESOLUTION = 64   # For ground truth
    
    # Target count
    TARGET_COUNT = 5000
    
    # File size limit (skip files larger than this, in MB)
    MAX_FILE_SIZE_MB = 10.0  # Skip files > 10 MB for faster processing
    
    # Multiprocessing
    NUM_WORKERS = max(1, mp.cpu_count() - 2)  # Leave 2 cores free
    
    # View definitions
    VIEW_CAMERAS = {
        'front':  (np.array([0, 0, 1]),  np.array([0, 1, 0])),
        'back':   (np.array([0, 0, -1]), np.array([0, 1, 0])),
        'right':  (np.array([1, 0, 0]),  np.array([0, 1, 0])),
        'left':   (np.array([-1, 0, 0]), np.array([0, 1, 0])),
        'top':    (np.array([0, 1, 0]),  np.array([0, 0, -1])),
        'bottom': (np.array([0, -1, 0]), np.array([0, 0, 1])),
    }
    
    SLICE_PLANES = {
        'slice_yz': np.array([1, 0, 0]),  # X=0 plane
        'slice_xz': np.array([0, 1, 0]),  # Y=0 plane  
        'slice_xy': np.array([0, 0, 1]),  # Z=0 plane
    }


# ============================================================================
# LAZY IMPORTS (for multiprocessing compatibility)
# ============================================================================

_trimesh = None
_Image = None
_ImageDraw = None

def get_trimesh():
    global _trimesh
    if _trimesh is None:
        import trimesh
        _trimesh = trimesh
    return _trimesh

def get_pil():
    global _Image, _ImageDraw
    if _Image is None:
        from PIL import Image, ImageDraw
        _Image = Image
        _ImageDraw = ImageDraw
    return _Image, _ImageDraw


# ============================================================================
# MESH PROCESSING
# ============================================================================

def load_and_normalize_mesh(mesh_path: Path):
    """Load mesh and normalize to unit cube centered at origin."""
    trimesh = get_trimesh()
    
    try:
        mesh = trimesh.load(mesh_path, force='mesh')
        
        # Handle scene
        if isinstance(mesh, trimesh.Scene):
            meshes = [g for g in mesh.geometry.values() 
                     if isinstance(g, trimesh.Trimesh)]
            if not meshes:
                return None
            mesh = trimesh.util.concatenate(meshes)
        
        if not isinstance(mesh, trimesh.Trimesh):
            return None
        
        if len(mesh.vertices) < 4 or len(mesh.faces) < 4:
            return None
        
        # Center at origin
        mesh.vertices -= mesh.centroid
        
        # Scale to unit cube
        extent = mesh.bounds[1] - mesh.bounds[0]
        max_extent = max(extent)
        if max_extent > 0:
            mesh.vertices *= 0.9 / max_extent  # 0.9 for margin
        
        return mesh
        
    except Exception:
        return None


def render_silhouette_fast(mesh, camera_dir: np.ndarray, up_vec: np.ndarray, 
                           resolution: int = 128) -> np.ndarray:
    """Fast orthographic silhouette rendering using ray casting."""
    trimesh = get_trimesh()
    
    # Camera basis
    cam_dir = camera_dir / np.linalg.norm(camera_dir)
    up = up_vec / np.linalg.norm(up_vec)
    right = np.cross(cam_dir, up)
    right = right / np.linalg.norm(right)
    up = np.cross(right, cam_dir)
    
    # Ray grid
    extent = 0.6
    t = np.linspace(-extent, extent, resolution)
    grid_x, grid_y = np.meshgrid(t, t)
    
    n_rays = resolution * resolution
    ray_distance = 1.5
    
    # Ray origins
    ray_origins = (
        cam_dir * ray_distance +
        right[np.newaxis, :] * grid_x.flatten()[:, np.newaxis] +
        up[np.newaxis, :] * grid_y.flatten()[:, np.newaxis]
    )
    
    # Ray directions
    ray_dirs = np.tile(-cam_dir, (n_rays, 1))
    
    try:
        # Cast rays
        hits = mesh.ray.intersects_any(ray_origins, ray_dirs)
        silhouette = hits.reshape(resolution, resolution).astype(np.uint8) * 255
        # Flip vertically for correct orientation
        silhouette = np.flipud(silhouette)
        return silhouette
    except:
        return np.zeros((resolution, resolution), dtype=np.uint8)


def generate_slice(mesh, plane_normal: np.ndarray, resolution: int = 128) -> np.ndarray:
    """Generate cross-section slice image."""
    trimesh = get_trimesh()
    Image, ImageDraw = get_pil()
    
    try:
        # Section the mesh
        section = mesh.section(plane_origin=[0, 0, 0], plane_normal=plane_normal)
        
        if section is None:
            return np.zeros((resolution, resolution), dtype=np.uint8)
        
        # Convert to 2D
        path_2d, transform = section.to_planar()
        
        if path_2d is None or len(path_2d.entities) == 0:
            return np.zeros((resolution, resolution), dtype=np.uint8)
        
        # Create image
        img = Image.new('L', (resolution, resolution), 0)
        draw = ImageDraw.Draw(img)
        
        # Scale vertices to image coords
        verts = path_2d.vertices
        if len(verts) == 0:
            return np.zeros((resolution, resolution), dtype=np.uint8)
        
        # Map from [-0.5, 0.5] to [margin, resolution-margin]
        margin = resolution * 0.1
        scale = (resolution - 2 * margin)
        
        img_verts = verts * scale + resolution / 2
        
        # Draw filled polygons
        for entity in path_2d.entities:
            if hasattr(entity, 'points') and len(entity.points) >= 3:
                pts = img_verts[entity.points]
                pts[:, 1] = resolution - pts[:, 1]  # Flip Y
                coords = [tuple(p) for p in pts]
                try:
                    draw.polygon(coords, fill=255)
                except:
                    pass
        
        return np.array(img)
        
    except:
        return np.zeros((resolution, resolution), dtype=np.uint8)


def voxelize_mesh(mesh, resolution: int = 64) -> np.ndarray:
    """Convert mesh to voxel grid."""
    try:
        pitch = 1.0 / resolution
        voxels = mesh.voxelized(pitch=pitch)
        matrix = voxels.matrix.astype(np.float32)
        
        # Ensure correct size
        result = np.zeros((resolution, resolution, resolution), dtype=np.float32)
        
        # Center the voxelization
        for i in range(3):
            if matrix.shape[i] > resolution:
                start = (matrix.shape[i] - resolution) // 2
                if i == 0: matrix = matrix[start:start+resolution, :, :]
                elif i == 1: matrix = matrix[:, start:start+resolution, :]
                else: matrix = matrix[:, :, start:start+resolution]
        
        s = [min(matrix.shape[i], resolution) for i in range(3)]
        o = [(resolution - s[i]) // 2 for i in range(3)]
        
        result[o[0]:o[0]+s[0], o[1]:o[1]+s[1], o[2]:o[2]+s[2]] = \
            matrix[:s[0], :s[1], :s[2]]
        
        return result
        
    except:
        return np.zeros((resolution, resolution, resolution), dtype=np.float32)


# ============================================================================
# SINGLE ASSET PROCESSING
# ============================================================================

def process_single_asset(args: Tuple[int, Path, Path, int, int]) -> Dict:
    """Process a single mesh file. Designed for multiprocessing."""
    idx, mesh_path, output_dir, img_res, vox_res = args
    
    result = {
        'idx': idx,
        'mesh': str(mesh_path.name),
        'success': False,
        'error': None
    }
    
    try:
        # Load mesh
        mesh = load_and_normalize_mesh(mesh_path)
        if mesh is None:
            result['error'] = 'Failed to load mesh'
            return result
        
        # Create output directory
        asset_id = f"{idx:06d}_{mesh_path.stem}"
        asset_dir = output_dir / asset_id
        asset_dir.mkdir(parents=True, exist_ok=True)
        
        Image, _ = get_pil()
        
        # Voxelize FIRST (we'll generate silhouettes from voxels)
        voxels = voxelize_mesh(mesh, vox_res)
        
        # Check if voxels are valid
        if voxels.sum() == 0:
            result['error'] = 'Empty voxels'
            return result
        
        # Generate silhouettes FROM VOXELS (guaranteed alignment!)
        sil_dir = asset_dir / 'silhouettes'
        sil_dir.mkdir(exist_ok=True)
        
        # View projections: (axis, flip_h, flip_v)
        view_projections = {
            'front':  (2, False, False),
            'back':   (2, True, False),
            'left':   (0, False, False),
            'right':  (0, True, False),
            'top':    (1, False, False),
            'bottom': (1, False, True),
        }
        
        silhouettes = {}
        for view_name, (axis, flip_h, flip_v) in view_projections.items():
            proj = voxels.max(axis=axis)
            if flip_h:
                proj = np.flip(proj, axis=1)
            if flip_v:
                proj = np.flip(proj, axis=0)
            sil = (proj > 0.5).astype(np.uint8) * 255
            
            # Resize to img_res
            sil_img = Image.fromarray(sil, mode='L').resize((img_res, img_res), Image.NEAREST)
            silhouettes[view_name] = np.array(sil_img)
            sil_img.save(sil_dir / f'{view_name}.png')
        
        # Generate interior slices
        slice_dir = asset_dir / 'slices'
        slice_dir.mkdir(exist_ok=True)
        
        slices = {}
        for slice_name, plane_normal in Config.SLICE_PLANES.items():
            slice_img = generate_slice(mesh, plane_normal, img_res)
            slices[slice_name] = slice_img
            Image.fromarray(slice_img).save(slice_dir / f'{slice_name}.png')
        
        # Save RL data (compatible with existing N2 loader)
        np.savez_compressed(
            asset_dir / 'rl_data.npz',
            voxel_grid=voxels,
            source_mesh=str(mesh_path.name)
        )
        
        # Compute stats
        unique_views = len(set(s.tobytes() for s in silhouettes.values()))
        voxel_occupancy = float(voxels.mean())
        
        result['success'] = True
        result['unique_views'] = unique_views
        result['voxel_occupancy'] = voxel_occupancy
        result['asset_id'] = asset_id
        
        return result
        
    except Exception as e:
        result['error'] = str(e)
        return result


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def find_obj_files(source_dir: Path, max_size_mb: float = None) -> List[Path]:
    """Find all .obj files in source directory, filtered by size."""
    all_files = sorted(source_dir.rglob('*.obj'))
    
    if max_size_mb is None:
        return all_files
    
    # Filter by size
    max_bytes = max_size_mb * 1024 * 1024
    filtered = [f for f in all_files if f.stat().st_size <= max_bytes]
    
    print(f"  Filtered {len(all_files) - len(filtered)} files larger than {max_size_mb} MB")
    
    return filtered


def get_already_processed(output_dir: Path) -> set:
    """Get set of already processed mesh names."""
    processed = set()
    if output_dir.exists():
        for asset_dir in output_dir.iterdir():
            if asset_dir.is_dir() and (asset_dir / 'rl_data.npz').exists():
                # Extract original mesh name from asset_id
                parts = asset_dir.name.split('_', 1)
                if len(parts) == 2:
                    processed.add(parts[1])
    return processed


def run_pipeline(
    source_dir: Path,
    output_dir: Path,
    target_count: int = 5000,
    num_workers: int = None,
    img_res: int = 128,
    vox_res: int = 64
):
    """Run the full dataset preparation pipeline."""
    
    print("=" * 70)
    print("TAWRA ABC DATASET PREPARATION PIPELINE")
    print("=" * 70)
    print()
    
    # Find source files (filtered by size)
    print(f"Source: {source_dir}")
    obj_files = find_obj_files(source_dir, max_size_mb=Config.MAX_FILE_SIZE_MB)
    print(f"Found {len(obj_files)} .obj files (after size filter)")
    
    # Get already processed
    print(f"Output: {output_dir}")
    already_processed = get_already_processed(output_dir)
    print(f"Already processed: {len(already_processed)} assets")
    
    # Filter out already processed
    remaining = [f for f in obj_files if f.stem not in already_processed]
    print(f"Remaining to process: {len(remaining)}")
    
    # Limit to target count
    needed = target_count - len(already_processed)
    if needed <= 0:
        print(f"\n✓ Target of {target_count} already reached!")
        return
    
    to_process = remaining[:needed]
    print(f"Will process: {len(to_process)} assets")
    print()
    
    # Prepare arguments
    output_dir.mkdir(parents=True, exist_ok=True)
    start_idx = len(already_processed)
    
    args_list = [
        (start_idx + i, mesh_path, output_dir, img_res, vox_res)
        for i, mesh_path in enumerate(to_process)
    ]
    
    # Process with multiprocessing
    if num_workers is None:
        num_workers = Config.NUM_WORKERS
    
    print(f"Processing with {num_workers} workers...")
    print()
    
    success_count = 0
    fail_count = 0
    total_unique_views = 0
    
    try:
        from tqdm import tqdm
        use_tqdm = True
    except ImportError:
        use_tqdm = False
        print("(Install tqdm for progress bar: pip install tqdm)")
    
    if num_workers > 1:
        # Multiprocessing
        with mp.Pool(num_workers) as pool:
            if use_tqdm:
                results = list(tqdm(
                    pool.imap(process_single_asset, args_list),
                    total=len(args_list),
                    desc="Processing"
                ))
            else:
                results = []
                for i, result in enumerate(pool.imap(process_single_asset, args_list)):
                    results.append(result)
                    if (i + 1) % 100 == 0:
                        print(f"  Processed {i + 1}/{len(args_list)}...")
    else:
        # Single process (for debugging)
        results = []
        iterator = tqdm(args_list, desc="Processing") if use_tqdm else args_list
        for args in iterator:
            results.append(process_single_asset(args))
    
    # Summarize results
    for r in results:
        if r['success']:
            success_count += 1
            total_unique_views += r.get('unique_views', 0)
        else:
            fail_count += 1
    
    print()
    print("=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"Processed: {len(results)}")
    print(f"Success: {success_count}")
    print(f"Failed: {fail_count}")
    print(f"Total assets: {len(already_processed) + success_count}")
    
    if success_count > 0:
        avg_unique = total_unique_views / success_count
        print(f"Avg unique views: {avg_unique:.1f}/6")
    
    # Save processing report
    report = {
        'source_dir': str(source_dir),
        'output_dir': str(output_dir),
        'total_processed': len(already_processed) + success_count,
        'new_processed': success_count,
        'failed': fail_count
    }
    with open(output_dir / 'processing_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\nReport saved: {output_dir / 'processing_report.json'}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="TAWRA ABC Dataset Preparation")
    parser.add_argument('--source', type=str, default=None,
                       help='Source directory with .obj files')
    parser.add_argument('--output', type=str, default='D:/TAWRA_Dataset_V2',
                       help='Output directory')
    parser.add_argument('--target', type=int, default=5000,
                       help='Target number of assets')
    parser.add_argument('--workers', type=int, default=None,
                       help='Number of worker processes')
    parser.add_argument('--img_res', type=int, default=128,
                       help='Image resolution')
    parser.add_argument('--vox_res', type=int, default=64,
                       help='Voxel resolution')
    
    args = parser.parse_args()
    
    # Find source directory
    if args.source:
        source_dir = Path(args.source)
    elif Config.SOURCE_DIR.exists():
        source_dir = Config.SOURCE_DIR
    elif Config.ALT_SOURCE_DIR.exists():
        source_dir = Config.ALT_SOURCE_DIR
    else:
        print("ERROR: No source directory found!")
        print(f"  Tried: {Config.SOURCE_DIR}")
        print(f"  Tried: {Config.ALT_SOURCE_DIR}")
        sys.exit(1)
    
    run_pipeline(
        source_dir=source_dir,
        output_dir=Path(args.output),
        target_count=args.target,
        num_workers=args.workers,
        img_res=args.img_res,
        vox_res=args.vox_res
    )


if __name__ == "__main__":
    # Required for Windows multiprocessing
    mp.freeze_support()
    main()
