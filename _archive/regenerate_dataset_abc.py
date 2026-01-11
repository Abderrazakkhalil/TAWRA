"""
TAWRA ABC Dataset Regeneration Pipeline
========================================

A robust, high-performance pipeline for regenerating the TAWRA training dataset
from the ABC Dataset (10,000+ industrial CAD objects).

Features:
- Automatic archive extraction (7z, zip)
- Mesh normalization (centering, unit cube scaling, axis correction)
- 6 exterior orthographic silhouettes (truly distinct views)
- 3 interior cross-section slices (revealing internal structure)
- Multiprocessing for maximum CPU utilization
- Robust error handling with logging
- Progress tracking with tqdm

Author: TAWRA Team
Date: December 2025
"""

import os
import sys
import json
import shutil
import tempfile
import logging
import traceback
import warnings
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass, field
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import multiprocessing as mp

import numpy as np
from PIL import Image, ImageDraw

# Suppress warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# ============================================================================
# DEPENDENCIES CHECK
# ============================================================================

def check_dependencies():
    """Check and import required dependencies."""
    missing = []
    
    try:
        import trimesh
    except ImportError:
        missing.append('trimesh')
    
    try:
        import tqdm
    except ImportError:
        missing.append('tqdm')
    
    try:
        import py7zr
    except ImportError:
        missing.append('py7zr')
    
    if missing:
        print(f"ERROR: Missing dependencies: {missing}")
        print(f"Install with: pip install {' '.join(missing)}")
        sys.exit(1)
    
    return True

check_dependencies()

import trimesh
from tqdm import tqdm

try:
    import py7zr
    HAS_PY7ZR = True
except ImportError:
    HAS_PY7ZR = False
    logger.warning("py7zr not available - 7z extraction disabled")

try:
    import zipfile
    HAS_ZIPFILE = True
except ImportError:
    HAS_ZIPFILE = False


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class PipelineConfig:
    """Pipeline configuration."""
    
    # Source: can be a directory OR a 7z archive file
    source_path: Path = Path("D:/telechargement/retrieve")  # The 7z archive
    output_dir: Path = Path("D:/TAWRA_Dataset_V2")
    temp_dir: Path = Path("D:/TAWRA_temp")
    
    # For backwards compatibility
    @property
    def source_dir(self) -> Path:
        return self.source_path
    
    # Processing parameters
    image_resolution: int = 256
    voxel_resolution: int = 64
    
    # Performance
    num_workers: int = max(1, mp.cpu_count() - 2)  # Leave 2 cores free
    batch_size: int = 100  # Assets per batch for memory management
    
    # Mesh file extensions
    mesh_extensions: List[str] = field(default_factory=lambda: [
        '.obj', '.ply', '.stl', '.off', '.step', '.stp', '.iges', '.igs'
    ])
    
    # Archive extensions
    archive_extensions: List[str] = field(default_factory=lambda: [
        '.7z', '.zip', '.tar', '.tar.gz', '.tgz'
    ])
    
    # View configuration
    view_names: List[str] = field(default_factory=lambda: [
        'front', 'back', 'left', 'right', 'top', 'bottom'
    ])
    
    # Axis convention: ABC Dataset often uses Y-up, we want Z-up
    convert_y_up_to_z_up: bool = True
    
    # Error handling
    skip_on_error: bool = True
    max_errors_before_abort: int = 1000


# Global config instance
CONFIG = PipelineConfig()


# ============================================================================
# ARCHIVE EXTRACTION
# ============================================================================

class ArchiveExtractor:
    """Handles extraction of various archive formats."""
    
    @staticmethod
    def list_7z_contents(archive_path: Path) -> List[str]:
        """List all files in a 7z archive without extracting."""
        if not HAS_PY7ZR:
            raise ImportError("py7zr not available")
        
        try:
            with py7zr.SevenZipFile(archive_path, mode='r') as archive:
                return archive.getnames()
        except Exception as e:
            logger.error(f"Failed to list {archive_path}: {e}")
            return []
    
    @staticmethod
    def extract_7z_selective(
        archive_path: Path, 
        output_dir: Path,
        file_names: List[str]
    ) -> List[Path]:
        """Extract specific files from 7z archive."""
        if not HAS_PY7ZR:
            raise ImportError("py7zr not available")
        
        extracted_files = []
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            with py7zr.SevenZipFile(archive_path, mode='r') as archive:
                archive.extract(path=output_dir, targets=file_names)
                extracted_files = [output_dir / name for name in file_names]
        except Exception as e:
            logger.error(f"Failed to extract from {archive_path}: {e}")
        
        return extracted_files
    
    @staticmethod
    def extract_7z(archive_path: Path, output_dir: Path) -> List[Path]:
        """Extract 7z archive."""
        if not HAS_PY7ZR:
            raise ImportError("py7zr not available")
        
        extracted_files = []
        try:
            with py7zr.SevenZipFile(archive_path, mode='r') as archive:
                archive.extractall(path=output_dir)
                extracted_files = [output_dir / name for name in archive.getnames()]
        except Exception as e:
            logger.error(f"Failed to extract {archive_path}: {e}")
        
        return extracted_files
    
    @staticmethod
    def extract_zip(archive_path: Path, output_dir: Path) -> List[Path]:
        """Extract zip archive."""
        extracted_files = []
        try:
            with zipfile.ZipFile(archive_path, 'r') as archive:
                archive.extractall(output_dir)
                extracted_files = [output_dir / name for name in archive.namelist()]
        except Exception as e:
            logger.error(f"Failed to extract {archive_path}: {e}")
        
        return extracted_files
    
    @classmethod
    def extract(cls, archive_path: Path, output_dir: Path) -> List[Path]:
        """Extract archive based on extension."""
        suffix = archive_path.suffix.lower()
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if suffix == '.7z':
            return cls.extract_7z(archive_path, output_dir)
        elif suffix == '.zip':
            return cls.extract_zip(archive_path, output_dir)
        else:
            logger.warning(f"Unsupported archive format: {suffix}")
            return []


# ============================================================================
# MESH PROCESSING
# ============================================================================

class MeshProcessor:
    """Handles mesh loading, normalization, and processing."""
    
    @staticmethod
    def load_mesh(mesh_path: Path) -> Optional[trimesh.Trimesh]:
        """
        Load mesh from file with robust error handling.
        
        Handles various formats and scene files with multiple meshes.
        """
        try:
            # Force loading as mesh (not scene)
            mesh = trimesh.load(mesh_path, force='mesh')
            
            # Handle scene with multiple meshes
            if isinstance(mesh, trimesh.Scene):
                meshes = [g for g in mesh.geometry.values() 
                         if isinstance(g, trimesh.Trimesh)]
                if not meshes:
                    return None
                mesh = trimesh.util.concatenate(meshes)
            
            # Validate
            if not isinstance(mesh, trimesh.Trimesh):
                return None
            
            if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
                return None
            
            return mesh
            
        except Exception as e:
            logger.debug(f"Failed to load {mesh_path}: {e}")
            return None
    
    @staticmethod
    def normalize_mesh(
        mesh: trimesh.Trimesh,
        convert_y_up: bool = True
    ) -> trimesh.Trimesh:
        """
        Normalize mesh to unit cube centered at origin.
        
        Steps:
        1. Convert Y-up to Z-up if needed (ABC Dataset convention)
        2. Center at origin
        3. Scale to fit in [-0.5, 0.5]^3
        """
        mesh = mesh.copy()
        
        # Step 1: Axis correction (Y-up to Z-up)
        # Rotate -90° around X axis: (x, y, z) -> (x, -z, y)
        if convert_y_up:
            rotation = trimesh.transformations.rotation_matrix(
                -np.pi / 2, [1, 0, 0], point=[0, 0, 0]
            )
            mesh.apply_transform(rotation)
        
        # Step 2: Center at origin
        centroid = mesh.centroid
        mesh.vertices -= centroid
        
        # Step 3: Scale to unit cube
        bounds = mesh.bounds
        extent = bounds[1] - bounds[0]
        max_extent = np.max(extent)
        
        if max_extent > 1e-10:
            scale_factor = 1.0 / max_extent
            mesh.vertices *= scale_factor
        
        return mesh
    
    @staticmethod
    def repair_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        """Attempt to repair common mesh issues."""
        try:
            # Remove degenerate faces
            mesh.remove_degenerate_faces()
            
            # Remove duplicate faces
            mesh.remove_duplicate_faces()
            
            # Merge close vertices
            mesh.merge_vertices()
            
            # Fill holes if not watertight
            if not mesh.is_watertight:
                mesh.fill_holes()
        except:
            pass  # Best effort
        
        return mesh


# ============================================================================
# SILHOUETTE RENDERING (ORTHOGRAPHIC)
# ============================================================================

class OrthographicRenderer:
    """
    Generates true orthographic silhouettes using ray casting.
    
    Camera positions for 6 canonical views:
    - Front:  +Z looking at -Z
    - Back:   -Z looking at +Z
    - Right:  +X looking at -X
    - Left:   -X looking at +X
    - Top:    +Z looking at -Z (bird's eye)
    - Bottom: -Z looking at +Z
    """
    
    # Camera configurations: (position_direction, up_vector)
    CAMERAS = {
        'front':  (np.array([0, 0, 1]),  np.array([0, 1, 0])),
        'back':   (np.array([0, 0, -1]), np.array([0, 1, 0])),
        'right':  (np.array([1, 0, 0]),  np.array([0, 1, 0])),
        'left':   (np.array([-1, 0, 0]), np.array([0, 1, 0])),
        'top':    (np.array([0, 1, 0]),  np.array([0, 0, -1])),
        'bottom': (np.array([0, -1, 0]), np.array([0, 0, 1])),
    }
    
    @classmethod
    def render_view(
        cls,
        mesh: trimesh.Trimesh,
        camera_dir: np.ndarray,
        up_vector: np.ndarray,
        resolution: int = 256
    ) -> np.ndarray:
        """
        Render a single orthographic view using ray casting.
        
        Args:
            mesh: Normalized mesh in unit cube
            camera_dir: Direction camera looks FROM
            up_vector: Camera up direction
            resolution: Output image resolution
            
        Returns:
            Binary image (H, W) with values 0 or 255
        """
        # Normalize vectors
        camera_dir = camera_dir / np.linalg.norm(camera_dir)
        up = up_vector / np.linalg.norm(up_vector)
        
        # Compute right vector (perpendicular to both)
        right = np.cross(camera_dir, up)
        right = right / np.linalg.norm(right)
        
        # Recompute up for orthogonality
        up = np.cross(right, camera_dir)
        up = up / np.linalg.norm(up)
        
        # Ray grid parameters
        # Mesh is in [-0.5, 0.5], add margin
        extent = 0.6
        ray_distance = 1.5
        
        # Create 2D grid of ray origins
        t = np.linspace(-extent, extent, resolution)
        grid_right, grid_up = np.meshgrid(t, t)
        n_rays = resolution * resolution
        
        # Ray origins on plane perpendicular to camera
        ray_origins = (
            camera_dir * ray_distance +
            right[np.newaxis, :] * grid_right.flatten()[:, np.newaxis] +
            up[np.newaxis, :] * grid_up.flatten()[:, np.newaxis]
        )
        
        # All rays point toward origin
        ray_directions = np.tile(-camera_dir, (n_rays, 1))
        
        # Cast rays
        silhouette = np.zeros((resolution, resolution), dtype=np.uint8)
        
        try:
            _, index_ray, _ = mesh.ray.intersects_location(
                ray_origins=ray_origins,
                ray_directions=ray_directions
            )
            
            if len(index_ray) > 0:
                hit_rays = np.unique(index_ray)
                hit_y = hit_rays // resolution
                hit_x = hit_rays % resolution
                # Flip Y for image coordinates (top-down)
                hit_y = resolution - 1 - hit_y
                silhouette[hit_y, hit_x] = 255
                
        except Exception as e:
            logger.debug(f"Ray casting failed: {e}")
        
        return silhouette
    
    @classmethod
    def render_all_views(
        cls,
        mesh: trimesh.Trimesh,
        resolution: int = 256
    ) -> Dict[str, np.ndarray]:
        """Render all 6 exterior views."""
        views = {}
        
        for view_name, (cam_dir, up_vec) in cls.CAMERAS.items():
            views[view_name] = cls.render_view(mesh, cam_dir, up_vec, resolution)
        
        return views


# ============================================================================
# INTERIOR SLICE GENERATION
# ============================================================================

class SliceGenerator:
    """
    Generates interior cross-section slices.
    
    Slices reveal internal structure (cavities, wall thickness)
    that exterior views cannot show.
    """
    
    # Slice plane configurations: (plane_normal, name)
    PLANES = {
        'slice_xy': np.array([0, 0, 1]),  # XY plane at Z=0
        'slice_xz': np.array([0, 1, 0]),  # XZ plane at Y=0
        'slice_yz': np.array([1, 0, 0]),  # YZ plane at X=0
    }
    
    @classmethod
    def generate_slice(
        cls,
        mesh: trimesh.Trimesh,
        plane_normal: np.ndarray,
        resolution: int = 256,
        plane_origin: np.ndarray = None
    ) -> np.ndarray:
        """
        Generate a cross-section slice image.
        
        Args:
            mesh: Normalized mesh
            plane_normal: Normal of cutting plane
            resolution: Output resolution
            plane_origin: Point on plane (default: origin)
            
        Returns:
            Binary image with filled cross-section
        """
        if plane_origin is None:
            plane_origin = np.array([0.0, 0.0, 0.0])
        
        image = np.zeros((resolution, resolution), dtype=np.uint8)
        
        try:
            # Perform slice
            section = mesh.section(
                plane_origin=plane_origin,
                plane_normal=plane_normal
            )
            
            if section is None:
                return image
            
            # Convert to 2D
            slice_2d, transform = section.to_planar()
            
            if slice_2d is None or len(slice_2d.entities) == 0:
                return image
            
            vertices_2d = slice_2d.vertices
            if len(vertices_2d) == 0:
                return image
            
            # Create PIL image for polygon drawing
            pil_image = Image.fromarray(image)
            draw = ImageDraw.Draw(pil_image)
            
            # Map coordinates: [-0.5, 0.5] -> [margin, resolution-margin]
            margin = resolution * 0.1
            scale = resolution - 2 * margin
            
            img_vertices = vertices_2d.copy()
            img_vertices = img_vertices * scale + resolution / 2
            
            # Draw filled polygons
            for entity in slice_2d.entities:
                if hasattr(entity, 'points') and len(entity.points) >= 3:
                    poly_verts = img_vertices[entity.points]
                    # Flip Y for image coordinates
                    poly_verts[:, 1] = resolution - poly_verts[:, 1]
                    poly_coords = [tuple(p) for p in poly_verts]
                    
                    try:
                        draw.polygon(poly_coords, fill=255, outline=255)
                    except:
                        # Fallback: draw as lines
                        for i in range(len(poly_coords)):
                            p1 = poly_coords[i]
                            p2 = poly_coords[(i + 1) % len(poly_coords)]
                            draw.line([p1, p2], fill=255, width=2)
            
            image = np.array(pil_image)
            
        except Exception as e:
            logger.debug(f"Slice generation failed: {e}")
        
        return image
    
    @classmethod
    def generate_all_slices(
        cls,
        mesh: trimesh.Trimesh,
        resolution: int = 256
    ) -> Dict[str, np.ndarray]:
        """Generate all 3 interior slices."""
        slices = {}
        
        for slice_name, plane_normal in cls.PLANES.items():
            slices[slice_name] = cls.generate_slice(mesh, plane_normal, resolution)
        
        return slices


# ============================================================================
# VOXELIZATION
# ============================================================================

class Voxelizer:
    """Converts meshes to voxel grids for RL training."""
    
    @staticmethod
    def voxelize(
        mesh: trimesh.Trimesh,
        resolution: int = 64
    ) -> np.ndarray:
        """
        Convert mesh to binary voxel grid.
        
        Args:
            mesh: Normalized mesh in unit cube
            resolution: Voxel grid resolution
            
        Returns:
            Binary voxel grid (resolution, resolution, resolution)
        """
        try:
            pitch = 1.0 / resolution
            voxel_grid = mesh.voxelized(pitch=pitch)
            matrix = voxel_grid.matrix.astype(np.float32)
            
            # Ensure correct size
            result = np.zeros((resolution, resolution, resolution), dtype=np.float32)
            
            # Copy with centering
            s = matrix.shape
            for i in range(3):
                if s[i] > resolution:
                    start = (s[i] - resolution) // 2
                    if i == 0:
                        matrix = matrix[start:start+resolution, :, :]
                    elif i == 1:
                        matrix = matrix[:, start:start+resolution, :]
                    else:
                        matrix = matrix[:, :, start:start+resolution]
            
            s = matrix.shape
            o = [(resolution - s[i]) // 2 for i in range(3)]
            result[o[0]:o[0]+s[0], o[1]:o[1]+s[1], o[2]:o[2]+s[2]] = matrix
            
            return result
            
        except Exception as e:
            logger.debug(f"Voxelization failed: {e}")
            return np.zeros((resolution, resolution, resolution), dtype=np.float32)


# ============================================================================
# SINGLE ASSET PROCESSOR
# ============================================================================

def process_single_asset(
    mesh_path: Path,
    output_dir: Path,
    asset_id: str,
    config: PipelineConfig
) -> Dict[str, Any]:
    """
    Process a single mesh asset.
    
    This function is designed to be called in a multiprocessing context.
    
    Args:
        mesh_path: Path to source mesh file
        output_dir: Base output directory
        asset_id: Unique identifier for this asset
        config: Pipeline configuration
        
    Returns:
        Dictionary with processing results
    """
    result = {
        'asset_id': asset_id,
        'mesh_path': str(mesh_path),
        'success': False,
        'error': None,
        'stats': {}
    }
    
    try:
        # Create output directory for this asset
        asset_output_dir = output_dir / asset_id
        asset_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load mesh
        mesh = MeshProcessor.load_mesh(mesh_path)
        if mesh is None:
            result['error'] = "Failed to load mesh"
            return result
        
        # Repair if needed
        mesh = MeshProcessor.repair_mesh(mesh)
        
        # Normalize
        mesh = MeshProcessor.normalize_mesh(
            mesh, 
            convert_y_up=config.convert_y_up_to_z_up
        )
        
        # Save normalized mesh
        mesh.export(asset_output_dir / 'mesh_norm.obj')
        
        # Generate exterior silhouettes
        exterior_views = OrthographicRenderer.render_all_views(
            mesh, config.image_resolution
        )
        
        for i, view_name in enumerate(config.view_names):
            view_image = exterior_views[view_name]
            view_path = asset_output_dir / f'exterior_{i}_{view_name}.png'
            Image.fromarray(view_image).save(view_path)
        
        # Generate interior slices
        interior_slices = SliceGenerator.generate_all_slices(
            mesh, config.image_resolution
        )
        
        for slice_name, slice_image in interior_slices.items():
            slice_path = asset_output_dir / f'interior_{slice_name}.png'
            Image.fromarray(slice_image).save(slice_path)
        
        # Voxelize
        voxels = Voxelizer.voxelize(mesh, config.voxel_resolution)
        np.save(asset_output_dir / f'voxels_{config.voxel_resolution}.npy', voxels)
        
        # Save RL-compatible format
        np.savez(
            asset_output_dir / 'rl_data.npz',
            voxel_grid=voxels,
            mesh_path=str(mesh_path),
            normalized=True
        )
        
        # Compute statistics
        exterior_coverages = {
            name: (img > 0).mean() 
            for name, img in exterior_views.items()
        }
        interior_coverages = {
            name: (img > 0).mean()
            for name, img in interior_slices.items()
        }
        
        # Check view uniqueness
        view_hashes = [arr.tobytes() for arr in exterior_views.values()]
        unique_views = len(set(view_hashes))
        
        result['success'] = True
        result['stats'] = {
            'vertices': len(mesh.vertices),
            'faces': len(mesh.faces),
            'watertight': mesh.is_watertight,
            'voxel_occupancy': float(voxels.mean()),
            'exterior_coverages': exterior_coverages,
            'interior_coverages': interior_coverages,
            'unique_views': unique_views
        }
        
    except Exception as e:
        result['error'] = str(e)
        result['traceback'] = traceback.format_exc()
    
    return result


# ============================================================================
# FILE DISCOVERY
# ============================================================================

class FileDiscovery:
    """Discovers and extracts mesh files from various sources."""
    
    @staticmethod
    def find_archives(source_dir: Path, extensions: List[str]) -> List[Path]:
        """Find all archive files in directory."""
        archives = []
        for ext in extensions:
            archives.extend(source_dir.glob(f'*{ext}'))
            archives.extend(source_dir.glob(f'*{ext.upper()}'))
        return sorted(set(archives))
    
    @staticmethod
    def find_meshes(source_dir: Path, extensions: List[str]) -> List[Path]:
        """Recursively find all mesh files."""
        meshes = []
        for ext in extensions:
            meshes.extend(source_dir.rglob(f'*{ext}'))
            meshes.extend(source_dir.rglob(f'*{ext.upper()}'))
        return sorted(set(meshes))
    
    @classmethod
    def discover_all(
        cls,
        source_dir: Path,
        temp_dir: Path,
        config: PipelineConfig
    ) -> List[Path]:
        """
        Discover all mesh files, extracting archives if needed.
        
        Args:
            source_dir: Source directory
            temp_dir: Temporary directory for extractions
            config: Pipeline configuration
            
        Returns:
            List of mesh file paths
        """
        logger.info(f"Discovering files in {source_dir}...")
        
        # First, find direct mesh files
        mesh_files = cls.find_meshes(source_dir, config.mesh_extensions)
        logger.info(f"Found {len(mesh_files)} direct mesh files")
        
        # Find and extract archives
        archives = cls.find_archives(source_dir, config.archive_extensions)
        logger.info(f"Found {len(archives)} archives")
        
        if archives:
            temp_dir.mkdir(parents=True, exist_ok=True)
            
            for archive in tqdm(archives, desc="Extracting archives"):
                try:
                    extract_dir = temp_dir / archive.stem
                    ArchiveExtractor.extract(archive, extract_dir)
                except Exception as e:
                    logger.warning(f"Failed to extract {archive}: {e}")
            
            # Find meshes in extracted content
            extracted_meshes = cls.find_meshes(temp_dir, config.mesh_extensions)
            logger.info(f"Found {len(extracted_meshes)} meshes in archives")
            mesh_files.extend(extracted_meshes)
        
        logger.info(f"Total mesh files: {len(mesh_files)}")
        return mesh_files


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_pipeline_from_archive(config: PipelineConfig = None):
    """
    Run pipeline directly from a 7z archive using batch extraction.
    
    This is optimized for the ABC Dataset where the source is a single
    large 7z archive (7+ GB). It extracts in batches to save disk space.
    """
    if config is None:
        config = PipelineConfig()
    
    archive_path = config.source_path
    
    print("=" * 70)
    print("TAWRA ABC DATASET REGENERATION PIPELINE")
    print("=" * 70)
    print()
    print(f"Archive:     {archive_path}")
    print(f"Output:      {config.output_dir}")
    print(f"Resolution:  {config.image_resolution}x{config.image_resolution} (images)")
    print(f"             {config.voxel_resolution}³ (voxels)")
    print(f"Workers:     {config.num_workers}")
    print(f"Batch size:  {config.batch_size}")
    print()
    
    # List archive contents
    print("Scanning archive contents...")
    all_files = ArchiveExtractor.list_7z_contents(archive_path)
    
    # Filter for mesh files
    mesh_names = [f for f in all_files 
                  if any(f.lower().endswith(ext) for ext in config.mesh_extensions)]
    
    print(f"Found {len(mesh_names)} mesh files in archive")
    print()
    
    if not mesh_names:
        logger.error("No mesh files found in archive!")
        return
    
    # Create output directory
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.temp_dir.mkdir(parents=True, exist_ok=True)
    
    # Process in batches
    results = []
    success_count = 0
    error_count = 0
    
    num_batches = (len(mesh_names) + config.batch_size - 1) // config.batch_size
    
    with tqdm(total=len(mesh_names), desc="Processing meshes") as pbar:
        for batch_idx in range(num_batches):
            start_idx = batch_idx * config.batch_size
            end_idx = min(start_idx + config.batch_size, len(mesh_names))
            batch_names = mesh_names[start_idx:end_idx]
            
            # Extract this batch
            batch_dir = config.temp_dir / f"batch_{batch_idx:04d}"
            batch_dir.mkdir(exist_ok=True)
            
            try:
                ArchiveExtractor.extract_7z_selective(
                    archive_path, batch_dir, batch_names
                )
            except Exception as e:
                logger.error(f"Batch extraction failed: {e}")
                continue
            
            # Process each mesh in batch
            for i, mesh_name in enumerate(batch_names):
                global_idx = start_idx + i
                asset_id = f"obj_{global_idx:06d}"
                mesh_path = batch_dir / mesh_name
                
                if not mesh_path.exists():
                    error_count += 1
                    continue
                
                result = process_single_asset(
                    mesh_path,
                    config.output_dir,
                    asset_id,
                    config
                )
                
                results.append(result)
                
                if result['success']:
                    success_count += 1
                else:
                    error_count += 1
                
                pbar.update(1)
                pbar.set_postfix({
                    'success': success_count,
                    'errors': error_count,
                    'batch': f"{batch_idx+1}/{num_batches}"
                })
                
                if error_count >= config.max_errors_before_abort:
                    logger.error(f"Too many errors ({error_count}), aborting!")
                    break
            
            # Cleanup batch
            try:
                shutil.rmtree(batch_dir)
            except:
                pass
            
            if error_count >= config.max_errors_before_abort:
                break
    
    # Save report
    save_report(config, mesh_names, results, success_count, error_count)
    
    # Final cleanup
    try:
        shutil.rmtree(config.temp_dir)
    except:
        pass


def save_report(config, mesh_files, results, success_count, error_count):
    """Save processing report to JSON."""
    report = {
        'config': {
            'source': str(config.source_path),
            'output_dir': str(config.output_dir),
            'image_resolution': config.image_resolution,
            'voxel_resolution': config.voxel_resolution,
            'num_workers': config.num_workers
        },
        'summary': {
            'total_files': len(mesh_files),
            'success_count': success_count,
            'error_count': error_count,
            'success_rate': success_count / max(len(mesh_files), 1)
        },
        'results': results
    }
    
    report_path = config.output_dir / 'processing_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print()
    print("=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"Total files:    {len(mesh_files)}")
    print(f"Successful:     {success_count}")
    print(f"Errors:         {error_count}")
    print(f"Success rate:   {success_count / max(len(mesh_files), 1):.1%}")
    print(f"Output:         {config.output_dir}")
    print(f"Report:         {report_path}")
    print()


def run_pipeline(config: PipelineConfig = None):
    """
    Run the full dataset regeneration pipeline.
    
    Args:
        config: Pipeline configuration (uses defaults if None)
    """
    if config is None:
        config = PipelineConfig()
    
    print("=" * 70)
    print("TAWRA ABC DATASET REGENERATION PIPELINE")
    print("=" * 70)
    print()
    print(f"Source:      {config.source_dir}")
    print(f"Output:      {config.output_dir}")
    print(f"Resolution:  {config.image_resolution}x{config.image_resolution} (images)")
    print(f"             {config.voxel_resolution}³ (voxels)")
    print(f"Workers:     {config.num_workers}")
    print()
    
    # Validate source directory
    if not config.source_dir.exists():
        logger.error(f"Source directory not found: {config.source_dir}")
        return
    
    # Create output directory
    config.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Discover all mesh files
    mesh_files = FileDiscovery.discover_all(
        config.source_dir,
        config.temp_dir,
        config
    )
    
    if not mesh_files:
        logger.error("No mesh files found!")
        return
    
    print(f"\nProcessing {len(mesh_files)} mesh files...")
    print()
    
    # Process files with multiprocessing
    results = []
    success_count = 0
    error_count = 0
    
    # Use ProcessPoolExecutor for true parallelism
    with ProcessPoolExecutor(max_workers=config.num_workers) as executor:
        
        # Submit all tasks
        futures = {}
        for i, mesh_path in enumerate(mesh_files):
            asset_id = f"obj_{i:06d}"
            future = executor.submit(
                process_single_asset,
                mesh_path,
                config.output_dir,
                asset_id,
                config
            )
            futures[future] = (i, mesh_path)
        
        # Process results as they complete
        with tqdm(total=len(futures), desc="Processing meshes") as pbar:
            for future in as_completed(futures):
                idx, mesh_path = futures[future]
                
                try:
                    result = future.result(timeout=300)  # 5 min timeout per asset
                    results.append(result)
                    
                    if result['success']:
                        success_count += 1
                    else:
                        error_count += 1
                        if not config.skip_on_error:
                            logger.error(f"Error: {result['error']}")
                        
                except Exception as e:
                    error_count += 1
                    results.append({
                        'asset_id': f"obj_{idx:06d}",
                        'mesh_path': str(mesh_path),
                        'success': False,
                        'error': str(e)
                    })
                
                pbar.update(1)
                pbar.set_postfix({
                    'success': success_count,
                    'errors': error_count
                })
                
                # Abort if too many errors
                if error_count >= config.max_errors_before_abort:
                    logger.error(f"Too many errors ({error_count}), aborting!")
                    break
    
    # Save processing report
    report = {
        'config': {
            'source_dir': str(config.source_dir),
            'output_dir': str(config.output_dir),
            'image_resolution': config.image_resolution,
            'voxel_resolution': config.voxel_resolution,
            'num_workers': config.num_workers
        },
        'summary': {
            'total_files': len(mesh_files),
            'success_count': success_count,
            'error_count': error_count,
            'success_rate': success_count / max(len(mesh_files), 1)
        },
        'results': results
    }
    
    report_path = config.output_dir / 'processing_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    # Cleanup temp directory
    if config.temp_dir.exists():
        try:
            shutil.rmtree(config.temp_dir)
        except:
            pass
    
    # Print summary
    print()
    print("=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"Total files:    {len(mesh_files)}")
    print(f"Successful:     {success_count}")
    print(f"Errors:         {error_count}")
    print(f"Success rate:   {success_count / max(len(mesh_files), 1):.1%}")
    print(f"Output:         {config.output_dir}")
    print(f"Report:         {report_path}")
    print()
    
    # Show sample results
    if success_count > 0:
        print("Sample asset statistics:")
        for r in results:
            if r['success']:
                stats = r['stats']
                print(f"  {r['asset_id']}:")
                print(f"    Vertices: {stats['vertices']}, Faces: {stats['faces']}")
                print(f"    Unique exterior views: {stats['unique_views']}/6")
                print(f"    Voxel occupancy: {stats['voxel_occupancy']:.2%}")
                break


# ============================================================================
# CLI INTERFACE
# ============================================================================

def main():
    """Command-line interface."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="TAWRA ABC Dataset Regeneration Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process with defaults (D:/telechargement/retrieve -> D:/TAWRA_Dataset_V2)
  python regenerate_dataset_abc.py
  
  # Custom source and output
  python regenerate_dataset_abc.py --source D:/ABC --output D:/Dataset
  
  # Limit number of assets (for testing)
  python regenerate_dataset_abc.py --max 100
  
  # Use all CPU cores
  python regenerate_dataset_abc.py --workers -1
        """
    )
    
    parser.add_argument(
        '--source', '-s',
        type=str,
        default='D:/telechargement/retrieve',
        help='Source directory with mesh files/archives'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='D:/TAWRA_Dataset_V2',
        help='Output directory for processed dataset'
    )
    parser.add_argument(
        '--resolution', '-r',
        type=int,
        default=256,
        help='Image resolution for silhouettes'
    )
    parser.add_argument(
        '--voxel-res', '-v',
        type=int,
        default=64,
        help='Voxel grid resolution'
    )
    parser.add_argument(
        '--workers', '-w',
        type=int,
        default=-1,
        help='Number of worker processes (-1 = auto)'
    )
    parser.add_argument(
        '--max', '-m',
        type=int,
        default=None,
        help='Maximum number of assets to process'
    )
    parser.add_argument(
        '--no-y-up-convert',
        action='store_true',
        help='Disable Y-up to Z-up conversion'
    )
    parser.add_argument(
        '--batch-size', '-b',
        type=int,
        default=100,
        help='Batch size for archive extraction'
    )
    
    args = parser.parse_args()
    
    source_path = Path(args.source)
    
    # Create config
    config = PipelineConfig(
        source_path=source_path,
        output_dir=Path(args.output),
        image_resolution=args.resolution,
        voxel_resolution=args.voxel_res,
        num_workers=args.workers if args.workers > 0 else max(1, mp.cpu_count() - 2),
        convert_y_up_to_z_up=not args.no_y_up_convert,
        batch_size=args.batch_size
    )
    
    # Check if source is a file (archive) or directory
    if source_path.is_file():
        # Check if it's a 7z archive
        with open(source_path, 'rb') as f:
            header = f.read(6)
        
        if header == b"7z\xbc\xaf'\x1c":
            print(f"Detected 7z archive: {source_path}")
            run_pipeline_from_archive(config)
        else:
            logger.error(f"Unknown file format: {source_path}")
    elif source_path.is_dir():
        # Directory mode
        run_pipeline(config)
    else:
        logger.error(f"Source not found: {source_path}")


if __name__ == "__main__":
    main()
