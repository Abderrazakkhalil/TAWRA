"""
Mesh Processing Module
======================

Handles mesh loading, normalization, and repair for the TAWRA dataset pipeline.

Key Features:
- Loads meshes from common formats (OBJ, STL, PLY, OFF)
- Normalizes meshes to unit cube [-0.5, 0.5]^3
- Centers mesh at origin
- Repairs common mesh issues (watertight, normals)

Author: TAWRA Team
Date: January 2026
"""

import logging
from pathlib import Path
from typing import Optional, Union, Tuple
import numpy as np

logger = logging.getLogger(__name__)


def _get_trimesh():
    """Lazy import trimesh to avoid startup overhead."""
    try:
        import trimesh
        return trimesh
    except ImportError:
        raise ImportError(
            "trimesh is required for mesh processing. "
            "Install with: pip install trimesh"
        )


class MeshProcessor:
    """
    Mesh loading and preprocessing utilities.
    
    All methods are static/class methods for stateless operation.
    """
    
    SUPPORTED_FORMATS = {'.obj', '.stl', '.ply', '.off', '.glb', '.gltf'}
    
    @classmethod
    def load_mesh(
        cls,
        mesh_path: Union[str, Path],
        force_watertight: bool = False
    ) -> Optional['trimesh.Trimesh']:
        """
        Load a mesh from file.
        
        Args:
            mesh_path: Path to mesh file
            force_watertight: If True, attempt to make mesh watertight
            
        Returns:
            trimesh.Trimesh object or None if loading fails
        """
        trimesh = _get_trimesh()
        mesh_path = Path(mesh_path)
        
        if not mesh_path.exists():
            logger.error(f"Mesh file not found: {mesh_path}")
            return None
        
        if mesh_path.suffix.lower() not in cls.SUPPORTED_FORMATS:
            logger.warning(f"Unsupported format: {mesh_path.suffix}")
        
        try:
            mesh = trimesh.load(str(mesh_path), force='mesh')
            
            # Handle scene objects (multiple meshes)
            if isinstance(mesh, trimesh.Scene):
                if len(mesh.geometry) == 0:
                    logger.error(f"Empty scene: {mesh_path}")
                    return None
                # Combine all meshes
                mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
            
            if force_watertight:
                mesh = cls.repair_mesh(mesh)
            
            logger.debug(f"Loaded mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
            return mesh
            
        except Exception as e:
            logger.error(f"Failed to load mesh {mesh_path}: {e}")
            return None
    
    @classmethod
    def normalize_mesh(
        cls,
        mesh: 'trimesh.Trimesh',
        target_size: float = 1.0,
        center_at_origin: bool = True,
        convert_y_up_to_z_up: bool = False
    ) -> 'trimesh.Trimesh':
        """
        Normalize mesh to fit in unit cube centered at origin.
        
        Args:
            mesh: Input mesh
            target_size: Target bounding box size (default 1.0 = [-0.5, 0.5]^3)
            center_at_origin: Center the mesh at origin
            convert_y_up_to_z_up: Convert from Y-up to Z-up coordinate system
            
        Returns:
            Normalized mesh (copy)
        """
        trimesh = _get_trimesh()
        
        # Create a copy to avoid modifying the original
        mesh = mesh.copy()
        
        # Optional coordinate system conversion
        if convert_y_up_to_z_up:
            # Rotate 90 degrees around X axis: Y -> Z, Z -> -Y
            rotation = trimesh.transformations.rotation_matrix(
                np.pi / 2, [1, 0, 0], point=[0, 0, 0]
            )
            mesh.apply_transform(rotation)
        
        # Center at origin
        if center_at_origin:
            centroid = mesh.bounding_box.centroid
            mesh.apply_translation(-centroid)
        
        # Scale to fit in target size
        extents = mesh.bounding_box.extents
        max_extent = max(extents)
        
        if max_extent > 0:
            scale_factor = target_size / max_extent
            mesh.apply_scale(scale_factor)
        
        return mesh
    
    @classmethod
    def repair_mesh(
        cls,
        mesh: 'trimesh.Trimesh'
    ) -> 'trimesh.Trimesh':
        """
        Attempt to repair common mesh issues.
        
        Repairs:
        - Fixes normals orientation
        - Fills small holes
        - Removes degenerate faces
        
        Args:
            mesh: Input mesh
            
        Returns:
            Repaired mesh
        """
        mesh = mesh.copy()
        
        try:
            # Remove degenerate faces
            mesh.remove_degenerate_faces()
            
            # Remove duplicate faces
            mesh.remove_duplicate_faces()
            
            # Fix normals to point outward
            mesh.fix_normals()
            
            # Fill holes if mesh is almost watertight
            if not mesh.is_watertight:
                mesh.fill_holes()
                
        except Exception as e:
            logger.warning(f"Mesh repair partially failed: {e}")
        
        return mesh
    
    @classmethod
    def get_mesh_stats(
        cls,
        mesh: 'trimesh.Trimesh'
    ) -> dict:
        """
        Get statistics about a mesh.
        
        Returns:
            Dictionary with mesh statistics
        """
        bounds = mesh.bounds
        extents = mesh.bounding_box.extents
        
        return {
            'n_vertices': len(mesh.vertices),
            'n_faces': len(mesh.faces),
            'bounds_min': bounds[0].tolist(),
            'bounds_max': bounds[1].tolist(),
            'extents': extents.tolist(),
            'volume': float(mesh.volume) if mesh.is_watertight else None,
            'is_watertight': mesh.is_watertight,
            'centroid': mesh.centroid.tolist(),
        }
    
    @classmethod
    def load_and_normalize(
        cls,
        mesh_path: Union[str, Path],
        target_size: float = 1.0,
        convert_y_up_to_z_up: bool = False,
        repair: bool = True
    ) -> Optional['trimesh.Trimesh']:
        """
        Convenience method: load, repair, and normalize a mesh in one call.
        
        Args:
            mesh_path: Path to mesh file
            target_size: Target bounding box size
            convert_y_up_to_z_up: Convert coordinate system
            repair: Whether to attempt mesh repair
            
        Returns:
            Normalized mesh or None if loading fails
        """
        mesh = cls.load_mesh(mesh_path)
        if mesh is None:
            return None
        
        if repair:
            mesh = cls.repair_mesh(mesh)
        
        mesh = cls.normalize_mesh(
            mesh,
            target_size=target_size,
            convert_y_up_to_z_up=convert_y_up_to_z_up
        )
        
        return mesh
