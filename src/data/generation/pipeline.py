"""
Dataset Generation Pipeline
============================

Complete pipeline for generating TAWRA training data from 3D meshes.

For each mesh, the pipeline generates:
1. 6 orthographic silhouettes (front, back, left, right, top, bottom)
2. 3 cross-section views (XY, XZ, YZ planes) - NEW for cavity detection
3. Voxel grid ground truth
4. Metadata and statistics

Output Structure:
    output_dir/
        asset_001/
            silhouettes/
                front.png, back.png, left.png, right.png, top.png, bottom.png
            sections/
                section_xy.png, section_xz.png, section_yz.png
            voxels_64.npy
            rl_data.npz
            metadata.json
        asset_002/
            ...
        generation_report.json

Author: TAWRA Team
Date: January 2026
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class GenerationConfig:
    """Configuration for dataset generation pipeline."""
    
    # Resolution settings
    image_resolution: int = 256
    voxel_resolution: int = 64
    
    # View generation
    generate_silhouettes: bool = True
    generate_sections: bool = True  # NEW: Enable section view generation
    
    # Mesh processing
    convert_y_up_to_z_up: bool = False
    repair_meshes: bool = True
    
    # Output options
    save_normalized_mesh: bool = True
    save_rl_data: bool = True
    save_metadata: bool = True
    
    # Processing options
    n_workers: int = 4
    continue_on_error: bool = True
    
    # View names (for reference)
    silhouette_views: List[str] = field(default_factory=lambda: [
        'front', 'back', 'left', 'right', 'top', 'bottom'
    ])
    section_views: List[str] = field(default_factory=lambda: [
        'section_xy', 'section_xz', 'section_yz'
    ])


# =============================================================================
# PIPELINE
# =============================================================================

class DatasetGenerator:
    """
    Main pipeline for generating TAWRA training datasets.
    
    Usage:
        config = GenerationConfig(
            image_resolution=256,
            voxel_resolution=64,
            generate_sections=True
        )
        
        generator = DatasetGenerator(config)
        report = generator.process_mesh_directory(
            input_dir="path/to/meshes",
            output_dir="path/to/output"
        )
    """
    
    def __init__(self, config: Optional[GenerationConfig] = None):
        """
        Initialize the pipeline.
        
        Args:
            config: Generation configuration (uses defaults if None)
        """
        self.config = config or GenerationConfig()
        
        # Import dependencies
        from .mesh_processing import MeshProcessor
        from .silhouette_renderer import SilhouetteRenderer
        from .section_generator import SectionGenerator
        from .voxelizer import Voxelizer
        
        self.mesh_processor = MeshProcessor
        self.silhouette_renderer = SilhouetteRenderer(
            resolution=self.config.image_resolution
        )
        self.section_generator = SectionGenerator(
            resolution=self.config.image_resolution
        )
        self.voxelizer = Voxelizer(
            resolution=self.config.voxel_resolution
        )
    
    def process_single_mesh(
        self,
        mesh_path: Path,
        output_dir: Path,
        asset_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process a single mesh file and generate all outputs.
        
        Args:
            mesh_path: Path to input mesh file
            output_dir: Base output directory
            asset_id: Optional asset identifier (defaults to filename)
            
        Returns:
            Dictionary with processing results and statistics
        """
        from PIL import Image
        
        # Generate asset ID from filename if not provided
        if asset_id is None:
            asset_id = mesh_path.stem
        
        result = {
            'asset_id': asset_id,
            'mesh_path': str(mesh_path),
            'success': False,
            'error': None,
            'statistics': {}
        }
        
        try:
            # Create output directory for this asset
            asset_output_dir = output_dir / asset_id
            asset_output_dir.mkdir(parents=True, exist_ok=True)
            
            # Load and normalize mesh
            mesh = self.mesh_processor.load_and_normalize(
                mesh_path,
                convert_y_up_to_z_up=self.config.convert_y_up_to_z_up,
                repair=self.config.repair_meshes
            )
            
            if mesh is None:
                result['error'] = 'Failed to load mesh'
                return result
            
            # Save normalized mesh if requested
            if self.config.save_normalized_mesh:
                mesh.export(str(asset_output_dir / 'mesh_normalized.obj'))
            
            # Generate silhouettes
            if self.config.generate_silhouettes:
                silhouettes = self.silhouette_renderer.render_all_views(mesh)
                
                sil_dir = asset_output_dir / 'silhouettes'
                sil_dir.mkdir(exist_ok=True)
                
                for view_name, sil_image in silhouettes.items():
                    img = Image.fromarray(sil_image, mode='L')
                    img.save(sil_dir / f'{view_name}.png')
                
                # Compute silhouette statistics
                result['statistics']['silhouettes'] = {
                    name: {'coverage': float((img > 0).mean())}
                    for name, img in silhouettes.items()
                }
            
            # Generate cross-sections (NEW)
            if self.config.generate_sections:
                sections = self.section_generator.generate_all_sections(mesh)
                
                sec_dir = asset_output_dir / 'sections'
                sec_dir.mkdir(exist_ok=True)
                
                for section_name, sec_image in sections.items():
                    img = Image.fromarray(sec_image, mode='L')
                    img.save(sec_dir / f'{section_name}.png')
                
                # Compute section statistics
                result['statistics']['sections'] = {
                    name: {'coverage': float((img > 0).mean())}
                    for name, img in sections.items()
                }
                
                # Compute cavity ratios (compare sections to silhouettes)
                if self.config.generate_silhouettes:
                    from .section_generator import compute_cavity_ratio
                    
                    # Map sections to corresponding silhouettes
                    section_to_silhouette = {
                        'section_xy': 'front',
                        'section_xz': 'top',
                        'section_yz': 'left',
                    }
                    
                    cavity_ratios = {}
                    for sec_name, sil_name in section_to_silhouette.items():
                        if sec_name in sections and sil_name in silhouettes:
                            ratio = compute_cavity_ratio(
                                silhouettes[sil_name],
                                sections[sec_name]
                            )
                            cavity_ratios[sec_name] = ratio
                    
                    result['statistics']['cavity_ratios'] = cavity_ratios
            
            # Voxelize mesh
            voxels, voxel_stats = self.voxelizer.voxelize_with_stats(mesh)
            
            # Save voxels
            np.save(asset_output_dir / f'voxels_{self.config.voxel_resolution}.npy', voxels)
            
            result['statistics']['voxels'] = voxel_stats
            
            # Save RL-compatible format
            if self.config.save_rl_data:
                np.savez(
                    asset_output_dir / 'rl_data.npz',
                    voxel_grid=voxels,
                    mesh_path=str(mesh_path),
                    resolution=self.config.voxel_resolution,
                    normalized=True
                )
            
            # Save metadata
            if self.config.save_metadata:
                mesh_stats = self.mesh_processor.get_mesh_stats(mesh)
                
                metadata = {
                    'asset_id': asset_id,
                    'source_mesh': str(mesh_path),
                    'generation_date': datetime.now().isoformat(),
                    'config': {
                        'image_resolution': self.config.image_resolution,
                        'voxel_resolution': self.config.voxel_resolution,
                    },
                    'mesh_stats': mesh_stats,
                    'statistics': result['statistics'],
                }
                
                with open(asset_output_dir / 'metadata.json', 'w') as f:
                    json.dump(metadata, f, indent=2)
            
            result['success'] = True
            
        except Exception as e:
            result['error'] = str(e)
            logger.error(f"Failed to process {mesh_path}: {e}")
        
        return result
    
    def process_mesh_directory(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        mesh_extensions: Optional[List[str]] = None,
        max_meshes: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Process all meshes in a directory.
        
        Args:
            input_dir: Directory containing mesh files
            output_dir: Output directory for generated data
            mesh_extensions: File extensions to process (default: common 3D formats)
            max_meshes: Maximum number of meshes to process (for testing)
            
        Returns:
            Generation report with statistics
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        
        if mesh_extensions is None:
            mesh_extensions = ['.obj', '.stl', '.ply', '.off']
        
        # Find all mesh files
        mesh_files = []
        for ext in mesh_extensions:
            mesh_files.extend(input_dir.glob(f'*{ext}'))
            mesh_files.extend(input_dir.glob(f'**/*{ext}'))
        
        mesh_files = sorted(set(mesh_files))
        
        if max_meshes:
            mesh_files = mesh_files[:max_meshes]
        
        logger.info(f"Found {len(mesh_files)} mesh files to process")
        
        if len(mesh_files) == 0:
            return {
                'success': False,
                'error': f'No mesh files found in {input_dir}',
                'processed': 0
            }
        
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Process meshes
        results = []
        successful = 0
        failed = 0
        
        for i, mesh_path in enumerate(mesh_files):
            logger.info(f"[{i+1}/{len(mesh_files)}] Processing {mesh_path.name}")
            
            try:
                result = self.process_single_mesh(mesh_path, output_dir)
                results.append(result)
                
                if result['success']:
                    successful += 1
                else:
                    failed += 1
                    if not self.config.continue_on_error:
                        break
                        
            except Exception as e:
                logger.error(f"Unexpected error processing {mesh_path}: {e}")
                failed += 1
                if not self.config.continue_on_error:
                    break
        
        # Generate report
        report = {
            'success': failed == 0 or self.config.continue_on_error,
            'generation_date': datetime.now().isoformat(),
            'config': asdict(self.config),
            'input_dir': str(input_dir),
            'output_dir': str(output_dir),
            'total_meshes': len(mesh_files),
            'successful': successful,
            'failed': failed,
            'results': results,
        }
        
        # Compute aggregate statistics
        if results:
            avg_voxel_fill = np.mean([
                r['statistics'].get('voxels', {}).get('fill_ratio', 0)
                for r in results if r['success']
            ])
            
            if self.config.generate_sections:
                avg_cavity = np.mean([
                    np.mean(list(r['statistics'].get('cavity_ratios', {}).values()))
                    for r in results 
                    if r['success'] and r['statistics'].get('cavity_ratios')
                ])
                report['avg_cavity_ratio'] = float(avg_cavity) if not np.isnan(avg_cavity) else 0.0
            
            report['avg_voxel_fill_ratio'] = float(avg_voxel_fill)
        
        # Save report
        report_path = output_dir / 'generation_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Generation complete: {successful}/{len(mesh_files)} successful")
        logger.info(f"Report saved to {report_path}")
        
        return report


# =============================================================================
# CLI INTERFACE
# =============================================================================

def main():
    """Command-line interface for dataset generation."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Generate TAWRA training dataset from 3D meshes'
    )
    parser.add_argument(
        'input_dir',
        type=str,
        help='Directory containing mesh files'
    )
    parser.add_argument(
        'output_dir',
        type=str,
        help='Output directory for generated data'
    )
    parser.add_argument(
        '--image-resolution',
        type=int,
        default=256,
        help='Resolution for silhouettes and sections (default: 256)'
    )
    parser.add_argument(
        '--voxel-resolution',
        type=int,
        default=64,
        help='Resolution for voxel grid (default: 64)'
    )
    parser.add_argument(
        '--no-sections',
        action='store_true',
        help='Disable section view generation'
    )
    parser.add_argument(
        '--max-meshes',
        type=int,
        default=None,
        help='Maximum number of meshes to process (for testing)'
    )
    parser.add_argument(
        '--y-up',
        action='store_true',
        help='Convert Y-up meshes to Z-up coordinate system'
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose output'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s [%(levelname)s] %(message)s'
    )
    
    # Create configuration
    config = GenerationConfig(
        image_resolution=args.image_resolution,
        voxel_resolution=args.voxel_resolution,
        generate_sections=not args.no_sections,
        convert_y_up_to_z_up=args.y_up,
    )
    
    # Run pipeline
    generator = DatasetGenerator(config)
    report = generator.process_mesh_directory(
        args.input_dir,
        args.output_dir,
        max_meshes=args.max_meshes
    )
    
    # Print summary
    print("\n" + "=" * 60)
    print("GENERATION COMPLETE")
    print("=" * 60)
    print(f"Processed: {report['successful']}/{report['total_meshes']} meshes")
    if report.get('avg_voxel_fill_ratio'):
        print(f"Average voxel fill: {report['avg_voxel_fill_ratio']:.2%}")
    if report.get('avg_cavity_ratio'):
        print(f"Average cavity ratio: {report['avg_cavity_ratio']:.2%}")
    print(f"Output: {args.output_dir}")


if __name__ == '__main__':
    main()
