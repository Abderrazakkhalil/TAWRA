"""
Generate TAWRA Dataset from ABC Dataset
========================================

This script generates the TAWRA training dataset from the ABC dataset.
It handles the specific folder structure of ABC (subfolder per mesh).

Usage:
    python scripts/generate_dataset.py --input D:\telechargement\retrieve_extracted --output data/processed --max 100
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def find_abc_meshes(input_dir: Path, max_meshes: Optional[int] = None) -> List[Path]:
    """
    Find all OBJ meshes in the ABC dataset structure.
    
    ABC structure: input_dir/00000001/00000001_xxx.obj
    """
    mesh_files = []
    
    # Get all subdirectories
    subdirs = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    
    for subdir in subdirs:
        # Find OBJ files in this subdirectory
        obj_files = list(subdir.glob("*.obj"))
        mesh_files.extend(obj_files)
        
        if max_meshes and len(mesh_files) >= max_meshes:
            break
    
    if max_meshes:
        mesh_files = mesh_files[:max_meshes]
    
    return mesh_files


def main():
    parser = argparse.ArgumentParser(description="Generate TAWRA dataset from ABC")
    parser.add_argument("--input", type=str, required=True, help="ABC dataset path")
    parser.add_argument("--output", type=str, default="data/processed", help="Output directory")
    parser.add_argument("--max", type=int, default=100, help="Max meshes to process")
    parser.add_argument("--image-res", type=int, default=256, help="Image resolution")
    parser.add_argument("--voxel-res", type=int, default=64, help="Voxel resolution")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    args = parser.parse_args()
    
    # Setup logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S"
    )
    logger = logging.getLogger(__name__)
    
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    
    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        sys.exit(1)
    
    # Import generation modules
    from src.data.generation import (
        MeshProcessor,
        SilhouetteRenderer,
        SectionGenerator,
        Voxelizer,
        GenerationConfig
    )
    from PIL import Image
    import numpy as np
    
    # Find meshes
    logger.info(f"Scanning ABC dataset at {input_dir}...")
    mesh_files = find_abc_meshes(input_dir, args.max)
    logger.info(f"Found {len(mesh_files)} mesh files to process")
    
    if len(mesh_files) == 0:
        logger.error("No mesh files found!")
        sys.exit(1)
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize processors
    config = GenerationConfig(
        image_resolution=args.image_res,
        voxel_resolution=args.voxel_res,
        generate_sections=True
    )
    
    silhouette_renderer = SilhouetteRenderer(resolution=config.image_resolution)
    section_generator = SectionGenerator(resolution=config.image_resolution)
    voxelizer = Voxelizer(resolution=config.voxel_resolution)
    
    # Process meshes
    results = []
    successful = 0
    failed = 0
    
    for i, mesh_path in enumerate(mesh_files):
        asset_id = mesh_path.stem
        logger.info(f"[{i+1}/{len(mesh_files)}] Processing {asset_id}")
        
        result = {
            "asset_id": asset_id,
            "mesh_path": str(mesh_path),
            "success": False,
            "error": None
        }
        
        try:
            # Load and normalize mesh
            mesh = MeshProcessor.load_and_normalize(
                mesh_path,
                convert_y_up_to_z_up=True,  # ABC uses Y-up
                repair=True
            )
            
            if mesh is None:
                result["error"] = "Failed to load mesh"
                failed += 1
                results.append(result)
                continue
            
            # Check mesh has enough geometry
            if len(mesh.vertices) < 10 or len(mesh.faces) < 5:
                result["error"] = "Mesh too simple"
                failed += 1
                results.append(result)
                continue
            
            # Create asset output directory
            asset_dir = output_dir / asset_id
            asset_dir.mkdir(exist_ok=True)
            
            # Generate silhouettes
            silhouettes = silhouette_renderer.render_all_views(mesh)
            
            sil_dir = asset_dir / "silhouettes"
            sil_dir.mkdir(exist_ok=True)
            
            sil_coverages = {}
            for view_name, sil_image in silhouettes.items():
                img = Image.fromarray(sil_image, mode='L')
                img.save(sil_dir / f"{view_name}.png")
                sil_coverages[view_name] = float((sil_image > 0).mean())
            
            # Check if silhouettes are valid (not empty)
            if all(c < 0.01 for c in sil_coverages.values()):
                result["error"] = "Empty silhouettes"
                failed += 1
                results.append(result)
                continue
            
            # Generate sections
            sections = section_generator.generate_all_sections(mesh)
            
            sec_dir = asset_dir / "sections"
            sec_dir.mkdir(exist_ok=True)
            
            sec_coverages = {}
            for sec_name, sec_image in sections.items():
                img = Image.fromarray(sec_image, mode='L')
                img.save(sec_dir / f"{sec_name}.png")
                sec_coverages[sec_name] = float((sec_image > 0).mean())
            
            # Voxelize
            voxels, voxel_stats = voxelizer.voxelize_with_stats(mesh)
            
            # Check voxels are valid
            if voxel_stats["filled_voxels"] < 10:
                result["error"] = "Empty voxels"
                failed += 1
                results.append(result)
                continue
            
            # Save voxels
            np.save(asset_dir / f"voxels_{config.voxel_resolution}.npy", voxels)
            
            # Save RL data
            np.savez(
                asset_dir / "rl_data.npz",
                voxel_grid=voxels,
                mesh_path=str(mesh_path),
                resolution=config.voxel_resolution,
                normalized=True
            )
            
            # Save metadata
            metadata = {
                "asset_id": asset_id,
                "source_mesh": str(mesh_path),
                "generation_date": datetime.now().isoformat(),
                "silhouette_coverages": sil_coverages,
                "section_coverages": sec_coverages,
                "voxel_stats": voxel_stats
            }
            
            with open(asset_dir / "metadata.json", "w") as f:
                json.dump(metadata, f, indent=2)
            
            result["success"] = True
            result["statistics"] = {
                "silhouettes": sil_coverages,
                "sections": sec_coverages,
                "voxels": voxel_stats
            }
            successful += 1
            
        except Exception as e:
            result["error"] = str(e)
            logger.warning(f"  Failed: {e}")
            failed += 1
        
        results.append(result)
    
    # Generate report
    report = {
        "generation_date": datetime.now().isoformat(),
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "config": {
            "image_resolution": config.image_resolution,
            "voxel_resolution": config.voxel_resolution,
        },
        "total_meshes": len(mesh_files),
        "successful": successful,
        "failed": failed,
        "success_rate": successful / len(mesh_files) if mesh_files else 0,
        "results": results
    }
    
    with open(output_dir / "generation_report.json", "w") as f:
        json.dump(report, f, indent=2)
    
    # Print summary
    print("\n" + "=" * 60)
    print("DATASET GENERATION COMPLETE")
    print("=" * 60)
    print(f"Total processed: {len(mesh_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Success rate: {successful/len(mesh_files)*100:.1f}%")
    print(f"Output: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
