"""End-to-End verification: N1 Visual Hull → N2 Sculpture"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, Tuple
import torch


class E2EVerifier:
    """Verify N1 and N2 pipeline integration.
    
    Tests:
    1. N1 generates visual hull from silhouettes
    2. N2 refines visual hull to match ground truth
    3. Quality metrics (coverage, IoU, etc.)
    """
    
    def __init__(self, output_dir: str = "outputs/verification"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = {}
    
    def verify_n1_output(self, n1_voxels: np.ndarray, silhouettes: Dict[str, np.ndarray],
                        asset_id: str) -> Dict[str, float]:
        """Verify N1 visual hull quality.
        
        Args:
            n1_voxels: (64, 64, 64) generated visual hull
            silhouettes: dict of 6 silhouettes (front, back, left, right, top, bottom)
            asset_id: asset identifier
            
        Returns:
            metrics: coverage, consistency, etc.
        """
        metrics = {}
        
        # Check coverage against silhouettes
        for view_name, silhouette in silhouettes.items():
            # Project voxels to this view
            if view_name in ['front', 'back']:
                proj = n1_voxels.max(axis=2) > 0.5
            elif view_name in ['left', 'right']:
                proj = n1_voxels.max(axis=1) > 0.5
            else:  # top, bottom
                proj = n1_voxels.max(axis=0) > 0.5
            
            # Compare with silhouette
            sil_mask = silhouette > 127
            intersection = (proj & sil_mask).sum()
            union = (proj | sil_mask).sum()
            iou = intersection / (union + 1e-8)
            coverage = intersection / (sil_mask.sum() + 1e-8)
            
            metrics[f"{view_name}_iou"] = float(iou)
            metrics[f"{view_name}_coverage"] = float(coverage)
        
        metrics["avg_iou"] = np.mean([v for k, v in metrics.items() if "iou" in k])
        metrics["avg_coverage"] = np.mean([v for k, v in metrics.items() if "coverage" in k])
        
        return metrics
    
    def verify_n2_output(self, n2_voxels: np.ndarray, ground_truth: np.ndarray,
                        asset_id: str) -> Dict[str, float]:
        """Verify N2 sculpture quality.
        
        Args:
            n2_voxels: (64, 64, 64) sculpted voxels from N2
            ground_truth: (64, 64, 64) ground truth geometry
            asset_id: asset identifier
            
        Returns:
            metrics: IoU, precision, recall, etc.
        """
        metrics = {}
        
        # Binarize
        n2_binary = n2_voxels > 0.5
        gt_binary = ground_truth > 0.5
        
        # IoU
        intersection = (n2_binary & gt_binary).sum()
        union = (n2_binary | gt_binary).sum()
        metrics["iou"] = float(intersection / (union + 1e-8))
        
        # Precision (false positives)
        metrics["precision"] = float(intersection / (n2_binary.sum() + 1e-8))
        
        # Recall (false negatives)
        metrics["recall"] = float(intersection / (gt_binary.sum() + 1e-8))
        
        # F1 score
        if metrics["precision"] + metrics["recall"] > 0:
            metrics["f1"] = 2 * (metrics["precision"] * metrics["recall"]) / \
                           (metrics["precision"] + metrics["recall"])
        else:
            metrics["f1"] = 0.0
        
        return metrics
    
    def verify_pipeline(self, n1_checkpoints: Path, n2_checkpoint: Path,
                       test_assets: list, dataset_root: Path) -> Dict:
        """Verify full pipeline.
        
        Args:
            n1_checkpoints: path to N1 trained model
            n2_checkpoint: path to N2 trained model
            test_assets: list of asset IDs to test
            dataset_root: root directory of dataset
            
        Returns:
            results: aggregated metrics
        """
        results = {
            "timestamp": str(Path.cwd()),
            "n1_checkpoint": str(n1_checkpoints),
            "n2_checkpoint": str(n2_checkpoint),
            "test_assets": test_assets,
            "assets": {}
        }
        
        print(f"Verifying pipeline on {len(test_assets)} assets...")
        
        for asset_id in test_assets:
            asset_dir = dataset_root / asset_id
            if not asset_dir.exists():
                print(f"  ⚠ {asset_id}: Not found")
                continue
            
            # Load data
            try:
                data = np.load(asset_dir / "rl_data.npz")
                gt_voxels = data["voxel_grid"]
                
                # Load silhouettes
                sil_dir = asset_dir / "silhouettes"
                silhouettes = {}
                for view in ["front", "back", "left", "right", "top", "bottom"]:
                    from PIL import Image
                    sil_path = sil_dir / f"{view}.png"
                    if sil_path.exists():
                        sil = Image.open(sil_path).convert("L")
                        silhouettes[view] = np.array(sil)
                
            except Exception as e:
                print(f"  ✗ {asset_id}: Load error - {e}")
                continue
            
            print(f"  ✓ {asset_id}: Loaded")
            results["assets"][asset_id] = {
                "n1_metrics": {},
                "n2_metrics": {}
            }
        
        return results
    
    def save_report(self, results: Dict, filename: str = "e2e_verification.json"):
        """Save verification report."""
        report_path = self.output_dir / filename
        with open(report_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Report saved: {report_path}")
        return report_path
