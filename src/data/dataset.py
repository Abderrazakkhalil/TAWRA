"""
TAWRA Dataset Loader - Production Version
==========================================

Clean data loader for the TAWRA project.
Loads pre-computed silhouettes and voxels from the local dataset.

Default path: data/processed/ (can be overridden via --data_dir)

Author: TAWRA Team
Date: December 2025
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterator
import random

import numpy as np
import torch
from PIL import Image


# =============================================================================
# CONSTANTS
# =============================================================================

VIEW_NAMES = ['front', 'back', 'left', 'right', 'top', 'bottom']
SECTION_NAMES = ['section_xy', 'section_xz', 'section_yz']

# Default data path (relative to project root)
PROJECT_ROOT = Path(__file__).parent.parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed"


# =============================================================================
# DATASET CLASS
# =============================================================================

class TAWRADataset:
    """
    Dataset loader for TAWRA training.
    
    Expected folder structure:
        data_dir/
            asset_001/
                silhouettes/
                    front.png, back.png, left.png, right.png, top.png, bottom.png
                sections/  (optional - for cavity detection)
                    section_xy.png, section_xz.png, section_yz.png
                voxels.npy or voxels_64.npy
            asset_002/
                ...
    
    Usage:
        dataset = TAWRADataset()  # Uses default path
        dataset = TAWRADataset(data_dir="D:/TAWRA_Dataset_V2")  # Custom path
        
        # Train/Test split
        train_dataset = TAWRADataset(split='train')  # 80% for training
        test_dataset = TAWRADataset(split='test')    # 20% for testing
        
        # Get sample with silhouettes only
        silhouettes, voxels = dataset.get_random_sample()
        
        # Get sample with section views (for cavity-aware training)
        silhouettes, sections, voxels = dataset.get_random_sample(include_sections=True)
    """
    
    def __init__(
        self, 
        data_dir: Optional[str] = None,
        resolution: int = 64,
        cache_in_memory: bool = False,
        max_samples: Optional[int] = None,
        split: Optional[str] = None,
        train_ratio: float = 0.8,
        seed: int = 42,
        load_sections: bool = True
    ):
        """
        Initialize the dataset.
        
        Args:
            data_dir: Path to dataset folder. Uses data/processed/ if None.
            resolution: Target voxel resolution (will resize if different).
            cache_in_memory: If True, load all data into RAM (faster but memory intensive).
            max_samples: Limit number of samples (for debugging).
            split: 'train', 'test', or None (all data). Uses deterministic split.
            train_ratio: Proportion of data for training (default 0.8 = 80%).
            seed: Random seed for reproducible split.
            load_sections: If True, attempt to load section views for cavity detection.
        """
        # Determine data directory
        if data_dir is None:
            self.data_dir = DEFAULT_DATA_DIR
        else:
            self.data_dir = Path(data_dir)
        
        self.resolution = resolution
        self.cache_in_memory = cache_in_memory
        self.split = split
        self.train_ratio = train_ratio
        self.seed = seed
        self.load_sections = load_sections
        
        # Validate path exists
        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"Dataset not found at: {self.data_dir}\n"
                f"Please copy TAWRA_Dataset_V2 to data/processed/ or specify --data_dir"
            )
        
        # Discover assets
        all_assets = self._discover_assets()
        
        # Apply train/test split
        if split is not None:
            self.asset_paths = self._apply_split(all_assets, split, train_ratio, seed)
        else:
            self.asset_paths = all_assets
        
        if max_samples:
            self.asset_paths = self.asset_paths[:max_samples]
        
        if len(self.asset_paths) == 0:
            raise ValueError(f"No valid assets found in {self.data_dir}")
        
        split_info = f" ({split})" if split else ""
        print(f"[TAWRADataset] Loaded {len(self.asset_paths)} assets{split_info} from {self.data_dir}")
        
        # Optional: cache in memory
        self._cache = {}
        if cache_in_memory:
            self._preload_cache()
    
    def _apply_split(self, assets: List[Path], split: str, train_ratio: float, seed: int) -> List[Path]:
        """Apply deterministic train/test split."""
        # Sort for reproducibility
        sorted_assets = sorted(assets, key=lambda p: p.name)
        
        # Shuffle with fixed seed
        rng = random.Random(seed)
        shuffled = sorted_assets.copy()
        rng.shuffle(shuffled)
        
        # Split
        split_idx = int(len(shuffled) * train_ratio)
        
        if split == 'train':
            return shuffled[:split_idx]
        elif split == 'test':
            return shuffled[split_idx:]
        else:
            raise ValueError(f"Invalid split: {split}. Use 'train' or 'test'.")
    
    def _discover_assets(self) -> List[Path]:
        """Find all valid asset folders."""
        assets = []
        
        for folder in sorted(self.data_dir.iterdir()):
            if not folder.is_dir():
                continue
            
            # Check for required files - support both flat and nested structures
            # Structure 1: folder/front.png, folder/voxels.npy
            # Structure 2: folder/silhouettes/front.png, folder/voxels_64.npy
            
            sil_folder = folder / "silhouettes"
            if sil_folder.exists():
                # Nested structure (TAWRA_Dataset_V2)
                has_silhouettes = all((sil_folder / f"{view}.png").exists() for view in VIEW_NAMES)
            else:
                # Flat structure
                has_silhouettes = all((folder / f"{view}.png").exists() for view in VIEW_NAMES)
            
            # Check for voxels (either voxels.npy or voxels_64.npy)
            has_voxels = (folder / "voxels.npy").exists() or (folder / "voxels_64.npy").exists()
            
            if has_silhouettes and has_voxels:
                assets.append(folder)
        
        return assets
    
    def _preload_cache(self):
        """Load all data into memory."""
        print("[TAWRADataset] Preloading dataset into memory...")
        for i, path in enumerate(self.asset_paths):
            if i % 500 == 0:
                print(f"  Loading {i}/{len(self.asset_paths)}...")
            self._cache[path] = self._load_asset(path)
        print("[TAWRADataset] Cache ready.")
    
    def _load_asset(
        self, 
        asset_path: Path,
        include_sections: bool = False
    ) -> Tuple[np.ndarray, ...]:
        """
        Load a single asset.
        
        Args:
            asset_path: Path to asset folder
            include_sections: If True, also load section views
        
        Returns:
            If include_sections=False:
                silhouettes: (6, 64, 64) float32 array [0, 1]
                voxels: (resolution, resolution, resolution) float32 array [0, 1]
            If include_sections=True:
                silhouettes: (6, 64, 64) float32 array [0, 1]
                sections: (3, 64, 64) float32 array [0, 1] or None
                voxels: (resolution, resolution, resolution) float32 array [0, 1]
        """
        # Load silhouettes - support nested structure
        silhouettes = []
        sil_folder = asset_path / "silhouettes"
        base_folder = sil_folder if sil_folder.exists() else asset_path
        
        for view in VIEW_NAMES:
            img_path = base_folder / f"{view}.png"
            img = Image.open(img_path).convert('L')
            img = img.resize((64, 64), Image.NEAREST)
            arr = np.array(img, dtype=np.float32) / 255.0
            silhouettes.append(arr)
        
        silhouettes = np.stack(silhouettes, axis=0)  # (6, 64, 64)
        
        # Load section views if requested and available
        sections = None
        if include_sections or self.load_sections:
            sec_folder = asset_path / "sections"
            if sec_folder.exists():
                section_list = []
                for section_name in SECTION_NAMES:
                    sec_path = sec_folder / f"{section_name}.png"
                    if sec_path.exists():
                        img = Image.open(sec_path).convert('L')
                        img = img.resize((64, 64), Image.NEAREST)
                        arr = np.array(img, dtype=np.float32) / 255.0
                        section_list.append(arr)
                    else:
                        # Section not available, use zeros
                        section_list.append(np.zeros((64, 64), dtype=np.float32))
                
                sections = np.stack(section_list, axis=0)  # (3, 64, 64)
        
        # Load voxels - support both naming conventions
        voxels_path = asset_path / "voxels.npy"
        if not voxels_path.exists():
            voxels_path = asset_path / "voxels_64.npy"
        
        voxels = np.load(voxels_path).astype(np.float32)
        
        # Resize voxels if needed
        if voxels.shape[0] != self.resolution:
            voxels = self._resize_voxels(voxels, self.resolution)
        
        if include_sections:
            return silhouettes, sections, voxels
        else:
            return silhouettes, voxels
    
    def _resize_voxels(self, voxels: np.ndarray, target_res: int) -> np.ndarray:
        """Resize voxel grid to target resolution."""
        import torch.nn.functional as F
        
        voxels_t = torch.from_numpy(voxels).unsqueeze(0).unsqueeze(0)
        voxels_t = F.interpolate(
            voxels_t.float(), 
            size=(target_res, target_res, target_res), 
            mode='nearest'
        )
        return voxels_t.squeeze().numpy()
    
    def __len__(self) -> int:
        return len(self.asset_paths)
    
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Get a sample by index (silhouettes, voxels)."""
        path = self.asset_paths[idx]
        
        if path in self._cache:
            return self._cache[path]
        
        return self._load_asset(path)
    
    def get_sample_with_sections(self, idx: int) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        """
        Get a sample by index including section views.
        
        Returns:
            silhouettes: (6, 64, 64) array
            sections: (3, 64, 64) array or None if not available
            voxels: (D, D, D) array
        """
        path = self.asset_paths[idx]
        return self._load_asset(path, include_sections=True)
    
    def get_random_sample(self, include_sections: bool = False) -> Tuple[np.ndarray, ...]:
        """
        Get a random sample from the dataset.
        
        Args:
            include_sections: If True, return (silhouettes, sections, voxels)
                            If False, return (silhouettes, voxels)
        """
        idx = random.randint(0, len(self) - 1)
        if include_sections:
            return self.get_sample_with_sections(idx)
        return self[idx]
    
    def iter_samples(
        self, 
        shuffle: bool = True,
        include_sections: bool = False
    ) -> Iterator[Tuple[np.ndarray, ...]]:
        """
        Iterate over all samples.
        
        Args:
            shuffle: Whether to shuffle iteration order
            include_sections: Whether to include section views
        """
        indices = list(range(len(self)))
        if shuffle:
            random.shuffle(indices)
        
        for idx in indices:
            if include_sections:
                yield self.get_sample_with_sections(idx)
            else:
                yield self[idx]
    
    def get_batch(
        self, 
        batch_size: int,
        include_sections: bool = False
    ) -> Tuple[np.ndarray, ...]:
        """
        Get a batch of random samples.
        
        Args:
            batch_size: Number of samples to return
            include_sections: Whether to include section views
            
        Returns:
            If include_sections=False: (silhouettes_batch, voxels_batch)
            If include_sections=True: (silhouettes_batch, sections_batch, voxels_batch)
        """
        indices = random.sample(range(len(self)), min(batch_size, len(self)))
        
        silhouettes_batch = []
        sections_batch = []
        voxels_batch = []
        
        for idx in indices:
            if include_sections:
                sil, sec, vox = self.get_sample_with_sections(idx)
                silhouettes_batch.append(sil)
                sections_batch.append(sec if sec is not None else np.zeros((3, 64, 64), dtype=np.float32))
                voxels_batch.append(vox)
            else:
                sil, vox = self[idx]
                silhouettes_batch.append(sil)
                voxels_batch.append(vox)
        
        if include_sections:
            return np.stack(silhouettes_batch), np.stack(sections_batch), np.stack(voxels_batch)
        else:
            return np.stack(silhouettes_batch), np.stack(voxels_batch)
    
    def has_sections(self) -> bool:
        """Check if the dataset contains section views."""
        if len(self.asset_paths) == 0:
            return False
        # Check first asset
        sec_folder = self.asset_paths[0] / "sections"
        return sec_folder.exists()


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def get_default_dataset(**kwargs) -> TAWRADataset:
    """Get dataset with default settings."""
    return TAWRADataset(**kwargs)


def load_single_asset(
    asset_path: str,
    include_sections: bool = False
) -> Tuple[np.ndarray, ...]:
    """
    Load a single asset by path (for inference).
    
    Args:
        asset_path: Path to asset folder
        include_sections: Whether to load section views
        
    Returns:
        If include_sections=False: (silhouettes, voxels)
        If include_sections=True: (silhouettes, sections, voxels)
    """
    path = Path(asset_path)
    
    # Load silhouettes
    sil_folder = path / "silhouettes"
    base_folder = sil_folder if sil_folder.exists() else path
    
    silhouettes = []
    for view in VIEW_NAMES:
        img_path = base_folder / f"{view}.png"
        img = Image.open(img_path).convert('L')
        img = img.resize((64, 64), Image.NEAREST)
        arr = np.array(img, dtype=np.float32) / 255.0
        silhouettes.append(arr)
    
    silhouettes = np.stack(silhouettes, axis=0)
    
    # Load sections if requested
    sections = None
    if include_sections:
        sec_folder = path / "sections"
        if sec_folder.exists():
            section_list = []
            for section_name in SECTION_NAMES:
                sec_path = sec_folder / f"{section_name}.png"
                if sec_path.exists():
                    img = Image.open(sec_path).convert('L')
                    img = img.resize((64, 64), Image.NEAREST)
                    arr = np.array(img, dtype=np.float32) / 255.0
                    section_list.append(arr)
                else:
                    section_list.append(np.zeros((64, 64), dtype=np.float32))
            sections = np.stack(section_list, axis=0)
    
    # Load voxels
    voxels_path = path / "voxels.npy"
    if not voxels_path.exists():
        voxels_path = path / "voxels_64.npy"
    voxels = np.load(voxels_path).astype(np.float32)
    
    if include_sections:
        return silhouettes, sections, voxels
    return silhouettes, voxels


# =============================================================================
# CLI TEST
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test TAWRA Dataset")
    parser.add_argument('--data_dir', type=str, default=None, help="Dataset path")
    args = parser.parse_args()
    
    print("=" * 60)
    print("TAWRA Dataset Test")
    print("=" * 60)
    
    try:
        dataset = TAWRADataset(data_dir=args.data_dir)
        print(f"\n✓ Dataset loaded: {len(dataset)} samples")
        
        sil, vox = dataset.get_random_sample()
        print(f"✓ Sample loaded: silhouettes {sil.shape}, voxels {vox.shape}")
        print(f"✓ Silhouette range: [{sil.min():.2f}, {sil.max():.2f}]")
        print(f"✓ Voxels range: [{vox.min():.2f}, {vox.max():.2f}]")
        print(f"✓ Active voxels: {(vox > 0.5).sum()}")
        
        print("\n✓ All tests passed!")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        sys.exit(1)
