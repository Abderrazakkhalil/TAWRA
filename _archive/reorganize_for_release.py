#!/usr/bin/env python
"""
TAWRA Project Reorganization Script for Academic Release
==========================================================

This script reorganizes the TAWRA project into a clean, modular structure
suitable for academic publication and release.

Usage:
    python reorganize_for_release.py [--dry-run]
    
Arguments:
    --dry-run    Show what would be moved without actually moving files

Author: TAWRA Team
Date: December 2025
"""

import os
import shutil
import argparse
from pathlib import Path
from datetime import datetime


# =============================================================================
# CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).parent
ARCHIVE_DIR = PROJECT_ROOT / "_archive" / f"cleanup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

# Files/folders to KEEP in their current location (essential)
KEEP_ESSENTIAL = {
    ".gitignore",
    ".venv",
    "requirements.txt",
    "README.md",
}

# Files to move to _archive (deprecated, experimental, temp)
ARCHIVE_PATTERNS = {
    # Root-level scripts to archive
    "scripts": [
        "train_n2_dense.py",
        "train_n2_integrated.py", 
        "visualize_sculpting.py",
        "validate_n1.py",
        "inference.py",
    ],
    # Entire directories to archive
    "dirs_to_archive": [
        "configs",
        "docs",
        "logs",
        "tests",
        "outputs",  # Training outputs - archive but keep viz samples
    ],
    # src subfolders that are deprecated
    "src_deprecated": [
        "src/agents",
        "src/envs", 
        "src/rl",
        "src/verification",
    ],
    # core subfolders to archive
    "core_deprecated": [
        "core/envs",
    ],
}

# Target structure mapping (source -> destination)
STRUCTURE_MAPPING = {
    # Checkpoints
    "models/deployment/n1_best.pt": "checkpoints/release/n1_best.pt",
    "models/deployment/n2_best.pt": "checkpoints/release/n2_best.pt",
    "outputs/n2_final_v2/n2_best.pt": "checkpoints/release/n2_sculpted_best.pt",
    
    # Core geometry (keep and consolidate)
    "core/geometry/visual_hull.py": "src/core/visual_hull.py",
    "core/geometry/projections.py": "src/core/projections.py",
    "core/geometry/transformations.py": "src/core/transformations.py",
    "core/rewards.py": "src/core/rewards.py",
    
    # Utils
    "utils/visualization.py": "src/utils/visualization.py",
    "utils/logger.py": "src/utils/logger.py",
    
    # Data module
    "src/data/dataset.py": "src/data/dataset.py",
}


def create_directory_structure(root: Path, dry_run: bool = False):
    """Create the target directory structure."""
    
    directories = [
        "_archive",
        "checkpoints/release",
        "data/samples",
        "data/processed",
        "src/core",
        "src/models",
        "src/data",
        "src/utils",
        "scripts/evaluation",
        "scripts/training",
    ]
    
    print("\n" + "=" * 70)
    print("CREATING DIRECTORY STRUCTURE")
    print("=" * 70)
    
    for dir_path in directories:
        full_path = root / dir_path
        if not full_path.exists():
            print(f"  [CREATE] {dir_path}/")
            if not dry_run:
                full_path.mkdir(parents=True, exist_ok=True)
        else:
            print(f"  [EXISTS] {dir_path}/")


def archive_deprecated_files(root: Path, dry_run: bool = False):
    """Move deprecated files to archive."""
    
    print("\n" + "=" * 70)
    print("ARCHIVING DEPRECATED FILES")
    print("=" * 70)
    
    if not dry_run:
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    
    archived_count = 0
    
    # Archive specific scripts
    for script in ARCHIVE_PATTERNS["scripts"]:
        src = root / "scripts" / script
        if src.exists():
            dst = ARCHIVE_DIR / "scripts" / script
            print(f"  [ARCHIVE] scripts/{script}")
            if not dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
            archived_count += 1
    
    # Archive entire directories
    for dir_name in ARCHIVE_PATTERNS["dirs_to_archive"]:
        src = root / dir_name
        if src.exists():
            dst = ARCHIVE_DIR / dir_name
            print(f"  [ARCHIVE] {dir_name}/ (entire directory)")
            if not dry_run:
                if dst.exists():
                    shutil.rmtree(str(dst))
                shutil.move(str(src), str(dst))
            archived_count += 1
    
    # Archive deprecated src subfolders
    for subdir in ARCHIVE_PATTERNS["src_deprecated"]:
        src = root / subdir
        if src.exists():
            dst = ARCHIVE_DIR / subdir
            print(f"  [ARCHIVE] {subdir}/")
            if not dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
            archived_count += 1
    
    # Archive deprecated core subfolders
    for subdir in ARCHIVE_PATTERNS["core_deprecated"]:
        src = root / subdir
        if src.exists():
            dst = ARCHIVE_DIR / subdir
            print(f"  [ARCHIVE] {subdir}/")
            if not dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
            archived_count += 1
    
    print(f"\n  Total archived: {archived_count} items")
    return archived_count


def organize_files(root: Path, dry_run: bool = False):
    """Organize files according to target structure."""
    
    print("\n" + "=" * 70)
    print("ORGANIZING FILES TO TARGET STRUCTURE")
    print("=" * 70)
    
    moved_count = 0
    
    for src_rel, dst_rel in STRUCTURE_MAPPING.items():
        src = root / src_rel
        dst = root / dst_rel
        
        if src.exists():
            if src != dst:
                print(f"  [COPY] {src_rel}")
                print(f"      -> {dst_rel}")
                if not dry_run:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(src), str(dst))
                moved_count += 1
        else:
            print(f"  [SKIP] {src_rel} (not found)")
    
    print(f"\n  Total organized: {moved_count} files")
    return moved_count


def reorganize_training_scripts(root: Path, dry_run: bool = False):
    """Move and rename training scripts."""
    
    print("\n" + "=" * 70)
    print("REORGANIZING TRAINING SCRIPTS")
    print("=" * 70)
    
    # N1 training script
    src_n1 = root / "scripts" / "train_n1.py"
    dst_n1 = root / "scripts" / "training" / "train_n1.py"
    
    if src_n1.exists():
        print(f"  [COPY] scripts/train_n1.py -> scripts/training/train_n1.py")
        if not dry_run:
            dst_n1.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(src_n1), str(dst_n1))
    
    # N2 training script (from optimized version)
    src_n2 = root / "scripts" / "train_n2_optimized.py"
    dst_n2 = root / "scripts" / "training" / "train_n2.py"
    
    if src_n2.exists():
        print(f"  [COPY] scripts/train_n2_optimized.py -> scripts/training/train_n2.py")
        if not dry_run:
            dst_n2.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(src_n2), str(dst_n2))
    
    # Evaluate N2 script
    src_eval = root / "scripts" / "evaluate_n2.py"
    dst_eval = root / "scripts" / "evaluation" / "evaluate_n2.py"
    
    if src_eval.exists():
        print(f"  [COPY] scripts/evaluate_n2.py -> scripts/evaluation/evaluate_n2.py")
        if not dry_run:
            dst_eval.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(src_eval), str(dst_eval))


def create_init_files(root: Path, dry_run: bool = False):
    """Create __init__.py files for all Python packages."""
    
    print("\n" + "=" * 70)
    print("CREATING __init__.py FILES")
    print("=" * 70)
    
    packages = [
        "src",
        "src/core",
        "src/models",
        "src/data",
        "src/utils",
        "scripts",
        "scripts/evaluation",
        "scripts/training",
    ]
    
    for pkg in packages:
        init_path = root / pkg / "__init__.py"
        if not init_path.exists():
            print(f"  [CREATE] {pkg}/__init__.py")
            if not dry_run:
                init_path.parent.mkdir(parents=True, exist_ok=True)
                init_path.write_text('"""TAWRA Package."""\n')


def cleanup_pycache(root: Path, dry_run: bool = False):
    """Remove all __pycache__ directories."""
    
    print("\n" + "=" * 70)
    print("CLEANING UP __pycache__ DIRECTORIES")
    print("=" * 70)
    
    count = 0
    for pycache in root.rglob("__pycache__"):
        if pycache.is_dir():
            print(f"  [DELETE] {pycache.relative_to(root)}")
            if not dry_run:
                shutil.rmtree(str(pycache))
            count += 1
    
    print(f"\n  Removed: {count} __pycache__ directories")


def generate_report(root: Path):
    """Generate a summary report of the reorganization."""
    
    print("\n" + "=" * 70)
    print("FINAL STRUCTURE")
    print("=" * 70)
    
    def print_tree(path: Path, prefix: str = "", max_depth: int = 3, current_depth: int = 0):
        if current_depth >= max_depth:
            return
        
        # Skip hidden and virtual environment directories
        if path.name.startswith('.') or path.name == '__pycache__' or path.name == '.venv':
            return
        
        items = sorted(path.iterdir(), key=lambda x: (x.is_file(), x.name))
        
        for i, item in enumerate(items):
            is_last = i == len(items) - 1
            current_prefix = "└── " if is_last else "├── "
            next_prefix = "    " if is_last else "│   "
            
            if item.name.startswith('.') or item.name == '__pycache__' or item.name == '.venv':
                continue
            
            if item.is_dir():
                print(f"{prefix}{current_prefix}{item.name}/")
                print_tree(item, prefix + next_prefix, max_depth, current_depth + 1)
            else:
                print(f"{prefix}{current_prefix}{item.name}")
    
    print_tree(root)


def main():
    parser = argparse.ArgumentParser(description="Reorganize TAWRA project for release")
    parser.add_argument("--dry-run", action="store_true", 
                        help="Show what would be done without making changes")
    args = parser.parse_args()
    
    print("=" * 70)
    print("TAWRA PROJECT REORGANIZATION FOR ACADEMIC RELEASE")
    print("=" * 70)
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Dry Run: {args.dry_run}")
    
    if args.dry_run:
        print("\n*** DRY RUN MODE - No files will be modified ***\n")
    else:
        print("\n*** LIVE MODE - Files will be moved/copied ***\n")
        response = input("Continue? [y/N]: ")
        if response.lower() != 'y':
            print("Aborted.")
            return
    
    # Execute reorganization steps
    create_directory_structure(PROJECT_ROOT, args.dry_run)
    archive_deprecated_files(PROJECT_ROOT, args.dry_run)
    organize_files(PROJECT_ROOT, args.dry_run)
    reorganize_training_scripts(PROJECT_ROOT, args.dry_run)
    create_init_files(PROJECT_ROOT, args.dry_run)
    cleanup_pycache(PROJECT_ROOT, args.dry_run)
    
    if not args.dry_run:
        generate_report(PROJECT_ROOT)
    
    print("\n" + "=" * 70)
    print("REORGANIZATION COMPLETE")
    print("=" * 70)
    
    if args.dry_run:
        print("\nRun without --dry-run to apply changes.")
    else:
        print(f"\nArchived files saved to: {ARCHIVE_DIR}")
        print("\nNext steps:")
        print("  1. Verify the new structure")
        print("  2. Run: python scripts/evaluation/visualize_pipeline.py")
        print("  3. Run: python scripts/evaluation/benchmark_stats.py")


if __name__ == "__main__":
    main()
