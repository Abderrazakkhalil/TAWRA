#!/usr/bin/env python
"""
URGENT: Model Recovery Script
==============================
Scans _archive/ and checkpoints/ for all .pt/.pth files.
Identifies the best model based on size, date, and filename heuristics.
"""

import os
import shutil
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent

def scan_checkpoints():
    """Scan all checkpoint files and report details."""
    
    print("=" * 80)
    print("MODEL RECOVERY SCAN")
    print("=" * 80)
    
    # Directories to scan
    scan_dirs = [
        PROJECT_ROOT / "_archive",
        PROJECT_ROOT / "checkpoints",
        PROJECT_ROOT / "models",
        PROJECT_ROOT / "outputs",
    ]
    
    all_files = []
    
    for scan_dir in scan_dirs:
        if not scan_dir.exists():
            continue
        
        # Recursively find all .pt and .pth files
        for ext in ['*.pt', '*.pth']:
            for f in scan_dir.rglob(ext):
                stat = f.stat()
                all_files.append({
                    'path': f,
                    'size_mb': stat.st_size / (1024 * 1024),
                    'modified': datetime.fromtimestamp(stat.st_mtime),
                    'name': f.name,
                    'rel_path': str(f.relative_to(PROJECT_ROOT))
                })
    
    # Sort by modification date (newest first)
    all_files.sort(key=lambda x: x['modified'], reverse=True)
    
    print(f"\nFound {len(all_files)} checkpoint files:\n")
    print(f"{'File':<60} {'Size (MB)':<12} {'Modified':<20}")
    print("-" * 92)
    
    n2_candidates = []
    n1_candidates = []
    
    for f in all_files:
        # Highlight promising files
        is_promising = any(k in f['name'].lower() for k in ['best', 'final', 'iou', 'optimized'])
        is_n2 = 'n2' in f['name'].lower() or 'n2' in f['rel_path'].lower()
        is_n1 = 'n1' in f['name'].lower() or 'n1' in f['rel_path'].lower()
        
        marker = ""
        if is_promising:
            marker = " ⭐ CANDIDATE"
        if f['size_mb'] > 1.0:
            marker += " [LARGE]"
        
        print(f"{f['rel_path']:<60} {f['size_mb']:<12.2f} {f['modified'].strftime('%Y-%m-%d %H:%M'):<20}{marker}")
        
        if is_n2:
            n2_candidates.append(f)
        if is_n1:
            n1_candidates.append(f)
    
    print("\n" + "=" * 80)
    print("N2 CANDIDATES (sorted by size, descending):")
    print("=" * 80)
    
    n2_candidates.sort(key=lambda x: x['size_mb'], reverse=True)
    for i, f in enumerate(n2_candidates[:10]):
        print(f"  [{i+1}] {f['rel_path']:<55} {f['size_mb']:.2f} MB  {f['modified'].strftime('%Y-%m-%d %H:%M')}")
    
    print("\n" + "=" * 80)
    print("N1 CANDIDATES (sorted by size, descending):")
    print("=" * 80)
    
    n1_candidates.sort(key=lambda x: x['size_mb'], reverse=True)
    for i, f in enumerate(n1_candidates[:10]):
        print(f"  [{i+1}] {f['rel_path']:<55} {f['size_mb']:.2f} MB  {f['modified'].strftime('%Y-%m-%d %H:%M')}")
    
    # Auto-select best N2 candidate
    print("\n" + "=" * 80)
    print("AUTO-RECOVERY ANALYSIS")
    print("=" * 80)
    
    # Current broken model
    current_n2 = PROJECT_ROOT / "checkpoints" / "release" / "n2_best.pt"
    if current_n2.exists():
        current_size = current_n2.stat().st_size / (1024 * 1024)
        print(f"\nCurrent model: {current_n2}")
        print(f"Current size:  {current_size:.2f} MB")
    
    # Find best candidate (largest file with 'best' or 'final' in name, or just largest)
    best_n2 = None
    for f in n2_candidates:
        # Skip the current broken one
        if f['path'] == current_n2:
            continue
        # Prefer files with 'best', 'final', 'iou' in name
        if any(k in f['name'].lower() for k in ['best', 'final', 'iou']):
            best_n2 = f
            break
    
    # If no named candidate, use largest
    if best_n2 is None and n2_candidates:
        for f in n2_candidates:
            if f['path'] != current_n2:
                best_n2 = f
                break
    
    if best_n2:
        print(f"\n🎯 RECOMMENDED N2 MODEL:")
        print(f"   Path: {best_n2['rel_path']}")
        print(f"   Size: {best_n2['size_mb']:.2f} MB")
        print(f"   Date: {best_n2['modified']}")
        
        # Copy to recovery location
        recovery_path = PROJECT_ROOT / "checkpoints" / "release" / "n2_best_recovered.pt"
        recovery_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_n2['path'], recovery_path)
        print(f"\n✅ COPIED TO: {recovery_path}")
    else:
        print("\n❌ No suitable N2 candidate found!")
    
    # Same for N1
    best_n1 = None
    current_n1 = PROJECT_ROOT / "checkpoints" / "release" / "n1_best.pt"
    for f in n1_candidates:
        if f['path'] != current_n1:
            if any(k in f['name'].lower() for k in ['best', 'final']):
                best_n1 = f
                break
    if best_n1 is None and n1_candidates:
        for f in n1_candidates:
            if f['path'] != current_n1:
                best_n1 = f
                break
    
    if best_n1:
        print(f"\n🎯 RECOMMENDED N1 MODEL:")
        print(f"   Path: {best_n1['rel_path']}")
        print(f"   Size: {best_n1['size_mb']:.2f} MB")
        
        recovery_path_n1 = PROJECT_ROOT / "checkpoints" / "release" / "n1_best_recovered.pt"
        shutil.copy2(best_n1['path'], recovery_path_n1)
        print(f"\n✅ COPIED TO: {recovery_path_n1}")
    
    return best_n2, best_n1


if __name__ == "__main__":
    scan_checkpoints()
