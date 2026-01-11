#!/usr/bin/env python3
"""
TAWRA Project Structure Refinement & Verification
=================================================

Refactor project structure and verify N1/N2 RL pipelines.

Usage:
    python refine_project.py --verify-structure
    python refine_project.py --verify-rl
    python refine_project.py --verify-e2e --checkpoint outputs/n1_direct/n1_final.pt
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List
import shutil


class ProjectRefiner:
    """Refine and verify TAWRA project structure."""
    
    def __init__(self, project_root: Path = None):
        if project_root is None:
            project_root = Path(__file__).parent
        
        self.project_root = project_root
        self.src_dir = project_root / "src"
        self.scripts_dir = project_root / "scripts"
        self.outputs_dir = project_root / "outputs"
        
    def verify_structure(self) -> Dict:
        """Verify project structure is properly organized."""
        
        print("=" * 70)
        print("STRUCTURE VERIFICATION")
        print("=" * 70)
        
        results = {"status": "ok", "checks": {}}
        
        # Essential directories
        essential_dirs = [
            "src",
            "src/rl",
            "src/agents",
            "src/verification",
            "scripts",
            "outputs",
            "configs",
            "data"
        ]
        
        print("\n[1] Checking essential directories...")
        for dir_name in essential_dirs:
            dir_path = self.project_root / dir_name
            exists = dir_path.exists()
            status = "✓" if exists else "✗"
            print(f"  {status} {dir_name}")
            results["checks"][f"dir_{dir_name}"] = exists
        
        # Essential Python files
        print("\n[2] Checking core modules...")
        essential_files = [
            "src/__init__.py",
            "src/rl/__init__.py",
            "src/rl/policies.py",
            "src/rl/ppo_trainer.py",
            "src/agents/__init__.py",
            "src/agents/n1_agent.py",
            "src/agents/n2_agent.py",
        ]
        
        for file_name in essential_files:
            file_path = self.project_root / file_name
            exists = file_path.exists()
            status = "✓" if exists else "✗"
            print(f"  {status} {file_name}")
            results["checks"][f"file_{file_name}"] = exists
        
        # Training scripts
        print("\n[3] Checking training scripts...")
        training_scripts = [
            "scripts/train_n1_direct.py",
            "scripts/train_n2.py",
        ]
        
        for script in training_scripts:
            script_path = self.project_root / script
            exists = script_path.exists()
            status = "✓" if exists else "✗"
            print(f"  {status} {script}")
            results["checks"][f"script_{script}"] = exists
        
        # Cleanup check
        print("\n[4] Checking for old/temporary files...")
        temp_patterns = [
            "train_n1_*.py",  # Multiple old versions
            "debug_*.py",
            "*_old.py",
        ]
        
        old_files = []
        for pattern in temp_patterns:
            matches = list(self.scripts_dir.glob(pattern))
            # Exclude main ones
            keep = ["train_n1_direct.py", "train_n2.py"]
            matches = [m for m in matches if m.name not in keep]
            old_files.extend(matches)
        
        if old_files:
            print(f"  ⚠ Found {len(old_files)} old/debug files:")
            for f in old_files:
                print(f"    - {f.name}")
            results["old_files"] = [f.name for f in old_files]
        else:
            print(f"  ✓ No old files found")
        
        # Summary
        all_passed = all(v for k, v in results["checks"].items() if isinstance(v, bool))
        results["status"] = "ok" if all_passed else "needs_fix"
        
        return results
    
    def cleanup_old_files(self, dry_run: bool = True) -> List[str]:
        """Remove old/temporary training scripts."""
        
        print("\n" + "=" * 70)
        print("CLEANUP - Removing old training scripts")
        print("=" * 70)
        
        # Scripts to keep
        keep_scripts = {
            "train_n1_direct.py",  # Current best
            "train_n2.py",
            "hyperparam_search.py",  # Reference
            "__init__.py",
        }
        
        # Scripts to remove
        remove_patterns = [
            "train_n1_*.py",
            "debug_*.py",
            "*_test.py",
        ]
        
        to_remove = []
        for pattern in remove_patterns:
            for file_path in self.scripts_dir.glob(pattern):
                if file_path.name not in keep_scripts:
                    to_remove.append(file_path)
        
        if not to_remove:
            print("  ✓ No files to remove")
            return []
        
        print(f"\n  Found {len(to_remove)} files to remove:")
        removed = []
        
        for file_path in to_remove:
            print(f"    - {file_path.name}")
            
            if not dry_run:
                # Archive instead of delete
                archive_dir = self.project_root / "_archive"
                archive_dir.mkdir(exist_ok=True)
                dest = archive_dir / file_path.name
                shutil.copy2(file_path, dest)
                file_path.unlink()
                removed.append(file_path.name)
                print(f"      → Archived to _archive/")
        
        if dry_run:
            print("\n  (DRY RUN - use --execute to actually remove)")
        else:
            print(f"\n  ✓ Archived {len(removed)} files")
        
        return removed
    
    def print_structure_tree(self):
        """Print project structure as tree."""
        
        print("\n" + "=" * 70)
        print("PROJECT STRUCTURE")
        print("=" * 70)
        
        def print_tree(path, prefix="", max_depth=3, current_depth=0):
            if current_depth >= max_depth:
                return
            
            items = sorted(path.iterdir())
            # Filter out common non-essential dirs
            skip = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"}
            items = [i for i in items if i.name not in skip]
            
            for i, item in enumerate(items):
                is_last = i == len(items) - 1
                current = "└── " if is_last else "├── "
                print(prefix + current + item.name)
                
                if item.is_dir():
                    next_prefix = prefix + ("    " if is_last else "│   ")
                    print_tree(item, next_prefix, max_depth, current_depth + 1)
        
        print(f"\n{self.project_root.name}/")
        print_tree(self.project_root)
    
    def generate_report(self) -> Dict:
        """Generate comprehensive structure report."""
        
        report = {
            "project": "TAWRA",
            "timestamp": str(Path.cwd()),
            "structure_check": self.verify_structure(),
        }
        
        # Count files
        py_files = list(self.src_dir.rglob("*.py"))
        script_files = list(self.scripts_dir.glob("*.py"))
        
        report["file_counts"] = {
            "src_modules": len(py_files),
            "training_scripts": len(script_files),
        }
        
        # RL pipeline status
        report["rl_status"] = {
            "n1_script": (self.scripts_dir / "train_n1_direct.py").exists(),
            "n2_script": (self.scripts_dir / "train_n2.py").exists(),
            "n1_checkpoint": (self.outputs_dir / "n1_direct" / "n1_final.pt").exists(),
        }
        
        return report


def main():
    parser = argparse.ArgumentParser(description="Refine TAWRA project structure")
    parser.add_argument("--verify-structure", action="store_true", help="Verify project structure")
    parser.add_argument("--cleanup", action="store_true", help="Clean up old files")
    parser.add_argument("--execute", action="store_true", help="Actually execute cleanup (not dry-run)")
    parser.add_argument("--report", action="store_true", help="Generate detailed report")
    parser.add_argument("--verify-rl", action="store_true", help="Verify RL implementation")
    
    args = parser.parse_args()
    
    refiner = ProjectRefiner()
    
    if args.verify_structure or not any([args.cleanup, args.report, args.verify_rl]):
        result = refiner.verify_structure()
        refiner.print_structure_tree()
        
        print("\n" + "=" * 70)
        print("SUMMARY")
        print("=" * 70)
        
        checks = result["checks"]
        passed = sum(1 for v in checks.values() if v is True)
        total = len(checks)
        
        print(f"Passed: {passed}/{total} structure checks")
        
        if result["status"] == "ok":
            print("✓ Project structure is properly organized")
        else:
            print("⚠ Some issues found - review above")
    
    if args.cleanup:
        refiner.cleanup_old_files(dry_run=not args.execute)
    
    if args.report:
        report = refiner.generate_report()
        report_path = Path("outputs/verification/project_structure.json")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\n✓ Report saved to {report_path}")
    
    if args.verify_rl:
        from src.verification.verify_rl import verify_n1_rl, verify_n2_rl
        n1_results = verify_n1_rl()
        n2_results = verify_n2_rl()


if __name__ == "__main__":
    main()
