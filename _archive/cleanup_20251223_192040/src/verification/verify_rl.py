"""Verify N1 RL Training Status"""

import json
import torch
import numpy as np
from pathlib import Path
from typing import Dict


def verify_n1_rl():
    """Verify N1 is using RL and has valid trained model."""
    
    print("=" * 70)
    print("N1 VERIFICATION - RL Training Status")
    print("=" * 70)
    
    results = {
        "timestamp": str(Path.cwd()),
        "checks": {}
    }
    
    # Check 1: Code uses RL (PPO)
    print("\n[1/5] Checking N1 uses PPO RL...")
    n1_direct = Path("scripts/train_n1_direct.py")
    if n1_direct.exists():
        content = n1_direct.read_text()
        uses_ppo = "PPO" in content and "ppo_loss" in content
        uses_rl = "Actor" in content and "Critic" in content
        
        results["checks"]["uses_ppo"] = uses_ppo
        results["checks"]["uses_rl"] = uses_rl
        
        if uses_ppo and uses_rl:
            print(f"  ✓ N1 uses PPO RL")
        else:
            print(f"  ✗ N1 may not use proper RL")
    else:
        print(f"  ✗ train_n1_direct.py not found")
    
    # Check 2: Has trained checkpoint
    print("\n[2/5] Checking for trained model...")
    checkpoint_paths = [
        "outputs/n1_direct/n1_final.pt",
        "outputs/n1_optimized/model.pt",
        "checkpoints/n1_best.pt"
    ]
    
    checkpoint_found = None
    for path in checkpoint_paths:
        p = Path(path)
        if p.exists():
            checkpoint_found = p
            size_mb = p.stat().st_size / 1024 / 1024
            print(f"  ✓ Found: {p} ({size_mb:.1f} MB)")
            break
    
    if not checkpoint_found:
        print(f"  ⚠ No checkpoint found. Training needed.")
        results["checks"]["checkpoint_exists"] = False
    else:
        results["checks"]["checkpoint_exists"] = True
        results["checks"]["checkpoint_path"] = str(checkpoint_found)
    
    # Check 3: Verify model architecture
    print("\n[3/5] Verifying N1 architecture...")
    if checkpoint_found:
        try:
            state_dict = torch.load(checkpoint_found, map_location="cpu")
            
            has_cnn = any("conv" in k for k in state_dict.keys())
            has_actor = any("actor" in k for k in state_dict.keys())
            has_critic = any("critic" in k for k in state_dict.keys())
            
            print(f"  - CNN layers: {'✓' if has_cnn else '✗'}")
            print(f"  - Actor network: {'✓' if has_actor else '✗'}")
            print(f"  - Critic network: {'✓' if has_critic else '✗'}")
            
            results["checks"]["architecture"] = {
                "has_cnn": has_cnn,
                "has_actor": has_actor,
                "has_critic": has_critic
            }
            
        except Exception as e:
            print(f"  ✗ Failed to load checkpoint: {e}")
    
    # Check 4: Check training logs
    print("\n[4/5] Checking training history...")
    log_path = Path("outputs/n1_direct/training_log.txt")
    if log_path.exists():
        lines = log_path.read_text().split("\n")
        last_lines = [l for l in lines if l.strip()][-5:]
        print(f"  ✓ Found training log ({len(lines)} lines)")
        print("  Last steps:")
        for line in last_lines:
            print(f"    {line}")
        results["checks"]["has_training_log"] = True
    else:
        print(f"  ⚠ No training log found")
        results["checks"]["has_training_log"] = False
    
    # Check 5: Verify config uses RL hyperparams
    print("\n[5/5] Checking RL hyperparameters...")
    config_keys = ["learning_rate", "gamma", "gae_lambda", "clip_epsilon", "n_epochs"]
    config_found = False
    
    # Check in script
    if n1_direct.exists():
        content = n1_direct.read_text()
        lr_found = "lr:" in content and "3e-4" in content
        gamma_found = "gamma:" in content and "0.99" in content
        
        if lr_found and gamma_found:
            print(f"  ✓ RL hyperparameters configured (lr=3e-4, gamma=0.99)")
            config_found = True
        else:
            print(f"  ⚠ RL hyperparameters may need verification")
    
    results["checks"]["rl_hyperparams"] = config_found
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    all_checks = [v for k, v in results["checks"].items() if isinstance(v, bool)]
    passed = sum(all_checks)
    total = len(all_checks)
    
    print(f"Passed: {passed}/{total} checks")
    
    if passed == total:
        print("✓ N1 is properly configured for RL training")
    else:
        print("⚠ Some checks failed - review above")
    
    return results


def verify_n2_rl():
    """Verify N2 is configured for RL training."""
    
    print("\n" + "=" * 70)
    print("N2 VERIFICATION - RL Configuration")
    print("=" * 70)
    
    results = {
        "timestamp": str(Path.cwd()),
        "checks": {}
    }
    
    # Check 1: N2 script exists and uses RL
    print("\n[1/3] Checking N2 script...")
    n2_script = Path("scripts/train_n2.py")
    if n2_script.exists():
        content = n2_script.read_text()
        uses_rl = "PPO" in content or ("Actor" in content and "Critic" in content)
        print(f"  ✓ N2 script exists")
        if uses_rl:
            print(f"  ✓ N2 uses RL")
            results["checks"]["uses_rl"] = True
        else:
            print(f"  ⚠ N2 may not use RL - needs update")
            results["checks"]["uses_rl"] = False
    else:
        print(f"  ✗ N2 script not found")
        results["checks"]["exists"] = False
    
    # Check 2: N2 can load N1 output
    print("\n[2/3] Checking N2-N1 integration...")
    integration_ok = "n1" in content.lower() or "visual_hull" in content.lower()
    if integration_ok:
        print(f"  ✓ N2 references N1 output")
        results["checks"]["n1_integration"] = True
    else:
        print(f"  ⚠ N2 may not properly integrate with N1")
        results["checks"]["n1_integration"] = False
    
    # Check 3: N2 configured for sculpting
    print("\n[3/3] Checking sculpting configuration...")
    is_sculpting = "sculpture" in content.lower() or "refin" in content.lower() or "sculpt" in content.lower()
    if is_sculpting:
        print(f"  ✓ N2 configured for sculpting/refinement")
        results["checks"]["is_sculpting"] = True
    else:
        print(f"  ⚠ N2 sculpting configuration unclear")
        results["checks"]["is_sculpting"] = False
    
    print("\n" + "=" * 70)
    
    return results


if __name__ == "__main__":
    n1_results = verify_n1_rl()
    n2_results = verify_n2_rl()
    
    # Save results
    output = {
        "n1": n1_results,
        "n2": n2_results,
        "status": "verification_complete"
    }
    
    output_path = Path("outputs/verification/rl_status.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"\n✓ Results saved to {output_path}")
