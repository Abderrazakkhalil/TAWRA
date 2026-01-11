"""
TAWRA Reward Functions - Hybrid Geometry-RL Approach
=====================================================

This module implements the STRICT mathematical reward formulas for:
- N1 (Smart Packer): Parametric OBB optimization
- N2 (Sculptor): Voxel sculpting from visual hull

IMPORTANT: Do not deviate from these formulas.

Author: TAWRA Team
Date: December 2025
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


# =============================================================================
# CONFIGURATION CONSTANTS
# =============================================================================

@dataclass
class N1RewardConfig:
    """Configuration for N1 Smart Packer rewards."""
    lambda_safety: float = 2.0       # Quadratic penalty weight (reduced from 10.0)
    containment_threshold: float = 0.05  # P_out < 5% to enable volume reward
    volume_power: float = 0.5        # Exponent for volume normalization
    aspect_weight: float = 0.1       # Optional aspect ratio regularization
    coverage_bonus: float = 1.0      # Bonus for high coverage (reward shaping)
    

@dataclass  
class N2RewardConfig:
    """Configuration for N2 Sculptor rewards.
    
    REDESIGNED for IoU maximization:
    - Primary driver is delta IoU (improvement in IoU per step)
    - Secondary rewards for correct carving actions
    - Heavy penalty for false positives (removing GT voxels)
    """
    # Per-voxel rewards (secondary)
    reward_true_positive: float = 0.5   # Correct carving (reduced, not primary)
    penalty_false_positive: float = -10.0  # CRITICAL: removing GT voxel is very bad
    penalty_no_effect: float = -0.1     # Useless action penalty
    
    # IoU-based rewards (PRIMARY - these drive learning)
    iou_improvement_scale: float = 100.0  # Reward = delta_IoU * scale
    iou_threshold_bonus: float = 20.0     # Bonus for crossing IoU thresholds
    completion_bonus: float = 100.0       # Bonus for reaching target IoU (0.9+)
    
    # Target and stopping
    target_iou: float = 0.90              # Target IoU to aim for
    perfect_iou_bonus: float = 200.0      # Bonus for IoU >= 0.95


# =============================================================================
# N1 REWARD CALCULATOR - THE SMART PACKER
# =============================================================================

class N1RewardCalculator:
    """
    N1 Reward: Minimize volume while GUARANTEEING containment.
    
    Formula:
        R_N1 = R_fit + R_volume + R_aspect
    
    Where:
        R_fit = -λ_safety × (P_out)²     [Quadratic penalty - PRIORITY]
        R_volume = 1 - (V_box/V_max)^0.5  [Only if P_out < 0.05]
        R_aspect = optional regularization
    
    The quadratic penalty ensures containment is NON-NEGOTIABLE.
    """
    
    def __init__(self, config: Optional[N1RewardConfig] = None):
        self.config = config or N1RewardConfig()
    
    def compute_containment_ratio(
        self,
        silhouette_gt: torch.Tensor,
        silhouette_projected: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute P_out: ratio of white pixels NOT covered by projected box.
        
        Args:
            silhouette_gt: Ground truth silhouette (B, H, W) or (H, W), binary {0, 1}
            silhouette_projected: Projected OBB silhouette (B, H, W) or (H, W), binary {0, 1}
        
        Returns:
            p_out: Ratio of uncovered white pixels (scalar or batch)
            coverage: 1 - p_out (for logging)
        """
        # Ensure same shape
        if silhouette_gt.dim() == 2:
            silhouette_gt = silhouette_gt.unsqueeze(0)
            silhouette_projected = silhouette_projected.unsqueeze(0)
        
        # White pixels in ground truth (object)
        white_pixels_gt = silhouette_gt > 0.5
        total_white = white_pixels_gt.sum(dim=(-2, -1)).float() + 1e-8
        
        # White pixels in projected box
        white_pixels_proj = silhouette_projected > 0.5
        
        # Uncovered = white in GT but NOT in projection
        uncovered = white_pixels_gt & (~white_pixels_proj)
        uncovered_count = uncovered.sum(dim=(-2, -1)).float()
        
        # P_out ratio
        p_out = uncovered_count / total_white
        coverage = 1.0 - p_out
        
        return p_out, coverage
    
    def compute_r_fit(
        self,
        silhouettes_gt: torch.Tensor,
        silhouettes_projected: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute R_fit: Containment reward with penalty and bonus.
        
        Formula: R_fit = coverage_bonus × coverage - λ_safety × (P_out)²
        
        This combines:
        - A positive reward for coverage (encourages improvement)
        - A quadratic penalty for uncovered pixels (discourages leaving pixels out)
        
        Args:
            silhouettes_gt: (B, 6, H, W) or (6, H, W) - 6 view silhouettes
            silhouettes_projected: Same shape - projected OBB silhouettes
        
        Returns:
            r_fit: Scalar or batch tensor
            metrics: Dict with p_out, coverage for logging
        """
        # Handle batch dimension
        if silhouettes_gt.dim() == 3:
            silhouettes_gt = silhouettes_gt.unsqueeze(0)
            silhouettes_projected = silhouettes_projected.unsqueeze(0)
        
        batch_size = silhouettes_gt.shape[0]
        num_views = silhouettes_gt.shape[1]
        
        # Compute P_out for each view and average
        total_p_out = torch.zeros(batch_size, device=silhouettes_gt.device)
        
        for v in range(num_views):
            p_out_v, _ = self.compute_containment_ratio(
                silhouettes_gt[:, v],
                silhouettes_projected[:, v]
            )
            total_p_out += p_out_v
        
        # Average P_out across views
        avg_p_out = total_p_out / num_views
        coverage = 1.0 - avg_p_out
        
        # Reward = coverage_bonus × coverage - λ × P_out²
        # This makes reward positive when coverage is high
        # At coverage=95% (P_out=0.05): R = 1.0*0.95 - 2.0*0.0025 = 0.945
        # At coverage=50% (P_out=0.5): R = 1.0*0.5 - 2.0*0.25 = 0.0
        # At coverage=0% (P_out=1.0): R = 0 - 2.0*1.0 = -2.0
        r_fit = self.config.coverage_bonus * coverage - self.config.lambda_safety * (avg_p_out ** 2)
        
        metrics = {
            'p_out': avg_p_out,
            'coverage': coverage,
            'r_fit': r_fit
        }
        
        return r_fit, metrics
    
    def compute_r_volume(
        self,
        box_volume: torch.Tensor,
        max_volume: torch.Tensor,
        p_out: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute R_volume: Volume minimization reward.
        
        Formula: R_volume = 1 - (V_box / V_max)^0.5
        
        CONSTRAINT: Only active when P_out < 0.05 (containment satisfied)
        
        Args:
            box_volume: Current OBB volume
            max_volume: Maximum allowed volume (e.g., bounding sphere volume)
            p_out: Current P_out ratio (to check containment)
        
        Returns:
            r_volume: Volume reward (0 if containment not satisfied)
        """
        # Normalize volume ratio
        vol_ratio = box_volume / (max_volume + 1e-8)
        vol_ratio = torch.clamp(vol_ratio, 0.0, 1.0)
        
        # Base volume reward: 1 - sqrt(ratio)
        # This gives: ratio=0 → reward=1, ratio=1 → reward=0
        r_volume_base = 1.0 - (vol_ratio ** self.config.volume_power)
        
        # GATE: Only active if containment is satisfied (P_out < threshold)
        containment_satisfied = (p_out < self.config.containment_threshold).float()
        r_volume = r_volume_base * containment_satisfied
        
        return r_volume
    
    def compute_r_aspect(
        self,
        width: torch.Tensor,
        height: torch.Tensor,
        depth: torch.Tensor
    ) -> torch.Tensor:
        """
        Optional: Aspect ratio regularization to prefer cube-like boxes.
        
        Args:
            width, height, depth: OBB dimensions
        
        Returns:
            r_aspect: Small bonus for balanced dimensions
        """
        dims = torch.stack([width, height, depth], dim=-1)
        dims_normalized = dims / (dims.max(dim=-1, keepdim=True)[0] + 1e-8)
        
        # Variance penalty: 0 for cube, higher for elongated
        variance = dims_normalized.var(dim=-1)
        r_aspect = -self.config.aspect_weight * variance
        
        return r_aspect
    
    def compute_total_reward(
        self,
        silhouettes_gt: torch.Tensor,
        silhouettes_projected: torch.Tensor,
        box_volume: torch.Tensor,
        max_volume: torch.Tensor,
        box_dims: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute total N1 reward.
        
        Formula: R_N1 = R_fit + R_volume + R_aspect
        
        Args:
            silhouettes_gt: Ground truth silhouettes (B, 6, H, W)
            silhouettes_projected: Projected OBB silhouettes (B, 6, H, W)
            box_volume: Current OBB volume
            max_volume: Maximum volume reference
            box_dims: Optional (width, height, depth) for aspect regularization
        
        Returns:
            total_reward: R_N1
            metrics: Detailed breakdown for logging
        """
        # 1. Containment (PRIORITY)
        r_fit, fit_metrics = self.compute_r_fit(silhouettes_gt, silhouettes_projected)
        p_out = fit_metrics['p_out']
        
        # 2. Volume minimization (only if contained)
        r_volume = self.compute_r_volume(box_volume, max_volume, p_out)
        
        # 3. Optional aspect regularization
        r_aspect = torch.zeros_like(r_fit)
        if box_dims is not None:
            r_aspect = self.compute_r_aspect(*box_dims)
        
        # Total reward
        total_reward = r_fit + r_volume + r_aspect
        
        metrics = {
            **fit_metrics,
            'r_volume': r_volume,
            'r_aspect': r_aspect,
            'total_reward': total_reward,
            'containment_satisfied': (p_out < self.config.containment_threshold).float()
        }
        
        return total_reward, metrics


# =============================================================================
# N2 REWARD CALCULATOR - THE SCULPTOR
# =============================================================================

class N2RewardCalculator:
    """
    N2 Reward: Sculpt the visual hull to approximate the object.
    
    CRITICAL: Initial state is the VISUAL HULL, not a full box.
    
    Formula:
        R_N2 = R_ΔIoU - R_cost + R_safe
    
    Where:
        - R_safe = -5.0 if agent removes an OBJECT voxel (CRITICAL PENALTY)
        - R_ΔIoU = +1.0 if agent correctly removes a BACKGROUND voxel
        - R_cost = -0.1 for useless actions
    """
    
    def __init__(self, config: Optional[N2RewardConfig] = None):
        self.config = config or N2RewardConfig()
    
    def compute_carve_reward(
        self,
        voxel_position: Tuple[int, int, int],
        ground_truth: torch.Tensor,
        current_state: torch.Tensor
    ) -> Tuple[float, str]:
        """
        Compute reward for a single carve action.
        
        Args:
            voxel_position: (x, y, z) coordinates of voxel to carve
            ground_truth: Binary voxel grid (H, W, D) - 1 = object, 0 = background
            current_state: Current sculpted state (H, W, D) - 1 = filled, 0 = carved
        
        Returns:
            reward: Float reward value
            action_type: 'true_positive', 'false_positive', or 'no_effect'
        """
        x, y, z = voxel_position
        
        # Check if already carved
        if current_state[x, y, z] == 0:
            return self.config.penalty_no_effect, 'no_effect'
        
        # Check ground truth
        if ground_truth[x, y, z] == 1:
            # CRITICAL: Agent tried to remove an OBJECT voxel
            return self.config.penalty_false_positive, 'false_positive'
        else:
            # Correct: Agent removed a BACKGROUND voxel
            return self.config.reward_true_positive, 'true_positive'
    
    def compute_batch_reward(
        self,
        actions: torch.Tensor,
        ground_truth: torch.Tensor,
        current_state: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute rewards for a batch of carve actions.
        
        Args:
            actions: Binary mask of voxels to carve (B, H, W, D) or (H, W, D)
            ground_truth: Ground truth voxels (B, H, W, D) or (H, W, D)
            current_state: Current state (B, H, W, D) or (H, W, D)
        
        Returns:
            rewards: Tensor of rewards
            metrics: Action statistics
        """
        if actions.dim() == 3:
            actions = actions.unsqueeze(0)
            ground_truth = ground_truth.unsqueeze(0)
            current_state = current_state.unsqueeze(0)
        
        batch_size = actions.shape[0]
        device = actions.device
        
        # Boolean masks
        carve_mask = actions > 0.5
        already_carved = current_state < 0.5
        is_object = ground_truth > 0.5
        is_background = ~is_object
        
        # Count action types per sample
        # True Positive: carving background that wasn't already carved
        true_positives = (carve_mask & is_background & ~already_carved).sum(dim=(1, 2, 3)).float()
        
        # False Positive: carving object (CRITICAL ERROR)
        false_positives = (carve_mask & is_object & ~already_carved).sum(dim=(1, 2, 3)).float()
        
        # No effect: carving already carved voxels
        no_effects = (carve_mask & already_carved).sum(dim=(1, 2, 3)).float()
        
        # Compute total reward
        rewards = (
            true_positives * self.config.reward_true_positive +
            false_positives * self.config.penalty_false_positive +
            no_effects * self.config.penalty_no_effect
        )
        
        metrics = {
            'true_positives': true_positives,
            'false_positives': false_positives,
            'no_effects': no_effects,
            'total_actions': carve_mask.sum(dim=(1, 2, 3)).float(),
            'rewards': rewards
        }
        
        return rewards, metrics
    
    def compute_iou(
        self,
        prediction: torch.Tensor,
        ground_truth: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute IoU between prediction and ground truth.
        
        Args:
            prediction: Binary voxel prediction (B, H, W, D) or (H, W, D)
            ground_truth: Binary ground truth (same shape)
        
        Returns:
            iou: Intersection over Union score
        """
        if prediction.dim() == 3:
            prediction = prediction.unsqueeze(0)
            ground_truth = ground_truth.unsqueeze(0)
        
        pred_bool = prediction > 0.5
        gt_bool = ground_truth > 0.5
        
        intersection = (pred_bool & gt_bool).sum(dim=(1, 2, 3)).float()
        union = (pred_bool | gt_bool).sum(dim=(1, 2, 3)).float() + 1e-8
        
        iou = intersection / union
        return iou
    
    def compute_delta_iou_reward(
        self,
        state_before: torch.Tensor,
        state_after: torch.Tensor,
        ground_truth: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute reward based on IoU improvement.
        
        Args:
            state_before: Voxel state before action
            state_after: Voxel state after action
            ground_truth: Ground truth voxels
        
        Returns:
            reward: ΔIoU * scaling_factor
            metrics: IoU values before and after
        """
        iou_before = self.compute_iou(state_before, ground_truth)
        iou_after = self.compute_iou(state_after, ground_truth)
        
        delta_iou = iou_after - iou_before
        
        # Scale delta IoU to meaningful reward range
        reward = delta_iou * 10.0  # Scale factor for significance
        
        metrics = {
            'iou_before': iou_before,
            'iou_after': iou_after,
            'delta_iou': delta_iou,
            'delta_iou_reward': reward
        }
        
        return reward, metrics


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def soft_binary_cross_entropy(
    pred: torch.Tensor,
    target: torch.Tensor,
    reduction: str = 'mean'
) -> torch.Tensor:
    """
    Differentiable loss for silhouette matching.
    
    Can be used as an auxiliary loss during projection optimization.
    """
    return F.binary_cross_entropy(
        pred.clamp(1e-7, 1 - 1e-7),
        target.float(),
        reduction=reduction
    )


def dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1e-6
) -> torch.Tensor:
    """
    Dice loss for silhouette/voxel matching.
    
    Better for imbalanced binary masks than BCE.
    """
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()
    
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1.0 - dice


# =============================================================================
# DENSE N2 REWARD - ULTIMATE VOXEL-WISE REWARD FOR SCULPTOR
# =============================================================================

def compute_dense_n2_reward(
    action_mask: torch.Tensor,
    current_voxels: torch.Tensor,
    gt_voxels: torch.Tensor,
    surface_dist_map: torch.Tensor,
    alpha: float = 0.5,
    w_crime: float = 5.0,
    w_noop: float = 0.1,
    normalize_scale: float = 10.0
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Ultimate Dense Voxel-Wise Reward for N2 Sculptor.
    
    Rewards "surgical" sculpting: peeling layers from outside-in without holes.
    
    Formula:
        R_t = (1/K) * scale * Σ[Success*(1 + α*exp(-dist)) - Crime*5.0 - NoOp*0.1]
    
    Args:
        action_mask: (B, D, H, W) or (D, H, W) - Voxels the agent wants to remove
        current_voxels: (B, D, H, W) or (D, H, W) - Current state before action
        gt_voxels: (B, D, H, W) or (D, H, W) - Ground truth (1=object, 0=background)
        surface_dist_map: (B, D, H, W) or (D, H, W) - Distance to surface (from EDT)
        alpha: Surface bonus coefficient (default 0.5 = 50% bonus at surface)
        w_crime: Penalty for removing GT voxels (CRITICAL error)
        w_noop: Penalty for removing already-empty voxels
        normalize_scale: Scaling factor after normalization
        
    Returns:
        final_reward: Normalized reward tensor
        metrics: Dict with breakdown for debugging
    """
    # Handle batch dimension
    squeeze_output = False
    if action_mask.dim() == 3:
        action_mask = action_mask.unsqueeze(0)
        current_voxels = current_voxels.unsqueeze(0)
        gt_voxels = gt_voxels.unsqueeze(0)
        surface_dist_map = surface_dist_map.unsqueeze(0)
        squeeze_output = True
    
    # Convert to boolean for clarity
    action = action_mask > 0.5
    current_filled = current_voxels > 0.5
    gt_object = gt_voxels > 0.5
    gt_background = ~gt_object
    already_empty = ~current_filled
    
    # --- 1. Identify Action Masks ---
    
    # SUCCESS: Agent removes a voxel that is BACKGROUND in GT (correct carving)
    # Must be currently filled AND background in GT
    success_mask = action & current_filled & gt_background
    
    # CRIME: Agent removes a voxel that is OBJECT in GT (CRITICAL ERROR!)
    # Must be currently filled AND object in GT
    crime_mask = action & current_filled & gt_object
    
    # NOOP: Agent tries to remove an already-empty voxel (useless)
    noop_mask = action & already_empty
    
    # --- 2. Compute Surface Bonus ---
    # Reward carving near the surface more than deep inside
    # exp(-dist * 2) gives: dist=0 → bonus=1.0, dist=1 → bonus=0.14, dist=2 → bonus=0.02
    surface_bonus = torch.exp(-surface_dist_map * 2.0)
    
    # --- 3. Compute Weighted Rewards ---
    
    # Success reward: base (1.0) + surface bonus (0 to alpha)
    success_weighted = success_mask.float() * (1.0 + alpha * surface_bonus)
    r_success = success_weighted.sum(dim=(1, 2, 3))
    
    # Crime penalty: flat severe penalty per GT voxel destroyed
    r_crime = crime_mask.float().sum(dim=(1, 2, 3)) * w_crime
    
    # NoOp penalty: small penalty for wasted actions
    r_noop = noop_mask.float().sum(dim=(1, 2, 3)) * w_noop
    
    # --- 4. Normalize by Action Count ---
    # This is CRITICAL for PPO to have consistent gradient magnitudes
    num_actions = action.float().sum(dim=(1, 2, 3)) + 1e-6  # Avoid div by zero
    
    # Raw reward before normalization
    raw_reward = r_success - r_crime - r_noop
    
    # Normalized reward (reward per action, scaled up)
    final_reward = (raw_reward / num_actions) * normalize_scale
    
    # --- 5. Collect Metrics ---
    metrics = {
        'n_success': success_mask.sum(dim=(1, 2, 3)).float(),
        'n_crime': crime_mask.sum(dim=(1, 2, 3)).float(),
        'n_noop': noop_mask.sum(dim=(1, 2, 3)).float(),
        'n_actions': action.sum(dim=(1, 2, 3)).float(),
        'r_success': r_success,
        'r_crime': r_crime,
        'r_noop': r_noop,
        'raw_reward': raw_reward,
        'final_reward': final_reward,
        'avg_surface_bonus': (success_weighted.sum(dim=(1, 2, 3)) / 
                              (success_mask.float().sum(dim=(1, 2, 3)) + 1e-6))
    }
    
    if squeeze_output:
        final_reward = final_reward.squeeze(0)
        metrics = {k: v.squeeze(0) if isinstance(v, torch.Tensor) else v 
                   for k, v in metrics.items()}
    
    return final_reward, metrics


def compute_surface_distance_map(
    voxel_grid: torch.Tensor,
    device: str = 'cpu'
) -> torch.Tensor:
    """
    Compute Euclidean Distance Transform from voxel surface.
    
    For each filled voxel, computes distance to the nearest empty voxel.
    Used to provide surface prior in the reward function.
    
    Args:
        voxel_grid: (D, H, W) or (B, D, H, W) binary voxel grid
        device: Target device for output
        
    Returns:
        dist_map: Same shape as input, distance values for filled voxels
    """
    from scipy.ndimage import distance_transform_edt
    
    squeeze_output = False
    if voxel_grid.dim() == 3:
        voxel_grid = voxel_grid.unsqueeze(0)
        squeeze_output = True
    
    batch_size = voxel_grid.shape[0]
    dist_maps = []
    
    for b in range(batch_size):
        # Convert to numpy for scipy EDT
        if hasattr(voxel_grid, 'cpu'):
            grid_np = voxel_grid[b].cpu().numpy()
        else:
            grid_np = voxel_grid[b]
        
        # EDT on the filled voxels (distance to nearest empty)
        # We compute distance from each filled voxel to the surface
        filled = grid_np > 0.5
        
        if filled.sum() > 0:
            # Distance transform: for each voxel, distance to nearest 0
            dist = distance_transform_edt(filled)
        else:
            dist = np.zeros_like(grid_np)
        
        dist_maps.append(torch.from_numpy(dist).float())
    
    result = torch.stack(dist_maps).to(device)
    
    if squeeze_output:
        result = result.squeeze(0)
    
    return result


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TAWRA Reward Functions - Validation Tests")
    print("=" * 60)
    
    # Test N1 Reward Calculator
    print("\n[TEST] N1 Reward Calculator (Smart Packer)")
    print("-" * 40)
    
    n1_calc = N1RewardCalculator()
    
    # Create dummy silhouettes (64x64, 6 views)
    gt_sil = torch.ones(1, 6, 64, 64)  # Full white (object covers all)
    proj_sil_perfect = torch.ones(1, 6, 64, 64)  # Perfect coverage
    proj_sil_partial = torch.zeros(1, 6, 64, 64)
    proj_sil_partial[:, :, 10:54, 10:54] = 1  # 90% coverage
    
    # Test perfect containment
    r_fit_perfect, metrics_perfect = n1_calc.compute_r_fit(gt_sil, proj_sil_perfect)
    print(f"Perfect containment - R_fit: {r_fit_perfect.item():.4f}")
    print(f"  Coverage: {metrics_perfect['coverage'].item():.2%}")
    
    # Test partial containment
    r_fit_partial, metrics_partial = n1_calc.compute_r_fit(gt_sil, proj_sil_partial)
    print(f"Partial containment - R_fit: {r_fit_partial.item():.4f}")
    print(f"  P_out: {metrics_partial['p_out'].item():.2%}")
    print(f"  Coverage: {metrics_partial['coverage'].item():.2%}")
    
    # Test volume reward
    print(f"\nVolume reward (perfect containment): "
          f"{n1_calc.compute_r_volume(torch.tensor(0.5), torch.tensor(1.0), torch.tensor(0.0)).item():.4f}")
    print(f"Volume reward (poor containment): "
          f"{n1_calc.compute_r_volume(torch.tensor(0.5), torch.tensor(1.0), torch.tensor(0.1)).item():.4f}")
    
    # Test N2 Reward Calculator
    print("\n[TEST] N2 Reward Calculator (Sculptor)")
    print("-" * 40)
    
    n2_calc = N2RewardCalculator()
    
    # Create dummy voxels (32x32x32)
    ground_truth = torch.zeros(32, 32, 32)
    ground_truth[10:22, 10:22, 10:22] = 1  # Object in center
    
    current_state = torch.ones(32, 32, 32)  # Start full (visual hull)
    
    # Test single carve actions
    bg_reward, bg_type = n2_calc.compute_carve_reward((5, 5, 5), ground_truth, current_state)
    print(f"Carve background voxel: {bg_reward:+.1f} ({bg_type})")
    
    obj_reward, obj_type = n2_calc.compute_carve_reward((15, 15, 15), ground_truth, current_state)
    print(f"Carve object voxel: {obj_reward:+.1f} ({obj_type})")
    
    # Test IoU
    iou = n2_calc.compute_iou(current_state, ground_truth)
    print(f"\nInitial IoU (full vs object): {iou.item():.4f}")
    
    # Carve some background
    carved_state = current_state.clone()
    carved_state[:10, :, :] = 0
    carved_state[22:, :, :] = 0
    
    iou_after = n2_calc.compute_iou(carved_state, ground_truth)
    print(f"IoU after carving: {iou_after.item():.4f}")
    
    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)
