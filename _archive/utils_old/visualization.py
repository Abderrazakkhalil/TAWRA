"""
TAWRA Visualization Utilities
=============================

Mandatory visualization module for 3D voxel display.

This module contains the REQUIRED visualiser_voxels function as specified
in the project requirements. No other 3D visualization library is allowed.

Author: TAWRA Team
Date: December 2025
"""

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from typing import Optional, Tuple, List
import os


def visualiser_voxels(grille, titre="Mon Objet Voxel"):
    """
    Fonction utilitaire pour afficher une grille 3D.
    Seuls les voxels 'remplis' (1) sont affichés.
    
    Args:
        grille: numpy array ou torch tensor (H, W, D) binaire
        titre: str
    """
    # Conversion tensor -> numpy si nécessaire
    if hasattr(grille, 'cpu'):
        grille = grille.cpu().numpy()
        
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    # On dessine les voxels
    # filled=grille signifie : dessine un cube là où grille == 1 (True)
    ax.voxels(grille, edgecolor='k', alpha=0.7)

    ax.set_title(titre)
    ax.set_xlabel('X (Largeur)')
    ax.set_ylabel('Y (Profondeur)')
    ax.set_zlabel('Z (Hauteur)')
    plt.show()


def visualiser_voxels_comparison(
    grille1, 
    grille2, 
    titre1="Objet 1", 
    titre2="Objet 2",
    suptitle="Comparaison"
):
    """
    Affiche deux grilles voxel côte à côte pour comparaison.
    
    Args:
        grille1: numpy array ou torch tensor (H, W, D) binaire
        grille2: numpy array ou torch tensor (H, W, D) binaire
        titre1: Titre du premier objet
        titre2: Titre du second objet
        suptitle: Titre global
    """
    # Conversion tensor -> numpy si nécessaire
    if hasattr(grille1, 'cpu'):
        grille1 = grille1.cpu().numpy()
    if hasattr(grille2, 'cpu'):
        grille2 = grille2.cpu().numpy()
    
    fig = plt.figure(figsize=(14, 6))
    
    # Premier objet
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.voxels(grille1, edgecolor='k', alpha=0.7, facecolors='blue')
    ax1.set_title(titre1)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    
    # Deuxième objet
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.voxels(grille2, edgecolor='k', alpha=0.7, facecolors='green')
    ax2.set_title(titre2)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    
    plt.suptitle(suptitle, fontsize=14)
    plt.tight_layout()
    plt.show()


def visualiser_voxels_overlay(
    ground_truth,
    prediction,
    titre="Superposition GT vs Prediction"
):
    """
    Affiche les voxels avec superposition:
    - Vert: True Positive (GT ∩ Prediction)
    - Rouge: False Positive (Prediction - GT)
    - Bleu: False Negative (GT - Prediction)
    
    Args:
        ground_truth: (H, W, D) binaire
        prediction: (H, W, D) binaire
        titre: Titre du graphique
    """
    if hasattr(ground_truth, 'cpu'):
        ground_truth = ground_truth.cpu().numpy()
    if hasattr(prediction, 'cpu'):
        prediction = prediction.cpu().numpy()
    
    gt = ground_truth > 0.5
    pred = prediction > 0.5
    
    # Compute categories
    true_positive = gt & pred
    false_positive = pred & ~gt
    false_negative = gt & ~pred
    
    # Create color array
    colors = np.zeros(gt.shape + (4,))  # RGBA
    
    # Green for TP
    colors[true_positive] = [0, 0.8, 0, 0.7]
    
    # Red for FP
    colors[false_positive] = [0.8, 0, 0, 0.7]
    
    # Blue for FN
    colors[false_negative] = [0, 0, 0.8, 0.7]
    
    # Combined mask
    combined = true_positive | false_positive | false_negative
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    ax.voxels(combined, facecolors=colors, edgecolor='k', linewidth=0.1)
    
    ax.set_title(titre)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', label='True Positive'),
        Patch(facecolor='red', label='False Positive'),
        Patch(facecolor='blue', label='False Negative')
    ]
    ax.legend(handles=legend_elements, loc='upper left')
    
    plt.tight_layout()
    plt.show()


def visualiser_silhouettes(
    silhouettes,
    titres: Optional[List[str]] = None,
    suptitle: str = "6-View Silhouettes"
):
    """
    Affiche les 6 silhouettes (vues orthographiques).
    
    Args:
        silhouettes: (6, H, W) array ou tensor
        titres: Liste de 6 titres (défaut: noms des vues)
        suptitle: Titre global
    """
    if hasattr(silhouettes, 'cpu'):
        silhouettes = silhouettes.cpu().numpy()
    
    if titres is None:
        titres = ['Front (+Z)', 'Back (-Z)', 'Left (-X)', 
                  'Right (+X)', 'Top (+Y)', 'Bottom (-Y)']
    
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()
    
    for i, (ax, titre) in enumerate(zip(axes, titres)):
        ax.imshow(silhouettes[i], cmap='gray', vmin=0, vmax=1)
        ax.set_title(titre)
        ax.axis('off')
    
    plt.suptitle(suptitle, fontsize=14)
    plt.tight_layout()
    plt.show()


def visualiser_silhouettes_comparison(
    silhouettes_gt,
    silhouettes_pred,
    suptitle: str = "GT vs Projected Silhouettes"
):
    """
    Compare ground truth and predicted silhouettes.
    
    Shows difference highlighting uncovered regions (for R_fit debugging).
    
    Args:
        silhouettes_gt: (6, H, W) ground truth
        silhouettes_pred: (6, H, W) projected OBB
        suptitle: Title
    """
    if hasattr(silhouettes_gt, 'cpu'):
        silhouettes_gt = silhouettes_gt.cpu().numpy()
    if hasattr(silhouettes_pred, 'cpu'):
        silhouettes_pred = silhouettes_pred.cpu().numpy()
    
    view_names = ['Front', 'Back', 'Left', 'Right', 'Top', 'Bottom']
    
    fig, axes = plt.subplots(3, 6, figsize=(18, 9))
    
    for i, name in enumerate(view_names):
        # GT
        axes[0, i].imshow(silhouettes_gt[i], cmap='gray', vmin=0, vmax=1)
        axes[0, i].set_title(f'{name} - GT')
        axes[0, i].axis('off')
        
        # Predicted
        axes[1, i].imshow(silhouettes_pred[i], cmap='gray', vmin=0, vmax=1)
        axes[1, i].set_title(f'{name} - Pred')
        axes[1, i].axis('off')
        
        # Difference (RGB overlay)
        diff = np.zeros((silhouettes_gt.shape[1], silhouettes_gt.shape[2], 3))
        gt = silhouettes_gt[i] > 0.5
        pred = silhouettes_pred[i] > 0.5
        
        # Green = covered (GT ∩ Pred)
        diff[gt & pred] = [0, 1, 0]
        # Red = uncovered (GT - Pred) - This is what causes R_fit penalty!
        diff[gt & ~pred] = [1, 0, 0]
        # Blue = over-extended (Pred - GT)
        diff[~gt & pred] = [0, 0, 1]
        
        axes[2, i].imshow(diff)
        axes[2, i].set_title(f'{name} - Diff')
        axes[2, i].axis('off')
    
    # Legend
    fig.text(0.15, 0.02, '🟢 Covered (OK)', fontsize=10, ha='center')
    fig.text(0.50, 0.02, '🔴 Uncovered (P_out penalty!)', fontsize=10, ha='center')
    fig.text(0.85, 0.02, '🔵 Over-extended', fontsize=10, ha='center')
    
    plt.suptitle(suptitle, fontsize=14)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.show()


# =============================================================================
# N2 DIAGNOSTIC SLICE VISUALIZATION
# =============================================================================

def visualize_n2_slices(
    gt_voxels: np.ndarray,
    current_state: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "N2 Sculptor Diagnostic",
    slice_indices: Optional[Tuple[int, int, int]] = None
):
    """
    Generate diagnostic slice visualization for N2 Sculptor debugging.
    
    Creates a 3x3 grid showing middle slices in XY, XZ, YZ planes:
    - Row 1: Ground Truth (Black/White)
    - Row 2: Current Agent State (Black/White)  
    - Row 3: Error Map (TP=Green, FN=Red, FP=Blue)
    
    Args:
        gt_voxels: (D, H, W) Ground truth voxel grid
        current_state: (D, H, W) Current agent sculpted state
        save_path: Path to save PNG (None = display)
        title: Figure title
        slice_indices: Optional (x, y, z) indices for slices. Default = center.
        
    Returns:
        fig: matplotlib Figure object (if not saved)
    """
    # Convert tensors to numpy
    if hasattr(gt_voxels, 'cpu'):
        gt_voxels = gt_voxels.cpu().numpy()
    if hasattr(current_state, 'cpu'):
        current_state = current_state.cpu().numpy()
    
    gt = gt_voxels > 0.5
    pred = current_state > 0.5
    
    D, H, W = gt.shape
    
    # Default: center slices
    if slice_indices is None:
        sx, sy, sz = D // 2, H // 2, W // 2
    else:
        sx, sy, sz = slice_indices
    
    # Extract slices for each plane
    # XY plane (slice along Z) - top-down view
    gt_xy = gt[:, :, sz]
    pred_xy = pred[:, :, sz]
    
    # XZ plane (slice along Y) - front view  
    gt_xz = gt[:, sy, :]
    pred_xz = pred[:, sy, :]
    
    # YZ plane (slice along X) - side view
    gt_yz = gt[sx, :, :]
    pred_yz = pred[sx, :, :]
    
    def make_error_map(gt_slice, pred_slice):
        """Create RGB error map: Green=TP, Red=FN, Blue=FP"""
        error_map = np.zeros((*gt_slice.shape, 3))
        
        # True Positive: In GT AND in Prediction (correct keep)
        tp = gt_slice & pred_slice
        error_map[tp] = [0.2, 0.8, 0.2]  # Green
        
        # False Negative: In GT but NOT in Prediction (overcarved - BAD!)
        fn = gt_slice & ~pred_slice
        error_map[fn] = [0.9, 0.1, 0.1]  # Red
        
        # False Positive: NOT in GT but in Prediction (needs carving)
        fp = ~gt_slice & pred_slice
        error_map[fp] = [0.2, 0.4, 0.9]  # Blue
        
        return error_map
    
    error_xy = make_error_map(gt_xy, pred_xy)
    error_xz = make_error_map(gt_xz, pred_xz)
    error_yz = make_error_map(gt_yz, pred_yz)
    
    # Create figure: 3 rows x 3 columns
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    
    # Column titles
    col_titles = [f'XY Plane (z={sz})', f'XZ Plane (y={sy})', f'YZ Plane (x={sx})']
    row_titles = ['Ground Truth', 'Current State', 'Error Map']
    
    # Row 1: Ground Truth
    axes[0, 0].imshow(gt_xy.T, cmap='gray', origin='lower', vmin=0, vmax=1)
    axes[0, 1].imshow(gt_xz.T, cmap='gray', origin='lower', vmin=0, vmax=1)
    axes[0, 2].imshow(gt_yz.T, cmap='gray', origin='lower', vmin=0, vmax=1)
    
    # Row 2: Current State
    axes[1, 0].imshow(pred_xy.T, cmap='gray', origin='lower', vmin=0, vmax=1)
    axes[1, 1].imshow(pred_xz.T, cmap='gray', origin='lower', vmin=0, vmax=1)
    axes[1, 2].imshow(pred_yz.T, cmap='gray', origin='lower', vmin=0, vmax=1)
    
    # Row 3: Error Map
    axes[2, 0].imshow(np.transpose(error_xy, (1, 0, 2)), origin='lower')
    axes[2, 1].imshow(np.transpose(error_xz, (1, 0, 2)), origin='lower')
    axes[2, 2].imshow(np.transpose(error_yz, (1, 0, 2)), origin='lower')
    
    # Labels
    for j, col_title in enumerate(col_titles):
        axes[0, j].set_title(col_title, fontsize=11, fontweight='bold')
    
    for i, row_title in enumerate(row_titles):
        axes[i, 0].set_ylabel(row_title, fontsize=11, fontweight='bold')
    
    # Remove ticks
    for ax in axes.flatten():
        ax.set_xticks([])
        ax.set_yticks([])
    
    # Compute metrics
    tp = (gt & pred).sum()
    fn = (gt & ~pred).sum()  # Overcarved (CRITICAL)
    fp = (~gt & pred).sum()  # Needs carving
    tn = (~gt & ~pred).sum()
    
    iou = tp / (tp + fn + fp + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)  # Low recall = too much carving
    
    # Legend and stats
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#33CC33', label=f'Correct (TP): {tp}'),
        Patch(facecolor='#E61919', label=f'Overcarved (FN): {fn}'),
        Patch(facecolor='#3366E6', label=f'To Carve (FP): {fp}'),
    ]
    
    fig.legend(handles=legend_elements, loc='lower center', ncol=3, fontsize=10,
               bbox_to_anchor=(0.5, 0.02))
    
    stats_text = f'IoU: {iou:.3f} | Precision: {precision:.3f} | Recall: {recall:.3f}'
    fig.text(0.5, 0.96, stats_text, ha='center', fontsize=12, fontweight='bold')
    
    plt.suptitle(title, fontsize=14, y=0.99)
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"[VIZ] Saved diagnostic slice to: {save_path}")
        return None
    else:
        plt.show()
        return fig


def visualize_n2_training_progress(
    gt_voxels: np.ndarray,
    states_history: List[np.ndarray],
    steps: List[int],
    save_path: Optional[str] = None,
    title: str = "N2 Training Progress"
):
    """
    Visualize N2 sculpting progress over training steps.
    
    Creates a grid showing the middle XY slice at different training steps.
    
    Args:
        gt_voxels: Ground truth
        states_history: List of state snapshots
        steps: Step numbers corresponding to snapshots
        save_path: Path to save
        title: Figure title
    """
    if hasattr(gt_voxels, 'cpu'):
        gt_voxels = gt_voxels.cpu().numpy()
    
    gt = gt_voxels > 0.5
    n_snapshots = len(states_history)
    
    fig, axes = plt.subplots(2, n_snapshots + 1, figsize=(3 * (n_snapshots + 1), 6))
    
    # Ground truth column
    sz = gt.shape[2] // 2
    axes[0, 0].imshow(gt[:, :, sz].T, cmap='gray', origin='lower')
    axes[0, 0].set_title('Ground Truth', fontsize=10)
    axes[1, 0].imshow(gt[:, :, sz].T, cmap='gray', origin='lower')
    axes[1, 0].set_ylabel('Error Map', fontsize=10)
    axes[0, 0].set_ylabel('State', fontsize=10)
    
    for i, (state, step) in enumerate(zip(states_history, steps)):
        if hasattr(state, 'cpu'):
            state = state.cpu().numpy()
        pred = state > 0.5
        
        # State
        axes[0, i + 1].imshow(pred[:, :, sz].T, cmap='gray', origin='lower')
        axes[0, i + 1].set_title(f'Step {step}', fontsize=10)
        
        # Error map
        error_map = np.zeros((*gt[:, :, sz].shape, 3))
        gt_slice = gt[:, :, sz]
        pred_slice = pred[:, :, sz]
        
        error_map[gt_slice & pred_slice] = [0.2, 0.8, 0.2]   # TP - Green
        error_map[gt_slice & ~pred_slice] = [0.9, 0.1, 0.1]  # FN - Red  
        error_map[~gt_slice & pred_slice] = [0.2, 0.4, 0.9]  # FP - Blue
        
        axes[1, i + 1].imshow(np.transpose(error_map, (1, 0, 2)), origin='lower')
        
        # Compute IoU
        iou = (gt & pred).sum() / ((gt | pred).sum() + 1e-8)
        axes[1, i + 1].set_xlabel(f'IoU: {iou:.3f}', fontsize=9)
    
    for ax in axes.flatten():
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.suptitle(title, fontsize=12)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"[VIZ] Saved training progress to: {save_path}")
    else:
        plt.show()


def save_figure(
    fig_func,
    save_path: str,
    *args,
    dpi: int = 150,
    **kwargs
):
    """
    Save visualization to file instead of showing.
    
    Args:
        fig_func: One of the visualiser functions
        save_path: Path to save the figure
        *args, **kwargs: Arguments to pass to fig_func
        dpi: Resolution
    """
    # Temporarily redirect plt.show()
    original_show = plt.show
    plt.show = lambda: None
    
    try:
        fig_func(*args, **kwargs)
        
        # Create directory if needed
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close()
        print(f"Saved figure to: {save_path}")
    finally:
        plt.show = original_show


def plot_training_metrics(
    metrics_history: dict,
    save_path: Optional[str] = None
):
    """
    Plot training metrics over time.
    
    Args:
        metrics_history: Dict with lists of metric values
            e.g., {'r_fit': [...], 'p_out': [...], 'iou': [...]}
        save_path: Optional path to save figure
    """
    n_metrics = len(metrics_history)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 4))
    
    if n_metrics == 1:
        axes = [axes]
    
    for ax, (name, values) in zip(axes, metrics_history.items()):
        ax.plot(values, linewidth=1.5)
        ax.set_title(name)
        ax.set_xlabel('Step')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved metrics plot to: {save_path}")
    else:
        plt.show()


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TAWRA Visualization Tests")
    print("=" * 60)
    
    # Test voxel visualization
    print("\n[TEST] Creating test voxel grid...")
    test_grid = np.zeros((16, 16, 16))
    test_grid[4:12, 4:12, 4:12] = 1  # Cube in center
    
    print("Displaying voxel grid (close window to continue)...")
    visualiser_voxels(test_grid, titre="Test Cube 16x16x16")
    
    # Test silhouette visualization
    print("\n[TEST] Creating test silhouettes...")
    test_silhouettes = np.random.rand(6, 64, 64) > 0.7
    test_silhouettes = test_silhouettes.astype(float)
    
    print("Displaying silhouettes (close window to continue)...")
    visualiser_silhouettes(test_silhouettes, suptitle="Random Test Silhouettes")
    
    print("\n" + "=" * 60)
    print("Visualization tests complete! ✓")
    print("=" * 60)
