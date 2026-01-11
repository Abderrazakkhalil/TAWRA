"""
TAWRA Visualization Utilities
=============================

MANDATORY visualization module for 3D voxel display and 2D silhouettes.

This module contains the REQUIRED visualiser_voxels function as specified
in the project requirements. The logic MUST NOT be changed.

Author: TAWRA Team
Date: December 2025
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import Optional, List, Tuple, Union
import os


# =============================================================================
# MANDATORY 3D VOXEL VISUALIZATION FUNCTION
# =============================================================================

def visualiser_voxels(grille, titre="Mon Objet Voxel", save_path=None):
    """
    Fonction utilitaire pour afficher une grille 3D.
    Seuls les voxels 'remplis' (1) sont affichés.
    
    CONSTRAINT: This function's logic MUST NOT be changed.
    
    Args:
        grille: numpy array or torch tensor (H, W, D) - voxel grid
        titre: str - title for the plot
        save_path: str or None - if provided, saves figure instead of showing
    """
    # Ensure CPU numpy boolean array
    if hasattr(grille, 'cpu'): 
        grille = grille.cpu().numpy()
    grille = grille > 0.5  # Thresholding if soft probabilities

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    # On dessine les voxels
    # filled=grille signifie : dessine un cube là où grille == 1 (True)
    ax.voxels(grille, edgecolor='k', alpha=0.7)

    ax.set_title(titre)
    ax.set_xlabel('X (Largeur)')
    ax.set_ylabel('Y (Profondeur)')
    ax.set_zlabel('Z (Hauteur)')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
    
    return fig


# =============================================================================
# 2D SILHOUETTE VISUALIZATION (HIGH CONTRAST WITH RED BORDER)
# =============================================================================

def visualiser_silhouette(silhouette, titre="Silhouette", ax=None, save_path=None):
    """
    Display a 2D binary silhouette with high contrast and red border.
    
    CONSTRAINT: 
    - Use cmap='gray' with vmin=0, vmax=1
    - Black pixels (0) = background
    - White pixels (1) = object
    - Add thin red border around the image
    
    Args:
        silhouette: numpy array or torch tensor (H, W) - binary silhouette
        titre: str - title for the plot
        ax: matplotlib axes - if provided, plot on this axes
        save_path: str or None - if provided, saves figure
    """
    # Ensure CPU numpy array
    if hasattr(silhouette, 'cpu'):
        silhouette = silhouette.cpu().numpy()
    
    # Ensure 2D
    if silhouette.ndim == 3:
        silhouette = silhouette.squeeze()
    
    # Normalize to [0, 1]
    silhouette = np.clip(silhouette, 0, 1)
    
    # Create figure if no axes provided
    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4))
        created_fig = True
    
    # Display with high contrast (black background, white object)
    ax.imshow(silhouette, cmap='gray', vmin=0, vmax=1)
    ax.set_title(titre, fontsize=10)
    ax.axis('off')
    
    # Add thin red border around the image
    for spine in ax.spines.values():
        spine.set_edgecolor('red')
        spine.set_linewidth(2)
        spine.set_visible(True)
    
    # Force spines to be visible (for axes with axis('off'))
    ax.patch.set_edgecolor('red')
    ax.patch.set_linewidth(2)
    
    if save_path and created_fig:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    return ax


def visualiser_silhouettes_grid(silhouettes, titres=None, save_path=None):
    """
    Display 6 silhouettes in a 2x3 grid with red borders.
    
    Args:
        silhouettes: list/array of 6 silhouettes (each H, W)
        titres: list of 6 titles (default: camera names)
        save_path: str or None - if provided, saves figure
    """
    if titres is None:
        titres = ['Front', 'Back', 'Left', 'Right', 'Top', 'Bottom']
    
    # Ensure numpy
    if hasattr(silhouettes, 'cpu'):
        silhouettes = silhouettes.cpu().numpy()
    
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    axes = axes.flatten()
    
    for i, (sil, titre, ax) in enumerate(zip(silhouettes, titres, axes)):
        # Ensure 2D
        if sil.ndim == 3:
            sil = sil.squeeze()
        sil = np.clip(sil, 0, 1)
        
        # Display with high contrast
        ax.imshow(sil, cmap='gray', vmin=0, vmax=1)
        ax.set_title(titre, fontsize=11, fontweight='bold')
        ax.axis('off')
        
        # Add thin red border
        for spine in ax.spines.values():
            spine.set_edgecolor('red')
            spine.set_linewidth(2)
            spine.set_visible(True)
        ax.patch.set_edgecolor('red')
        ax.patch.set_linewidth(2)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
    
    return fig


# =============================================================================
# COMPARISON VISUALIZATION (Side-by-side voxels)
# =============================================================================

def visualiser_voxels_comparison(
    grille1, 
    grille2, 
    titre1="Visual Hull", 
    titre2="N2 Output",
    save_path=None
):
    """
    Display two voxel grids side by side for comparison.
    
    Args:
        grille1: First voxel grid (H, W, D)
        grille2: Second voxel grid (H, W, D)
        titre1: Title for first grid
        titre2: Title for second grid
        save_path: str or None - if provided, saves figure
    """
    # Convert to numpy if needed
    if hasattr(grille1, 'cpu'):
        grille1 = grille1.cpu().numpy()
    if hasattr(grille2, 'cpu'):
        grille2 = grille2.cpu().numpy()
    
    # Threshold
    grille1 = grille1 > 0.5
    grille2 = grille2 > 0.5
    
    fig = plt.figure(figsize=(14, 6))
    
    # First voxel grid
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.voxels(grille1, edgecolor='k', alpha=0.7)
    ax1.set_title(titre1, fontsize=12, fontweight='bold')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    
    # Second voxel grid
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.voxels(grille2, edgecolor='k', alpha=0.7)
    ax2.set_title(titre2, fontsize=12, fontweight='bold')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
    
    return fig


# =============================================================================
# FULL PIPELINE VISUALIZATION (3 rows: Silhouettes, VH, N2 Output)
# =============================================================================

def visualiser_pipeline_complete(
    silhouettes,
    visual_hull,
    n2_output,
    ground_truth=None,
    iou_score=None,
    sample_id="Sample",
    save_path=None
):
    """
    Create a complete pipeline visualization figure.
    
    Layout:
        Row 1: 6 Input Silhouettes (2x3 sub-grid) with red borders
        Row 2: Visual Hull (3D voxel render)
        Row 3: N2 Final Output (3D voxel render)
    
    Args:
        silhouettes: (6, H, W) input silhouettes
        visual_hull: (D, H, W) visual hull voxel grid
        n2_output: (D, H, W) N2 sculpted output
        ground_truth: (D, H, W) optional ground truth for comparison
        iou_score: float - optional IoU score to display
        sample_id: str - sample identifier
        save_path: str or None - if provided, saves figure
    """
    import matplotlib.gridspec as gridspec
    
    # Convert tensors to numpy
    if hasattr(silhouettes, 'cpu'):
        silhouettes = silhouettes.cpu().numpy()
    if hasattr(visual_hull, 'cpu'):
        visual_hull = visual_hull.cpu().numpy()
    if hasattr(n2_output, 'cpu'):
        n2_output = n2_output.cpu().numpy()
    if ground_truth is not None and hasattr(ground_truth, 'cpu'):
        ground_truth = ground_truth.cpu().numpy()
    
    # Threshold voxels
    visual_hull = visual_hull > 0.5
    n2_output = n2_output > 0.5
    
    # Create figure with GridSpec
    fig = plt.figure(figsize=(16, 14))
    
    # Title
    title = f"TAWRA Pipeline - {sample_id}"
    if iou_score is not None:
        title += f" (IoU: {iou_score:.2%})"
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
    
    # GridSpec: 3 rows
    gs = gridspec.GridSpec(3, 1, height_ratios=[1, 1.2, 1.2], hspace=0.3)
    
    # =========================================================================
    # ROW 1: Input Silhouettes (2x3 sub-grid)
    # =========================================================================
    gs_sil = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[0], wspace=0.1, hspace=0.15)
    
    camera_names = ['Front', 'Back', 'Left', 'Right', 'Top', 'Bottom']
    
    for i, (name, sil) in enumerate(zip(camera_names, silhouettes)):
        row, col = i // 3, i % 3
        ax = fig.add_subplot(gs_sil[row, col])
        
        # Ensure 2D
        if sil.ndim == 3:
            sil = sil.squeeze()
        sil = np.clip(sil, 0, 1)
        
        # High contrast display
        ax.imshow(sil, cmap='gray', vmin=0, vmax=1)
        ax.set_title(name, fontsize=10)
        ax.axis('off')
        
        # Red border
        for spine in ax.spines.values():
            spine.set_edgecolor('red')
            spine.set_linewidth(2)
            spine.set_visible(True)
        ax.patch.set_edgecolor('red')
        ax.patch.set_linewidth(2)
    
    # =========================================================================
    # ROW 2: Visual Hull (3D)
    # =========================================================================
    ax_vh = fig.add_subplot(gs[1], projection='3d')
    ax_vh.voxels(visual_hull, edgecolor='k', alpha=0.7, facecolors='steelblue')
    ax_vh.set_title("Intermediate: Visual Hull", fontsize=12, fontweight='bold')
    ax_vh.set_xlabel('X')
    ax_vh.set_ylabel('Y')
    ax_vh.set_zlabel('Z')
    
    # =========================================================================
    # ROW 3: N2 Final Output (3D)
    # =========================================================================
    ax_n2 = fig.add_subplot(gs[2], projection='3d')
    ax_n2.voxels(n2_output, edgecolor='k', alpha=0.7, facecolors='forestgreen')
    ax_n2.set_title("Final: N2 Sculpted Output", fontsize=12, fontweight='bold')
    ax_n2.set_xlabel('X')
    ax_n2.set_ylabel('Y')
    ax_n2.set_zlabel('Z')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[VIZ] Saved to: {save_path}")
    else:
        plt.show()
    
    return fig


# =============================================================================
# MULTI-SAMPLE PIPELINE VISUALIZATION
# =============================================================================

def visualiser_multi_samples(
    samples_data: List[dict],
    save_path=None
):
    """
    Create a multi-sample pipeline visualization.
    
    Each sample dict should contain:
        - 'silhouettes': (6, H, W)
        - 'visual_hull': (D, H, W)
        - 'n2_output': (D, H, W)
        - 'iou': float (optional)
        - 'sample_id': str
    
    Layout: Each sample gets one row with 3 columns:
        Col 1: 6 silhouettes in 2x3 mini-grid
        Col 2: Visual Hull (3D)
        Col 3: N2 Output (3D)
    
    Args:
        samples_data: list of sample dictionaries
        save_path: str or None
    """
    import matplotlib.gridspec as gridspec
    
    n_samples = len(samples_data)
    
    fig = plt.figure(figsize=(18, 5 * n_samples))
    fig.suptitle("TAWRA Pipeline Evaluation", fontsize=16, fontweight='bold', y=0.99)
    
    gs = gridspec.GridSpec(n_samples, 3, wspace=0.15, hspace=0.25)
    
    for row_idx, sample in enumerate(samples_data):
        silhouettes = sample['silhouettes']
        visual_hull = sample['visual_hull']
        n2_output = sample['n2_output']
        iou = sample.get('iou', None)
        sample_id = sample.get('sample_id', f'Sample {row_idx + 1}')
        
        # Convert to numpy
        if hasattr(silhouettes, 'cpu'):
            silhouettes = silhouettes.cpu().numpy()
        if hasattr(visual_hull, 'cpu'):
            visual_hull = visual_hull.cpu().numpy()
        if hasattr(n2_output, 'cpu'):
            n2_output = n2_output.cpu().numpy()
        
        # Threshold
        visual_hull = visual_hull > 0.5
        n2_output = n2_output > 0.5
        
        # ---------------------------------------------------------------------
        # Column 1: Silhouettes (2x3 mini-grid)
        # ---------------------------------------------------------------------
        gs_sil = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[row_idx, 0], 
                                                   wspace=0.05, hspace=0.1)
        camera_names = ['F', 'B', 'L', 'R', 'T', 'Bo']
        
        for i, sil in enumerate(silhouettes):
            r, c = i // 3, i % 3
            ax = fig.add_subplot(gs_sil[r, c])
            
            if sil.ndim == 3:
                sil = sil.squeeze()
            sil = np.clip(sil, 0, 1)
            
            ax.imshow(sil, cmap='gray', vmin=0, vmax=1)
            ax.set_title(camera_names[i], fontsize=8)
            ax.axis('off')
            
            # Red border
            for spine in ax.spines.values():
                spine.set_edgecolor('red')
                spine.set_linewidth(1.5)
                spine.set_visible(True)
        
        # Add sample label
        if row_idx == 0:
            fig.text(0.17, 0.96 - row_idx * (0.9 / n_samples), 
                     "Input Silhouettes", fontsize=10, fontweight='bold', ha='center')
        
        # ---------------------------------------------------------------------
        # Column 2: Visual Hull
        # ---------------------------------------------------------------------
        ax_vh = fig.add_subplot(gs[row_idx, 1], projection='3d')
        ax_vh.voxels(visual_hull, edgecolor='k', alpha=0.7, facecolors='steelblue')
        
        title_vh = "Visual Hull"
        if row_idx == 0:
            title_vh = f"Visual Hull\n{sample_id}"
        else:
            title_vh = sample_id
        ax_vh.set_title(title_vh, fontsize=10)
        ax_vh.set_xlabel('X', fontsize=8)
        ax_vh.set_ylabel('Y', fontsize=8)
        ax_vh.set_zlabel('Z', fontsize=8)
        
        # ---------------------------------------------------------------------
        # Column 3: N2 Output
        # ---------------------------------------------------------------------
        ax_n2 = fig.add_subplot(gs[row_idx, 2], projection='3d')
        ax_n2.voxels(n2_output, edgecolor='k', alpha=0.7, facecolors='forestgreen')
        
        title_n2 = "N2 Sculpted"
        if iou is not None:
            title_n2 += f" (IoU: {iou:.1%})"
        ax_n2.set_title(title_n2, fontsize=10, fontweight='bold')
        ax_n2.set_xlabel('X', fontsize=8)
        ax_n2.set_ylabel('Y', fontsize=8)
        ax_n2.set_zlabel('Z', fontsize=8)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[VIZ] Saved multi-sample figure to: {save_path}")
    else:
        plt.show()
    
    return fig


# =============================================================================
# UTILITY: Compute IoU for visualization
# =============================================================================

def compute_iou(pred, target):
    """
    Compute Intersection over Union (IoU) between two voxel grids.
    
    Args:
        pred: predicted voxel grid
        target: ground truth voxel grid
    
    Returns:
        float: IoU score [0, 1]
    """
    if hasattr(pred, 'cpu'):
        pred = pred.cpu().numpy()
    if hasattr(target, 'cpu'):
        target = target.cpu().numpy()
    
    pred = pred > 0.5
    target = target > 0.5
    
    intersection = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    
    return float(intersection) / float(union)
