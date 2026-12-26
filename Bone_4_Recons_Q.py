"""
Complete PyTomography Reconstruction Pipeline with CNR - Quarter Projection
===========================================================================
Reconstructs all generated projections (Quarter-Projection) with comprehensive
metrics including CNR.
"""

import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
import torch
import pydicom
import shutil
from pathlib import Path
from datetime import datetime
import json
from tqdm import tqdm
from scipy import ndimage

# PyTomography imports
from pytomography.io.SPECT import dicom
from pytomography.transforms.SPECT import SPECTAttenuationTransform, SPECTPSFTransform
from pytomography.algorithms import OSEM
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.likelihoods import PoissonLogLikelihood

warnings.filterwarnings('ignore')


# =====================================================================
# CONFIGURATION - QUARTER PROJECTION
# =====================================================================

class Config:
    # Paths
    BASE_DIR = r"E:\Project_1\Bone_Quarter"
    GENERATED_DIR = os.path.join(BASE_DIR, "3_Generated")
    ORIGINAL_DIR = os.path.join(BASE_DIR, "Data_Bone")
    OUTPUT_DIR = os.path.join(BASE_DIR, "4_Recon")
    
    # SPECT Parameters
    PHOTOPEAK_ENERGY = 140  # keV for Tc-99m
    COLLIMATOR_NAME = 'LEHR'
    INTRINSIC_RESOLUTION = 0.38  # mm
    
    # Reconstruction
    OSEM_ITERATIONS = 4
    OSEM_SUBSETS = 8
    
    # Processing
    PROCESS_ALL = True
    MAX_FILES = 5
    
    # DICOM Output
    SINGLE_DICOM_FILE = True
    
    # Visualization
    VIZ_SLICE = 64
    
    # CNR Calculation
    CNR_PERCENTILE_SIGNAL = 95  # Top 5% as signal
    CNR_PERCENTILE_BACKGROUND = 10  # Bottom 10% as background


# =====================================================================
# UTILITY FUNCTIONS
# =====================================================================

def clean_output_directory(output_dir):
    """Clean output directory before starting"""
    if os.path.exists(output_dir):
        print(f"Cleaning previous outputs: {output_dir}")
        try:
            shutil.rmtree(output_dir)
            print("  ✓ Cleaned successfully")
        except Exception as e:
            print(f"  ⚠ Warning: {e}")
    os.makedirs(output_dir, exist_ok=True)


def calculate_cnr(image, method='percentile'):
    """
    Calculate Contrast-to-Noise Ratio

    Args:
        image: 3D numpy array
        method: 'percentile' or 'roi'

    Returns:
        cnr: Contrast-to-Noise Ratio
    """
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
    
    if method == 'percentile':
        # Signal: top percentile (bone uptake regions)
        signal_threshold = np.percentile(image, Config.CNR_PERCENTILE_SIGNAL)
        signal_mask = image >= signal_threshold
        
        # Background: bottom percentile (soft tissue regions)
        background_threshold = np.percentile(image, Config.CNR_PERCENTILE_BACKGROUND)
        background_mask = image <= background_threshold
        
        if signal_mask.sum() > 0 and background_mask.sum() > 0:
            signal_mean = np.mean(image[signal_mask])
            signal_std = np.std(image[signal_mask])
            
            background_mean = np.mean(image[background_mask])
            background_std = np.std(image[background_mask])
            
            # CNR = |Signal - Background| / sqrt(noise_signal^2 + noise_background^2)
            noise = np.sqrt(signal_std**2 + background_std**2)
            cnr = abs(signal_mean - background_mean) / noise if noise > 0 else 0
        else:
            cnr = 0
    
    elif method == 'roi':
        # Automatically detect high-intensity ROI (bone) and low-intensity ROI (background)
        # Using Otsu-like thresholding
        threshold = np.percentile(image, 75)
        
        signal_roi = image[image > threshold]
        background_roi = image[image < np.percentile(image, 25)]
        
        if len(signal_roi) > 0 and len(background_roi) > 0:
            signal_mean = np.mean(signal_roi)
            background_mean = np.mean(background_roi)
            background_std = np.std(background_roi)
            
            # Rose criterion: CNR = |μ_signal - μ_background| / σ_background
            cnr = abs(signal_mean - background_mean) / background_std if background_std > 0 else 0
        else:
            cnr = 0
    
    return float(cnr)


# =====================================================================
# RECONSTRUCTION FUNCTIONS
# =====================================================================

def reconstruct_single_file(file_path, output_name):
    """Reconstruct a single DICOM file"""
    try:
        object_meta, proj_meta = dicom.get_metadata(file_path)
        projections = dicom.get_projections(file_path)
        
        obj2obj_transforms = []
        try:
            psf_meta = dicom.get_psfmeta_from_scanner_params(
                Config.COLLIMATOR_NAME,
                Config.PHOTOPEAK_ENERGY,
                intrinsic_resolution=Config.INTRINSIC_RESOLUTION
            )
            psf_transform = SPECTPSFTransform(psf_meta)
            obj2obj_transforms.append(psf_transform)
        except:
            pass
        
        system_matrix = SPECTSystemMatrix(
            obj2obj_transforms=obj2obj_transforms,
            proj2proj_transforms=[],
            object_meta=object_meta,
            proj_meta=proj_meta
        )
        
        likelihood = PoissonLogLikelihood(
            system_matrix=system_matrix,
            projections=projections
        )
        
        reconstruction_algorithm = OSEM(likelihood)
        reconstructed_object = reconstruction_algorithm(
            n_iters=Config.OSEM_ITERATIONS,
            n_subsets=Config.OSEM_SUBSETS
        )
        
        metadata = {
            'filename': os.path.basename(file_path),
            'type': output_name,
            'shape': reconstructed_object.shape,
            'projections_shape': projections.shape,
            'num_projections': proj_meta.num_projections,
            'success': True
        }
        
        return reconstructed_object, metadata
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return None, {'filename': os.path.basename(file_path), 'success': False, 'error': str(e)}


def calculate_comprehensive_metrics(recon_generated, recon_original):
    """Calculate all metrics including CNR"""
    # Convert to numpy
    gen = recon_generated.cpu().numpy()
    orig = recon_original.cpu().numpy()
    
    # Normalize for image quality metrics
    gen_norm = gen / gen.max() if gen.max() > 0 else gen
    orig_norm = orig / orig.max() if orig.max() > 0 else orig
    
    # Image Quality Metrics
    mse = np.mean((gen_norm - orig_norm) ** 2)
    mae = np.mean(np.abs(gen_norm - orig_norm))
    rmse = np.sqrt(mse)
    
    if mse < 1e-10:
        psnr = 100.0
    else:
        psnr = 20 * np.log10(1.0 / np.sqrt(mse))
    
    correlation = np.corrcoef(gen_norm.flatten(), orig_norm.flatten())[0, 1]
    
    # Structural Similarity Index (simplified 3D SSIM)
    from skimage.metrics import structural_similarity as ssim
    # Calculate SSIM slice by slice and average
    ssim_values = []
    for i in range(gen_norm.shape[2]):
        if gen_norm[:,:,i].max() > 0 and orig_norm[:,:,i].max() > 0:
            ssim_val = ssim(gen_norm[:,:,i], orig_norm[:,:,i], data_range=1.0)
            ssim_values.append(ssim_val)
    ssim_3d = np.mean(ssim_values) if ssim_values else 0.0
    
    # CNR calculations
    cnr_gen = calculate_cnr(gen, method='percentile')
    cnr_orig = calculate_cnr(orig, method='percentile')
    
    # CNR preservation ratio
    cnr_ratio = cnr_gen / cnr_orig if cnr_orig > 0 else 0
    
    return {
        'mse': float(mse),
        'mae': float(mae),
        'rmse': float(rmse),
        'psnr': float(psnr),
        'correlation': float(correlation),
        'ssim': float(ssim_3d),
        'cnr_generated': float(cnr_gen),
        'cnr_original': float(cnr_orig),
        'cnr_ratio': float(cnr_ratio)
    }


def visualize_comparison(recon_gen, recon_orig, filename, metrics, save_path):
    """Create comprehensive comparison visualization with metrics"""
    slice_idx = Config.VIZ_SLICE
    
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
    
    # Get slices
    gen_axial = recon_gen[:, :, slice_idx].cpu().numpy()
    gen_coronal = recon_gen[:, slice_idx, :].cpu().numpy()
    gen_sagittal = recon_gen[slice_idx, :, :].cpu().numpy()
    
    orig_axial = recon_orig[:, :, slice_idx].cpu().numpy()
    orig_coronal = recon_orig[:, slice_idx, :].cpu().numpy()
    orig_sagittal = recon_orig[slice_idx, :, :].cpu().numpy()
    
    vmax = max(gen_axial.max(), orig_axial.max())
    
    # Row 1: Generated
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(gen_axial.T, cmap='magma', vmax=vmax, origin='lower', interpolation='gaussian')
    ax1.set_title('UNet Generated (Quarter) - Axial', fontweight='bold', fontsize=11)
    ax1.axis('off')
    plt.colorbar(im1, ax=ax1, fraction=0.046)
    
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(gen_coronal.T, cmap='magma', vmax=vmax, origin='lower', interpolation='gaussian')
    ax2.set_title('UNet Generated (Quarter) - Coronal', fontweight='bold', fontsize=11)
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046)
    
    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.imshow(gen_sagittal.T, cmap='magma', vmax=vmax, origin='lower', interpolation='gaussian')
    ax3.set_title('UNet Generated (Quarter) - Sagittal', fontweight='bold', fontsize=11)
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, fraction=0.046)
    
    # Row 2: Original
    ax4 = fig.add_subplot(gs[1, 0])
    im4 = ax4.imshow(orig_axial.T, cmap='magma', vmax=vmax, origin='lower', interpolation='gaussian')
    ax4.set_title('Original Full-Proj - Axial', fontweight='bold', fontsize=11)
    ax4.axis('off')
    plt.colorbar(im4, ax=ax4, fraction=0.046)
    
    ax5 = fig.add_subplot(gs[1, 1])
    im5 = ax5.imshow(orig_coronal.T, cmap='magma', vmax=vmax, origin='lower', interpolation='gaussian')
    ax5.set_title('Original Full-Proj - Coronal', fontweight='bold', fontsize=11)
    ax5.axis('off')
    plt.colorbar(im5, ax=ax5, fraction=0.046)
    
    ax6 = fig.add_subplot(gs[1, 2])
    im6 = ax6.imshow(orig_sagittal.T, cmap='magma', vmax=vmax, origin='lower', interpolation='gaussian')
    ax6.set_title('Original Full-Proj - Sagittal', fontweight='bold', fontsize=11)
    ax6.axis('off')
    plt.colorbar(im6, ax=ax6, fraction=0.046)
    
    # Row 3: Difference maps
    diff_axial = np.abs(gen_axial - orig_axial)
    diff_coronal = np.abs(gen_coronal - orig_coronal)
    diff_sagittal = np.abs(gen_sagittal - orig_sagittal)
    
    ax7 = fig.add_subplot(gs[2, 0])
    im7 = ax7.imshow(diff_axial.T, cmap='hot', origin='lower', interpolation='gaussian')
    ax7.set_title('Difference - Axial', fontweight='bold', fontsize=11)
    ax7.axis('off')
    plt.colorbar(im7, ax=ax7, fraction=0.046)
    
    ax8 = fig.add_subplot(gs[2, 1])
    im8 = ax8.imshow(diff_coronal.T, cmap='hot', origin='lower', interpolation='gaussian')
    ax8.set_title('Difference - Coronal', fontweight='bold', fontsize=11)
    ax8.axis('off')
    plt.colorbar(im8, ax=ax8, fraction=0.046)
    
    ax9 = fig.add_subplot(gs[2, 2])
    im9 = ax9.imshow(diff_sagittal.T, cmap='hot', origin='lower', interpolation='gaussian')
    ax9.set_title('Difference - Sagittal', fontweight='bold', fontsize=11)
    ax9.axis('off')
    plt.colorbar(im9, ax=ax9, fraction=0.046)
    
    # Metrics panel (right column)
    ax_metrics = fig.add_subplot(gs[:, 3])
    ax_metrics.axis('off')
    
    metrics_text = f"""
QUANTITATIVE METRICS

Image Quality:
━━━━━━━━━━━━━━━━━━━━
PSNR:    {metrics['psnr']:.2f} dB
SSIM:    {metrics['ssim']:.4f}
Correlation: {metrics['correlation']:.4f}

Error Metrics:
━━━━━━━━━━━━━━━━━━━━
MSE:     {metrics['mse']:.6f}
MAE:     {metrics['mae']:.6f}
RMSE:    {metrics['rmse']:.6f}

Contrast Metrics:
━━━━━━━━━━━━━━━━━━━━
CNR (Generated):
  {metrics['cnr_generated']:.2f}
CNR (Original):
  {metrics['cnr_original']:.2f}
CNR Ratio:
  {metrics['cnr_ratio']:.2%}

Quality Assessment:
━━━━━━━━━━━━━━━━━━━━
"""
    
    # Add quality assessment
    if metrics['psnr'] >= 40:
        quality = "EXCELLENT ✓"
    elif metrics['psnr'] >= 35:
        quality = "GOOD ✓"
    elif metrics['psnr'] >= 30:
        quality = "ACCEPTABLE ✓"
    else:
        quality = "NEEDS REVIEW"
    
    metrics_text += f"{quality}\n"
    
    ax_metrics.text(0.1, 0.5, metrics_text, fontsize=10, family='monospace',
                    verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.suptitle(f'Comprehensive Comparison (Quarter-Proj): {filename}', fontsize=14, fontweight='bold')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# =====================================================================
# MAIN PIPELINE
# =====================================================================

def process_all_files():
    """Process all files with comprehensive metrics"""
    
    print("="*70)
    print("COMPLETE RECONSTRUCTION & COMPARISON PIPELINE - QUARTER PROJECTION")
    print("With Comprehensive Metrics Including CNR")
    print("="*70)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("")
    
    clean_output_directory(Config.OUTPUT_DIR)
    
    for subdir in ['Reconstructions_Generated', 'Reconstructions_Original', 
                   'Comparisons', 'Reports']:
        os.makedirs(os.path.join(Config.OUTPUT_DIR, subdir), exist_ok=True)
    
    generated_files = sorted([
        os.path.join(Config.GENERATED_DIR, f)
        for f in os.listdir(Config.GENERATED_DIR)
        if f.endswith('.dcm')
    ])
    
    print(f"Found {len(generated_files)} generated files")
    
    if not Config.PROCESS_ALL:
        generated_files = generated_files[:Config.MAX_FILES]
        print(f"Processing first {len(generated_files)} files")
    
    all_results = []
    
    print("\nProcessing files...")
    print("-"*70)
    
    for gen_file in tqdm(generated_files, desc="Reconstructing & Comparing"):
        
        filename = os.path.basename(gen_file)
        base_name = filename.replace('.dcm', '')
        
        orig_file = os.path.join(Config.ORIGINAL_DIR, filename)
        
        if not os.path.exists(orig_file):
            print(f"\n⚠ Warning: Original file not found for {filename}")
            continue
        
        recon_gen, meta_gen = reconstruct_single_file(gen_file, 'generated')
        if recon_gen is None:
            continue
        
        recon_orig, meta_orig = reconstruct_single_file(orig_file, 'original')
        if recon_orig is None:
            continue
        
        # Calculate comprehensive metrics
        metrics = calculate_comprehensive_metrics(recon_gen, recon_orig)
        
        # Save reconstructions
        try:
            gen_save_path = os.path.join(Config.OUTPUT_DIR, 'Reconstructions_Generated', base_name)
            dicom.save_dcm(
                save_path=gen_save_path,
                object=recon_gen,
                file_NM=gen_file,
                recon_name=f'UNet_Quarter_Generated_OSEM_{Config.OSEM_ITERATIONS}it_{Config.OSEM_SUBSETS}ss',
                single_dicom_file=Config.SINGLE_DICOM_FILE
            )
            
            orig_save_path = os.path.join(Config.OUTPUT_DIR, 'Reconstructions_Original', base_name)
            dicom.save_dcm(
                save_path=orig_save_path,
                object=recon_orig,
                file_NM=orig_file,
                recon_name=f'Original_FullProj_OSEM_{Config.OSEM_ITERATIONS}it_{Config.OSEM_SUBSETS}ss',
                single_dicom_file=Config.SINGLE_DICOM_FILE
            )
        except Exception as e:
            print(f"\n⚠ Warning: Could not save DICOMs for {filename}: {e}")
        
        # Visualize
        viz_path = os.path.join(Config.OUTPUT_DIR, 'Comparisons', f'{base_name}_comparison.png')
        visualize_comparison(recon_gen, recon_orig, filename, metrics, viz_path)
        
        result = {
            'filename': filename,
            'metrics': metrics,
            'generated_meta': meta_gen,
            'original_meta': meta_orig
        }
        all_results.append(result)
    
    # Calculate statistics
    if len(all_results) > 0:
        metric_names = ['mse', 'mae', 'rmse', 'psnr', 'correlation', 'ssim',
                       'cnr_generated', 'cnr_original', 'cnr_ratio']
        
        avg_metrics = {m: np.mean([r['metrics'][m] for r in all_results]) for m in metric_names}
        std_metrics = {m: np.std([r['metrics'][m] for r in all_results]) for m in metric_names}
        min_metrics = {m: np.min([r['metrics'][m] for r in all_results]) for m in metric_names}
        max_metrics = {m: np.max([r['metrics'][m] for r in all_results]) for m in metric_names}
        
        # Save comprehensive report
        report_path = os.path.join(Config.OUTPUT_DIR, 'Reports', 'comprehensive_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("COMPREHENSIVE SPECT RECONSTRUCTION COMPARISON REPORT\n")
            f.write("UNet Generated (Quarter-Proj) vs Original (Full-Proj)\n")
            f.write("="*80 + "\n\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Files Processed: {len(all_results)}\n\n")
            
            f.write("AVERAGE METRICS (Mean ± Std) [Min, Max]\n")
            f.write("-"*80 + "\n\n")
            
            f.write("Image Quality Metrics:\n")
            f.write(f"  PSNR:        {avg_metrics['psnr']:.2f} ± {std_metrics['psnr']:.2f} dB")
            f.write(f" [{min_metrics['psnr']:.2f}, {max_metrics['psnr']:.2f}]\n")
            f.write(f"  SSIM:        {avg_metrics['ssim']:.4f} ± {std_metrics['ssim']:.4f}")
            f.write(f" [{min_metrics['ssim']:.4f}, {max_metrics['ssim']:.4f}]\n")
            f.write(f"  Correlation: {avg_metrics['correlation']:.4f} ± {std_metrics['correlation']:.4f}")
            f.write(f" [{min_metrics['correlation']:.4f}, {max_metrics['correlation']:.4f}]\n\n")
            
            f.write("Error Metrics:\n")
            f.write(f"  MSE:         {avg_metrics['mse']:.6f} ± {std_metrics['mse']:.6f}")
            f.write(f" [{min_metrics['mse']:.6f}, {max_metrics['mse']:.6f}]\n")
            f.write(f"  MAE:         {avg_metrics['mae']:.6f} ± {std_metrics['mae']:.6f}")
            f.write(f" [{min_metrics['mae']:.6f}, {max_metrics['mae']:.6f}]\n")
            f.write(f"  RMSE:        {avg_metrics['rmse']:.6f} ± {std_metrics['rmse']:.6f}")
            f.write(f" [{min_metrics['rmse']:.6f}, {max_metrics['rmse']:.6f}]\n\n")
            
            f.write("Contrast-to-Noise Ratio (CNR):\n")
            f.write(f"  Generated:   {avg_metrics['cnr_generated']:.2f} ± {std_metrics['cnr_generated']:.2f}")
            f.write(f" [{min_metrics['cnr_generated']:.2f}, {max_metrics['cnr_generated']:.2f}]\n")
            f.write(f"  Original:    {avg_metrics['cnr_original']:.2f} ± {std_metrics['cnr_original']:.2f}")
            f.write(f" [{min_metrics['cnr_original']:.2f}, {max_metrics['cnr_original']:.2f}]\n")
            f.write(f"  Ratio:       {avg_metrics['cnr_ratio']:.2%} ± {std_metrics['cnr_ratio']:.2%}")
            f.write(f" [{min_metrics['cnr_ratio']:.2%}, {max_metrics['cnr_ratio']:.2%}]\n\n")
            
            f.write("\nINDIVIDUAL FILE RESULTS\n")
            f.write("-"*80 + "\n")
            for result in all_results:
                f.write(f"\n{result['filename']}:\n")
                m = result['metrics']
                f.write(f"  PSNR: {m['psnr']:.2f} dB | SSIM: {m['ssim']:.4f} | Corr: {m['correlation']:.4f}\n")
                f.write(f"  CNR: {m['cnr_generated']:.2f} ({m['cnr_ratio']:.1%})\n")
        
        # Save JSON
        json_path = os.path.join(Config.OUTPUT_DIR, 'Reports', 'comprehensive_results.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump({
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'total_files': len(all_results),
                'average_metrics': avg_metrics,
                'std_metrics': std_metrics,
                'min_metrics': min_metrics,
                'max_metrics': max_metrics,
                'individual_results': all_results
            }, f, indent=4)
        
        print("\n" + "="*70)
        print("PROCESSING COMPLETE!")
        print("="*70)
        print(f"\n✓ Successfully processed {len(all_results)} files")
        print("\nKey Metrics:")
        print(f"  PSNR:        {avg_metrics['psnr']:.2f} ± {std_metrics['psnr']:.2f} dB")
        print(f"  SSIM:        {avg_metrics['ssim']:.4f} ± {std_metrics['ssim']:.4f}")
        print(f"  Correlation: {avg_metrics['correlation']:.4f} ± {std_metrics['correlation']:.4f}")
        print(f"  CNR Ratio:   {avg_metrics['cnr_ratio']:.2%} ± {std_metrics['cnr_ratio']:.2%}")
        print("="*70)
    
    else:
        print("\n❌ No files were successfully processed")


if __name__ == "__main__":
    process_all_files()