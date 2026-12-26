"""
SPECT Bone Reconstruction Generator - SIXTEENTH PROJECTION VERSION
===================================================================
Generates full-projection SPECT reconstructions from sixteenth-projections using
the best trained UNet3D model.

The best fold is selected automatically by INSPECTING the cross-validation
results (Final_Results/final_summary.json -> individual_folds) and ranking
every fold with an explicit metric policy (primary: highest SSIM, tie-break:
highest PSNR, then lowest MAE). The fold is therefore chosen from the actual
numbers, not hard-coded to any particular fold and not blindly trusting the
pre-computed "best_fold" field. If the results file is missing or unreadable,
it falls back to Config.FALLBACK_FOLD only as a last resort.

The model that is loaded corresponds to the selected fold: it is taken from
2_Results/Fold_{best_fold}/best_model.pth (the per-fold checkpoint), with a
fallback to Final_Results/best_model.pth if the per-fold file is absent.
This makes the "generate with the best fold" behaviour actually meaningful,
because the loaded weights now follow the chosen fold.

NOTE: the hold-out Test set is identical across all folds (fixed hold-out),
so the test files themselves do not change with the fold; only the model
weights do.

CHANGES FROM ORIGINAL:
- Adapted paths for Sixteenth-Projection (E:\Project_1\Bone_Sixteenth & 1_PreProcessing_Sixteenth)
- Best fold is now DERIVED by scanning every fold's metrics, instead of being
  hard-coded (previously Fold 3) or pinned to a single fold (e.g. Fold 5)
- The per-fold model checkpoint of the selected fold is loaded
- Metric policy for selecting the best fold is explicit and configurable
- Added automatic path detection (handles 'Sixteenth_Projection', 'Sixteenth', 'Fold_N', 'fold_N')
- Enhanced error handling for path issues
"""

import os
import gc
import json
import csv
import warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence
from pydicom import uid
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.transform import resize
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm
import logging

# Suppress specific warnings
warnings.filterwarnings('ignore', category=FutureWarning, module='torch')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# =====================================================================
# CONFIGURATION - SIXTEENTH PROJECTION
# =====================================================================

class Config:
    # Paths - SIXTEENTH PROJECTION
    BASE_DIR = r"E:\Project_1\Bone_Sixteenth"
    
    # Find correct TEST_DIR automatically
    PREPROCESSING_DIR = os.path.join(BASE_DIR, "1_PreProcessing_Sixteenth")
    KFOLD_DIR = os.path.join(PREPROCESSING_DIR, "KFold")

    # Best-fold selection policy.
    #   PRIMARY_METRIC : metric used to rank folds.
    #   HIGHER_IS_BETTER : True for SSIM/PSNR, False for MAE/RMSE.
    #   TIE_BREAKERS : ordered fallback metrics applied on (near-)ties.
    # The best fold is computed by scanning final_summary.json -> individual_folds.
    PRIMARY_METRIC = "ssim"
    HIGHER_IS_BETTER = True
    TIE_BREAKERS = [("psnr", True), ("mae", False)]

    # Last-resort fold used ONLY if final_summary.json cannot be read.
    # This is a safety fallback, NOT a pinned answer.
    FALLBACK_FOLD = 1

    # Resolved dynamically in main()/resolve_best_fold(); do not hard-code.
    BEST_FOLD = None
    TEST_DIR = None
    POSSIBLE_TEST_DIRS = []

    ORIGINAL_DIR = os.path.join(BASE_DIR, "Data_Bone")
    OUTPUT_DIR = os.path.join(BASE_DIR, "3_Generated")
    
    # Model paths
    RESULTS_DIR = os.path.join(BASE_DIR, "2_Results")
    FINAL_RESULTS_DIR = os.path.join(RESULTS_DIR, "Final_Results")
    # Fallback model (single checkpoint copied during training). The per-fold
    # checkpoint of the selected fold is preferred and resolved at runtime.
    FINAL_MODEL = os.path.join(FINAL_RESULTS_DIR, "best_model.pth")
    # Resolved dynamically to the selected fold's checkpoint.
    BEST_MODEL = None
    FINAL_SUMMARY_JSON = os.path.join(FINAL_RESULTS_DIR, "final_summary.json")
    
    # Model parameters (same as training)
    BASE_CHANNELS = 12
    INPUT_SHAPE = (64, 128, 128)
    DROPOUT_RATE = 0.15
    
    # CNR calculation parameters
    CNR_SIGNAL_THRESHOLD = 0.7
    CNR_BACKGROUND_THRESHOLD = 0.2
    
    # Device
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _metric_value(fold_entry, metric):
    """Safely read a metric from a fold entry; return None if missing."""
    try:
        value = fold_entry.get(metric, None)
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def select_best_fold_from_summary(summary):
    """Rank every fold in the summary and return (best_fold_number, best_entry).

    Selection policy (configurable via Config):
        1. Sort by PRIMARY_METRIC (respecting HIGHER_IS_BETTER).
        2. Break ties using TIE_BREAKERS, in order.
    The decision is made from individual_folds, i.e. from the actual numbers,
    rather than trusting the pre-computed 'best_fold' field.
    """
    folds = summary.get('individual_folds', [])
    if not folds:
        raise ValueError("No 'individual_folds' found in summary")

    def sort_key(entry):
        # Primary metric
        primary = _metric_value(entry, Config.PRIMARY_METRIC)
        primary = primary if primary is not None else float('-inf')
        key = [primary if Config.HIGHER_IS_BETTER else -primary]
        # Tie-breakers
        for metric, higher_is_better in Config.TIE_BREAKERS:
            val = _metric_value(entry, metric)
            val = val if val is not None else float('-inf')
            key.append(val if higher_is_better else -val)
        return tuple(key)

    ranked = sorted(folds, key=sort_key, reverse=True)
    best_entry = ranked[0]
    best_fold = int(best_entry['fold'])

    # Log the full ranking for transparency
    logger.info("Fold ranking (best first):")
    for rank, entry in enumerate(ranked, 1):
        logger.info(
            f"  {rank}. Fold {entry.get('fold')}: "
            f"SSIM={_metric_value(entry, 'ssim')}, "
            f"PSNR={_metric_value(entry, 'psnr')}, "
            f"MAE={_metric_value(entry, 'mae')}"
        )

    # Cross-check against the pre-computed 'best_fold' field, if present
    precomputed = summary.get('best_fold', {}).get('fold', None)
    if precomputed is not None and int(precomputed) != best_fold:
        logger.warning(
            f"Computed best fold (Fold {best_fold}) differs from the "
            f"'best_fold' field in the summary (Fold {int(precomputed)}). "
            f"Using the computed value based on {Config.PRIMARY_METRIC}."
        )

    return best_fold, best_entry


def resolve_best_model_path(best_fold):
    """Return the checkpoint path for the selected fold.

    Preference order:
        1. 2_Results/Fold_{best_fold}/best_model.pth  (per-fold checkpoint)
        2. 2_Results/fold_{best_fold}/best_model.pth  (lowercase variant)
        3. Final_Results/best_model.pth               (single copied fallback)
    """
    candidates = [
        os.path.join(Config.RESULTS_DIR, f"Fold_{best_fold}", "best_model.pth"),
        os.path.join(Config.RESULTS_DIR, f"fold_{best_fold}", "best_model.pth"),
        Config.FINAL_MODEL,
    ]
    for path in candidates:
        if os.path.exists(path):
            logger.info(f"Using model checkpoint for Fold {best_fold}: {path}")
            return path

    logger.warning(
        f"No checkpoint found for Fold {best_fold}; tried: {candidates}. "
        f"Returning the per-fold default path anyway."
    )
    return candidates[0]


def resolve_best_fold():
    """Determine the best fold by inspecting the cross-validation results.

    Reads Final_Results/final_summary.json, ranks all folds with the configured
    metric policy, and updates Config (BEST_FOLD, BEST_MODEL, POSSIBLE_TEST_DIRS).
    Falls back to Config.FALLBACK_FOLD only if the results file is missing or
    unreadable.
    """
    best_fold = Config.FALLBACK_FOLD
    try:
        if os.path.exists(Config.FINAL_SUMMARY_JSON):
            with open(Config.FINAL_SUMMARY_JSON, 'r') as f:
                summary = json.load(f)
            best_fold, best_entry = select_best_fold_from_summary(summary)
            best_metric = _metric_value(best_entry, Config.PRIMARY_METRIC)
            logger.info(
                f"Selected best fold: Fold {best_fold} "
                f"({Config.PRIMARY_METRIC.upper()}={best_metric})"
            )
        else:
            logger.warning(
                f"final_summary.json not found at {Config.FINAL_SUMMARY_JSON}; "
                f"using FALLBACK_FOLD={best_fold}"
            )
    except Exception as e:
        logger.warning(f"Could not determine best fold from results ({e}); "
                       f"using FALLBACK_FOLD={best_fold}")

    Config.BEST_FOLD = best_fold
    Config.BEST_MODEL = resolve_best_model_path(best_fold)
    Config.POSSIBLE_TEST_DIRS = [
        os.path.join(Config.KFOLD_DIR, "Sixteenth_Projection", f"Fold_{best_fold}", "Test"),
        os.path.join(Config.KFOLD_DIR, "Sixteenth_Projection", f"Fold_{best_fold}", "test"),
        os.path.join(Config.KFOLD_DIR, "Sixteenth_Projection", f"fold_{best_fold}", "Test"),
        os.path.join(Config.KFOLD_DIR, "Sixteenth", f"Fold_{best_fold}", "Test"),
        os.path.join(Config.KFOLD_DIR, "Sixteenth", f"fold_{best_fold}", "Test"),
    ]
    return best_fold


def find_test_directory():
    """Automatically find the correct TEST directory"""
    logger.info("Searching for TEST directory...")
    
    for test_path in Config.POSSIBLE_TEST_DIRS:
        logger.info(f"  Checking: {test_path}")
        if os.path.exists(test_path):
            dcm_files = [f for f in os.listdir(test_path) if f.endswith('.dcm')]
            if len(dcm_files) > 0:
                logger.info(f"  ✅ Found! ({len(dcm_files)} .dcm files)")
                return test_path
            else:
                logger.info(f"  ⚠️ Exists but no .dcm files")
        else:
            logger.info(f"  ❌ Not found")
    
    return None


# =====================================================================
# MODEL ARCHITECTURE (same as training)
# =====================================================================

class ResidualBlock(nn.Module):
    """Residual block with two convolutions"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class AttentionBlock(nn.Module):
    """Channel attention block"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels // 4, 1)
        self.conv2 = nn.Conv3d(channels // 4, channels, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attn = F.relu(self.conv1(x))
        attn = self.sigmoid(self.conv2(attn))
        return x * attn


class EncoderBlock(nn.Module):
    """Encoder block with residual connection"""
    def __init__(self, in_ch, out_ch, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.residual = ResidualBlock(out_ch)
        self.dropout = nn.Dropout3d(dropout)
        self.pool = nn.MaxPool3d(2)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.residual(x)
        x = self.dropout(x)
        skip = x
        x = self.pool(x)
        return x, skip


class DecoderBlock(nn.Module):
    """Decoder block with attention"""
    def __init__(self, in_ch, out_ch, dropout=0.2):
        super().__init__()
        self.upconv = nn.ConvTranspose3d(in_ch, out_ch, 2, stride=2)
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.residual = ResidualBlock(out_ch)
        self.attention = AttentionBlock(out_ch)
        self.dropout = nn.Dropout3d(dropout)

    def forward(self, x, skip):
        x = self.upconv(x)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.residual(x)
        x = self.attention(x)
        x = self.dropout(x)
        return x


class EnhancedUNet3D(nn.Module):
    """Enhanced UNet3D with 6 levels, residual blocks and attention"""
    def __init__(self, base_channels=12, dropout=0.15):
        super().__init__()
        
        # Encoder
        self.enc1 = EncoderBlock(1, base_channels, dropout)
        self.enc2 = EncoderBlock(base_channels, base_channels * 2, dropout)
        self.enc3 = EncoderBlock(base_channels * 2, base_channels * 4, dropout)
        self.enc4 = EncoderBlock(base_channels * 4, base_channels * 8, dropout)
        self.enc5 = EncoderBlock(base_channels * 8, base_channels * 16, dropout)
        self.enc6 = EncoderBlock(base_channels * 16, base_channels * 32, dropout)
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv3d(base_channels * 32, base_channels * 64, 3, padding=1, bias=False),
            nn.BatchNorm3d(base_channels * 64),
            nn.ReLU(inplace=True),
            ResidualBlock(base_channels * 64),
            AttentionBlock(base_channels * 64),
            nn.Dropout3d(dropout)
        )
        
        # Decoder
        self.dec6 = DecoderBlock(base_channels * 64, base_channels * 32, dropout)
        self.dec5 = DecoderBlock(base_channels * 32, base_channels * 16, dropout)
        self.dec4 = DecoderBlock(base_channels * 16, base_channels * 8, dropout)
        self.dec3 = DecoderBlock(base_channels * 8, base_channels * 4, dropout)
        self.dec2 = DecoderBlock(base_channels * 4, base_channels * 2, dropout)
        self.dec1 = DecoderBlock(base_channels * 2, base_channels, dropout)
        
        # Output
        self.out_conv = nn.Conv3d(base_channels, 1, 1)

    def forward(self, x):
        # Encoder path
        x1, skip1 = self.enc1(x)
        x2, skip2 = self.enc2(x1)
        x3, skip3 = self.enc3(x2)
        x4, skip4 = self.enc4(x3)
        x5, skip5 = self.enc5(x4)
        x6, skip6 = self.enc6(x5)
        
        # Bottleneck
        x = self.bottleneck(x6)
        
        # Decoder path
        x = self.dec6(x, skip6)
        x = self.dec5(x, skip5)
        x = self.dec4(x, skip4)
        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)
        
        # Output
        x = self.out_conv(x)
        return torch.sigmoid(x)


# =====================================================================
# UTILITY FUNCTIONS
# =====================================================================

def resize_volume(volume, target_shape):
    """Resize 3D volume to target shape"""
    if volume.shape == target_shape:
        return volume
    resized = np.zeros(target_shape, dtype=np.float32)
    for i in range(target_shape[0]):
        idx = int(i * volume.shape[0] / target_shape[0])
        slice_resized = resize(volume[idx], 
                             (target_shape[1], target_shape[2]), 
                             order=1, 
                             preserve_range=True, 
                             anti_aliasing=True)
        resized[i] = slice_resized
    return resized


def load_dicom_volume(file_path, target_shape):
    """Load and preprocess DICOM volume"""
    try:
        dcm = pydicom.dcmread(file_path, force=True)
        
        if hasattr(dcm, 'pixel_array'):
            volume = dcm.pixel_array.astype(np.float32)
        else:
            logger.error(f"No pixel data in {file_path}")
            return None, None, None, False
        
        # Handle different dimensions
        if volume.ndim == 2:
            volume = volume[np.newaxis, ...]
        elif volume.ndim == 4:
            volume = volume[:, :, :, 0]
        
        # Store original max value
        max_value = np.max(volume)
        
        if max_value > 0:
            volume = volume / max_value
        
        # Resize if needed
        volume = resize_volume(volume, target_shape)
        
        return volume, dcm, max_value, True
        
    except Exception as e:
        logger.error(f"Error loading {file_path}: {str(e)}")
        return None, None, None, False


def find_original_file(test_file, original_dir):
    """Find corresponding original full-projection file"""
    basename = os.path.basename(test_file)
    original_path = os.path.join(original_dir, basename)
    
    if os.path.exists(original_path):
        return original_path
    
    logger.warning(f"Original file not found for {basename}")
    return None


# =====================================================================
# METRIC CALCULATIONS
# =====================================================================

def calculate_ssim_3d(volume1, volume2):
    """Calculate 3D SSIM between two volumes"""
    data_range = max(volume1.max(), volume2.max()) - min(volume1.min(), volume2.min())
    if data_range == 0:
        return 1.0
    
    ssim_value = ssim(volume1, volume2, data_range=data_range)
    return float(ssim_value)


def calculate_psnr(volume1, volume2):
    """Calculate PSNR between two volumes"""
    mse = np.mean((volume1 - volume2) ** 2)
    if mse == 0:
        return float('inf')
    
    max_pixel = max(volume1.max(), volume2.max())
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return float(psnr)


def calculate_mae(volume1, volume2):
    """Calculate Mean Absolute Error"""
    return float(np.mean(np.abs(volume1 - volume2)))


def calculate_rmse(volume1, volume2):
    """Calculate Root Mean Square Error"""
    return float(np.sqrt(np.mean((volume1 - volume2) ** 2)))


def calculate_me(volume1, volume2):
    """Calculate Mean Error (bias)"""
    return float(np.mean(volume1 - volume2))


def calculate_cnr(volume, signal_threshold=0.7, background_threshold=0.2):
    """Calculate Contrast-to-Noise Ratio (CNR) for bone SPECT images"""
    try:
        max_intensity = np.max(volume)
        
        if max_intensity == 0:
            return 0.0
        
        signal_mask = volume > (signal_threshold * max_intensity)
        background_mask = volume < (background_threshold * max_intensity)
        
        if np.sum(signal_mask) < 10 or np.sum(background_mask) < 10:
            logger.warning("Insufficient pixels in signal or background regions for CNR calculation")
            return 0.0
        
        signal_intensities = volume[signal_mask]
        background_intensities = volume[background_mask]
        
        mean_signal = np.mean(signal_intensities)
        mean_background = np.mean(background_intensities)
        std_background = np.std(background_intensities)
        
        if std_background == 0:
            return 0.0
        
        cnr = np.abs(mean_signal - mean_background) / std_background
        
        return float(cnr)
        
    except Exception as e:
        logger.error(f"Error calculating CNR: {str(e)}")
        return 0.0


# =====================================================================
# DICOM METADATA FUNCTIONS
# =====================================================================

def copy_comprehensive_metadata(source_dcm, target_dcm, pixel_data):
    """Copy comprehensive DICOM metadata from source to target"""
    
    # Patient Information
    patient_tags = [
        'PatientName', 'PatientID', 'PatientBirthDate', 'PatientSex',
        'PatientAge', 'PatientWeight', 'PatientSize'
    ]
    
    # Study Information
    study_tags = [
        'StudyDate', 'StudyTime', 'StudyDescription', 'StudyInstanceUID',
        'StudyID', 'AccessionNumber', 'ReferringPhysicianName'
    ]
    
    # Series Information
    series_tags = [
        'SeriesDate', 'SeriesTime', 'Modality', 'SeriesInstanceUID',
        'SeriesNumber', 'BodyPartExamined', 'PatientPosition',
        'ProtocolName', 'FrameOfReferenceUID'
    ]
    
    # Equipment Information
    equipment_tags = [
        'Manufacturer', 'ManufacturerModelName', 'DeviceSerialNumber',
        'SoftwareVersions', 'InstitutionName', 'InstitutionalDepartmentName',
        'StationName'
    ]
    
    # Image Acquisition Information
    acquisition_tags = [
        'AcquisitionDate', 'AcquisitionTime', 'ImageType',
        'SliceThickness', 'SpacingBetweenSlices', 'KVP',
        'DataCollectionDiameter', 'ReconstructionDiameter',
        'GantryDetectorTilt', 'TableHeight', 'RotationDirection',
        'ExposureTime', 'XRayTubeCurrent', 'Exposure',
        'FilterType', 'GeneratorPower', 'FocalSpots',
        'ConvolutionKernel', 'ImageOrientationPatient',
        'ImagePositionPatient', 'SliceLocation'
    ]
    
    # Nuclear Medicine Specific
    nm_tags = [
        'RadiopharmaceuticalInformationSequence', 'Radiopharmaceutical',
        'RadiopharmaceuticalRoute', 'RadiopharmaceuticalVolume',
        'RadionuclideTotalDose', 'RadionuclideHalfLife',
        'RadionuclidePositronFraction', 'RadiopharmaceuticalStartTime',
        'RadiopharmaceuticalStopTime', 'RadionuclideCodeSequence',
        'EnergyWindowRangeSequence', 'EnergyWindowInformationSequence',
        'DetectorInformationSequence', 'CollimatorType',
        'CollimatorGridName', 'TypeOfDetectorMotion',
        'RotationInformationSequence', 'NumberOfFramesInRotation',
        'AngularStep', 'StartAngle', 'RadialPosition',
        'ScanArc', 'TableHeight', 'TableTraverse',
        'CountsAccumulated', 'AcquisitionTerminationCondition',
        'ActualFrameDuration'
    ]
    
    # Copy all tags
    all_tags = patient_tags + study_tags + series_tags + equipment_tags + acquisition_tags + nm_tags
    
    for tag in all_tags:
        if hasattr(source_dcm, tag):
            try:
                setattr(target_dcm, tag, getattr(source_dcm, tag))
            except Exception as e:
                logger.debug(f"Could not copy tag {tag}: {str(e)}")
    
    # Update pixel data specific tags
    target_dcm.SamplesPerPixel = 1
    target_dcm.PhotometricInterpretation = "MONOCHROME2"
    target_dcm.BitsAllocated = 16
    target_dcm.BitsStored = 16
    target_dcm.HighBit = 15
    target_dcm.PixelRepresentation = 0
    
    # Update window center/width if present
    if hasattr(source_dcm, 'WindowCenter'):
        target_dcm.WindowCenter = source_dcm.WindowCenter
    if hasattr(source_dcm, 'WindowWidth'):
        target_dcm.WindowWidth = source_dcm.WindowWidth
    
    # Update rescale intercept/slope if present
    if hasattr(source_dcm, 'RescaleIntercept'):
        target_dcm.RescaleIntercept = source_dcm.RescaleIntercept
    if hasattr(source_dcm, 'RescaleSlope'):
        target_dcm.RescaleSlope = source_dcm.RescaleSlope
    
    return target_dcm


# =====================================================================
# MODEL LOADING AND INFERENCE
# =====================================================================

def load_model(model_path, device):
    """Load trained model"""
    logger.info(f"Loading model from: {model_path}")
    
    model = EnhancedUNet3D(
        base_channels=Config.BASE_CHANNELS,
        dropout=Config.DROPOUT_RATE
    ).to(device)
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        epoch = checkpoint.get('epoch', 'unknown')
        logger.info(f"Loaded model from epoch {epoch}")
        
        if 'ssim' in checkpoint:
            logger.info(f"Model SSIM: {checkpoint['ssim']:.4f}")
        else:
            logger.info("Model SSIM: unknown")
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    logger.info("Model loaded successfully")
    
    return model


def generate_reconstruction(model, input_volume, device):
    """Generate reconstruction using model"""
    with torch.no_grad():
        input_tensor = torch.from_numpy(input_volume).unsqueeze(0).unsqueeze(0).float().to(device)
        output_tensor = model(input_tensor)
        output_volume = output_tensor.squeeze().cpu().numpy()
    
    return output_volume


# =====================================================================
# FILE PROCESSING
# =====================================================================

def process_file(model, test_file, original_dir, output_dir, device):
    """Process single test file"""
    
    # Load test file (sixteenth-projection)
    input_volume, test_dcm, input_max, success = load_dicom_volume(test_file, Config.INPUT_SHAPE)
    if not success:
        return None
    
    # Find and load original file (full-projection)
    original_file = find_original_file(test_file, original_dir)
    if original_file is None:
        return None
    
    target_volume, original_dcm, target_max, success = load_dicom_volume(original_file, Config.INPUT_SHAPE)
    if not success:
        return None
    
    # Generate reconstruction
    generated_volume = generate_reconstruction(model, input_volume, device)
    
    # Calculate metrics (on normalized data)
    ssim_value = calculate_ssim_3d(generated_volume, target_volume)
    psnr = calculate_psnr(generated_volume, target_volume)
    mae = calculate_mae(generated_volume, target_volume)
    rmse = calculate_rmse(generated_volume, target_volume)
    me = calculate_me(generated_volume, target_volume)
    
    # Calculate CNR for both generated and target volumes
    cnr_generated = calculate_cnr(
        generated_volume,
        signal_threshold=Config.CNR_SIGNAL_THRESHOLD,
        background_threshold=Config.CNR_BACKGROUND_THRESHOLD
    )
    
    cnr_target = calculate_cnr(
        target_volume,
        signal_threshold=Config.CNR_SIGNAL_THRESHOLD,
        background_threshold=Config.CNR_BACKGROUND_THRESHOLD
    )
    
    # Calculate CNR preservation
    if cnr_target > 0:
        cnr_preservation = (cnr_generated / cnr_target) * 100
    else:
        cnr_preservation = 0.0
    
    # Denormalize for saving
    generated_volume_denorm = generated_volume * target_max
    generated_volume_uint16 = np.clip(generated_volume_denorm, 0, 65535).astype(np.uint16)
    
    # Create output DICOM
    output_dcm = pydicom.dcmread(original_file, force=True)
    
    # Copy comprehensive metadata
    output_dcm = copy_comprehensive_metadata(original_dcm, output_dcm, generated_volume_uint16)
    
    # CRITICAL: Change to uncompressed transfer syntax
    output_dcm.file_meta.TransferSyntaxUID = uid.ExplicitVRLittleEndian
    
    # Update pixel array
    output_dcm.PixelData = generated_volume_uint16.tobytes()
    
    # Update image dimensions
    if generated_volume_uint16.ndim == 3:
        output_dcm.Rows = generated_volume_uint16.shape[1]
        output_dcm.Columns = generated_volume_uint16.shape[2]
        output_dcm.NumberOfFrames = generated_volume_uint16.shape[0]
    else:
        output_dcm.Rows = generated_volume_uint16.shape[0]
        output_dcm.Columns = generated_volume_uint16.shape[1]
    
    # Add generation information
    output_dcm.SeriesDescription = f"UNet3D Generated - {output_dcm.SeriesDescription if hasattr(output_dcm, 'SeriesDescription') else 'Bone SPECT'}"
    # Include all quality metrics (SSIM, PSNR, MAE, RMSE, ME, CNR) in the comment
    output_dcm.ImageComments = (
        f"Generated by UNet3D | "
        f"SSIM: {ssim_value:.4f} | PSNR: {psnr:.2f} | "
        f"MAE: {mae:.6f} | RMSE: {rmse:.6f} | ME: {me:.6f} | "
        f"CNR: {cnr_generated:.2f}"
    )
    
    # Save output file
    output_filename = os.path.basename(test_file)
    output_path = os.path.join(output_dir, output_filename)
    output_dcm.save_as(output_path, enforce_file_format=True)
    
    return {
        'filename': output_filename,
        'ssim': ssim_value,
        'psnr': psnr,
        'mae': mae,
        'rmse': rmse,
        'me': me,
        'cnr_generated': cnr_generated,
        'cnr_target': cnr_target,
        'cnr_preservation': cnr_preservation
    }


# =====================================================================
# MAIN PROCESSING
# =====================================================================

def main():
    """Main processing pipeline"""
    
    logger.info("="*70)
    logger.info("SPECT Bone Reconstruction Generator - SIXTEENTH PROJECTION VERSION")
    logger.info("="*70)
    
    # STEP 1: Find correct TEST directory
    logger.info("\nSTEP 1: Finding TEST directory...")
    best_fold = resolve_best_fold()
    logger.info(f"Using best fold: Fold {best_fold}")
    Config.TEST_DIR = find_test_directory()
    
    if Config.TEST_DIR is None:
        logger.error("\n❌ ERROR: Could not find TEST directory!")
        logger.error("\nPlease check the following:")
        logger.error(f"1. Base directory exists: {Config.BASE_DIR}")
        logger.error(f"2. KFold directory exists: {Config.KFOLD_DIR}")
        logger.error(f"3. Fold_{Config.BEST_FOLD}/Test directory exists")
        logger.error("\nTried these paths:")
        for path in Config.POSSIBLE_TEST_DIRS:
            logger.error(f"   - {path}")
        return
    
    logger.info(f"\n✅ TEST directory found: {Config.TEST_DIR}")
    
    # STEP 2: Verify other directories
    logger.info("\nSTEP 2: Verifying directories...")
    
    if not os.path.exists(Config.ORIGINAL_DIR):
        logger.error(f"❌ ORIGINAL directory not found: {Config.ORIGINAL_DIR}")
        return
    logger.info(f"✅ ORIGINAL directory: {Config.ORIGINAL_DIR}")
    
    if not os.path.exists(Config.BEST_MODEL):
        logger.error(f"❌ Model not found: {Config.BEST_MODEL}")
        return
    logger.info(f"✅ Model found: {Config.BEST_MODEL}")
    
    # Create output directory
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    logger.info(f"✅ Output directory: {Config.OUTPUT_DIR}")
    
    # STEP 3: Setup device
    logger.info("\nSTEP 3: Setting up device...")
    device = torch.device(Config.DEVICE)
    logger.info(f"Using device: {device}")
    
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.empty_cache()
    
    # STEP 4: Load model
    logger.info("\nSTEP 4: Loading model...")
    model = load_model(Config.BEST_MODEL, device)
    
    # STEP 5: Get test files
    logger.info("\nSTEP 5: Loading test files...")
    test_files = sorted([
        os.path.join(Config.TEST_DIR, f) 
        for f in os.listdir(Config.TEST_DIR) 
        if f.endswith('.dcm')
    ])
    
    logger.info(f"Found {len(test_files)} test files")
    
    if len(test_files) == 0:
        logger.error("❌ No .dcm files found in TEST directory!")
        return
    
    # STEP 6: Process files
    logger.info("\nSTEP 6: Processing files...")
    logger.info("="*70)
    
    results = []
    
    for test_file in tqdm(test_files, desc="Generating reconstructions"):
        result = process_file(model, test_file, Config.ORIGINAL_DIR, Config.OUTPUT_DIR, device)
        
        if result is not None:
            results.append(result)
            logger.info(
                f"{result['filename']}: "
                f"SSIM={result['ssim']:.4f}, "
                f"PSNR={result['psnr']:.2f} dB, "
                f"MAE={result['mae']:.6f}, "
                f"RMSE={result['rmse']:.6f}, "
                f"ME={result['me']:.6f}, "
                f"CNR={result['cnr_generated']:.2f} "
                f"({result['cnr_preservation']:.1f}% of target)"
            )
    
    logger.info("")
    logger.info(f"Successfully processed {len(results)}/{len(test_files)} files")
    
    # STEP 7: Generate reports
    if len(results) > 0:
        logger.info("\nSTEP 7: Generating reports...")
        
        avg_metrics = {
            'ssim': np.mean([r['ssim'] for r in results]),
            'psnr': np.mean([r['psnr'] for r in results]),
            'mae': np.mean([r['mae'] for r in results]),
            'rmse': np.mean([r['rmse'] for r in results]),
            'me': np.mean([r['me'] for r in results]),
            'cnr_generated': np.mean([r['cnr_generated'] for r in results]),
            'cnr_target': np.mean([r['cnr_target'] for r in results]),
            'cnr_preservation': np.mean([r['cnr_preservation'] for r in results])
        }
        
        # Save summary report
        summary_path = os.path.join(Config.OUTPUT_DIR, "generation_summary.txt")
        with open(summary_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("SPECT Bone Reconstruction - Generation Summary (Sixteenth Projection)\n")
            f.write("="*70 + "\n\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Model: {Config.BEST_MODEL}\n")
            f.write(f"Test Directory: {Config.TEST_DIR}\n")
            f.write(f"Original Directory: {Config.ORIGINAL_DIR}\n")
            f.write(f"Output Directory: {Config.OUTPUT_DIR}\n\n")
            
            f.write(f"Total Files Processed: {len(results)}/{len(test_files)}\n\n")
            
            f.write("AVERAGE METRICS\n")
            f.write("-"*70 + "\n")
            f.write(f"SSIM:               {avg_metrics['ssim']:.6f}\n")
            f.write(f"PSNR:               {avg_metrics['psnr']:.4f} dB\n")
            f.write(f"MAE:                {avg_metrics['mae']:.6f}\n")
            f.write(f"RMSE:               {avg_metrics['rmse']:.6f}\n")
            f.write(f"ME:                 {avg_metrics['me']:.6f}\n")
            f.write(f"CNR (Generated):    {avg_metrics['cnr_generated']:.4f}\n")
            f.write(f"CNR (Target):       {avg_metrics['cnr_target']:.4f}\n")
            f.write(f"CNR Preservation:   {avg_metrics['cnr_preservation']:.2f}%\n\n")
            
            f.write("INDIVIDUAL FILE METRICS\n")
            f.write("-"*70 + "\n")
            for r in results:
                f.write(f"\n{r['filename']}:\n")
                f.write(f"  SSIM:               {r['ssim']:.6f}\n")
                f.write(f"  PSNR:               {r['psnr']:.4f} dB\n")
                f.write(f"  MAE:                {r['mae']:.6f}\n")
                f.write(f"  RMSE:               {r['rmse']:.6f}\n")
                f.write(f"  ME:                 {r['me']:.6f}\n")
                f.write(f"  CNR (Generated):    {r['cnr_generated']:.4f}\n")
                f.write(f"  CNR (Target):       {r['cnr_target']:.4f}\n")
                f.write(f"  CNR Preservation:   {r['cnr_preservation']:.2f}%\n")
        
        # Save JSON summary
        json_summary = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_path': Config.BEST_MODEL,
            'test_directory': Config.TEST_DIR,
            'original_directory': Config.ORIGINAL_DIR,
            'output_directory': Config.OUTPUT_DIR,
            'cnr_parameters': {
                'signal_threshold': Config.CNR_SIGNAL_THRESHOLD,
                'background_threshold': Config.CNR_BACKGROUND_THRESHOLD
            },
            'total_files': len(results),
            'total_attempted': len(test_files),
            'average_metrics': avg_metrics,
            'individual_results': results
        }
        
        json_path = os.path.join(Config.OUTPUT_DIR, "generation_summary.json")
        with open(json_path, 'w') as f:
            json.dump(json_summary, f, indent=4)

        # Save per-file metrics as CSV (SSIM, PSNR, MAE, RMSE, ME, CNR, CNR preservation)
        csv_path = os.path.join(Config.OUTPUT_DIR, "generation_metrics.csv")
        csv_columns = [
            'filename', 'ssim', 'psnr', 'mae', 'rmse', 'me',
            'cnr_generated', 'cnr_target', 'cnr_preservation'
        ]
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=csv_columns)
            writer.writeheader()
            # One row per processed file
            for r in results:
                writer.writerow({col: r.get(col, '') for col in csv_columns})
            # Append an AVERAGE row summarizing all files
            writer.writerow({
                'filename': 'AVERAGE',
                'ssim': avg_metrics['ssim'],
                'psnr': avg_metrics['psnr'],
                'mae': avg_metrics['mae'],
                'rmse': avg_metrics['rmse'],
                'me': avg_metrics['me'],
                'cnr_generated': avg_metrics['cnr_generated'],
                'cnr_target': avg_metrics['cnr_target'],
                'cnr_preservation': avg_metrics['cnr_preservation']
            })
        logger.info(f"Per-file metrics CSV saved to: {csv_path}")
        
        # Print final summary
        logger.info("")
        logger.info("="*70)
        logger.info("GENERATION SUMMARY")
        logger.info("="*70)
        logger.info(f"\nAverage Metrics ({len(results)} files):")
        logger.info(f"  SSIM:               {avg_metrics['ssim']:.6f}")
        logger.info(f"  PSNR:               {avg_metrics['psnr']:.4f} dB")
        logger.info(f"  MAE:                {avg_metrics['mae']:.6f}")
        logger.info(f"  RMSE:               {avg_metrics['rmse']:.6f}")
        logger.info(f"  ME:                 {avg_metrics['me']:.6f}")
        logger.info(f"  CNR (Generated):    {avg_metrics['cnr_generated']:.4f}")
        logger.info(f"  CNR (Target):       {avg_metrics['cnr_target']:.4f}")
        logger.info(f"  CNR Preservation:   {avg_metrics['cnr_preservation']:.2f}%")
        logger.info(f"\nResults saved to: {Config.OUTPUT_DIR}")
        logger.info(f"  - Summary report: {summary_path}")
        logger.info(f"  - JSON summary: {json_path}")
        logger.info(f"  - Generated DICOM files: {len(results)} files")
        logger.info("="*70)
    
    else:
        logger.warning("❌ No files were successfully processed")
    
    # Cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    
    logger.info("\n✅ Generation completed!")


if __name__ == "__main__":
    main()