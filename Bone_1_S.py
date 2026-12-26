import os
import shutil
import logging
import numpy as np
import pydicom
import torch
from torch.utils.data import DataLoader
from skimage.metrics import structural_similarity as ssim
from sklearn.model_selection import KFold
import warnings
import json
import csv
from datetime import datetime
import sys

warnings.filterwarnings('ignore')

# ========== LOGGING SETUP ==========
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('sixteenth_projection_training.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

for handler in logger.handlers:
    if isinstance(handler, logging.StreamHandler):
        try:
            if hasattr(handler.stream, 'reconfigure'):
                handler.stream.reconfigure(encoding='utf-8')
        except Exception:
            pass

# ========== UTILITY FUNCTIONS ==========

def save_csv_data(data_list, filename, headers=None):
    """Save list of dicts or rows to CSV file"""
    try:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            if not data_list:
                return
            if isinstance(data_list[0], dict):
                fieldnames = data_list[0].keys()
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(data_list)
            else:
                writer = csv.writer(f)
                if headers:
                    writer.writerow(headers)
                writer.writerows(data_list)
        logger.info(f"CSV data saved: {filename}")
    except Exception as e:
        logger.error(f"Error saving CSV {filename}: {e}")


def validate_and_fix_uid(uid_value):
    """Validate DICOM UID; generate new one if invalid"""
    try:
        if not uid_value or str(uid_value).strip() == "":
            return pydicom.uid.generate_uid()

        uid_clean = str(uid_value).strip().strip('.')

        if not uid_clean or not all(c.isdigit() or c == '.' for c in uid_clean):
            return pydicom.uid.generate_uid()
        if '..' in uid_clean or len(uid_clean) > 64:
            return pydicom.uid.generate_uid()

        for component in uid_clean.split('.'):
            if not component or not component.isdigit():
                return pydicom.uid.generate_uid()

        return uid_clean
    except Exception:
        return pydicom.uid.generate_uid()


def sanitize_dicom_metadata(dicom_obj):
    """Sanitize DICOM metadata for uncompressed storage"""
    try:
        dicom_obj.SOPInstanceUID = validate_and_fix_uid(
            getattr(dicom_obj, 'SOPInstanceUID', None)
        )
        if hasattr(dicom_obj, 'StudyInstanceUID'):
            dicom_obj.StudyInstanceUID = validate_and_fix_uid(dicom_obj.StudyInstanceUID)
        if hasattr(dicom_obj, 'SeriesInstanceUID'):
            dicom_obj.SeriesInstanceUID = validate_and_fix_uid(dicom_obj.SeriesInstanceUID)

        if hasattr(dicom_obj, 'file_meta') and dicom_obj.file_meta:
            if hasattr(dicom_obj.file_meta, 'MediaStorageSOPInstanceUID'):
                dicom_obj.file_meta.MediaStorageSOPInstanceUID = dicom_obj.SOPInstanceUID
            dicom_obj.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

        required_tags = {
            'SoftwareVersions': 'Sixteenth_Projection_Preprocessing_v3.0',
            'Modality': 'OT',
            'PhotometricInterpretation': 'MONOCHROME2',
            'SamplesPerPixel': 1,
            'BitsAllocated': 16,
            'BitsStored': 16,
            'HighBit': 15,
            'PixelRepresentation': 0
        }
        for tag_name, default_value in required_tags.items():
            setattr(dicom_obj, tag_name, default_value)

        for tag in ['WindowCenter', 'WindowWidth', 'RescaleIntercept',
                     'RescaleSlope', 'SmallestImagePixelValue', 'LargestImagePixelValue']:
            if hasattr(dicom_obj, tag):
                delattr(dicom_obj, tag)

    except Exception as e:
        logger.error(f"DICOM sanitization failed: {e}")


# ========== DATA LOADING AND PREPROCESSING ==========

def load_dicom_file(file_path):
    """Load and validate DICOM file with compression handling.
    Returns (pixel_array, dicom_object, success_flag)"""
    try:
        dicom_data = pydicom.dcmread(file_path, force=True)

        if hasattr(dicom_data, 'file_meta') and dicom_data.file_meta:
            if dicom_data.file_meta.TransferSyntaxUID.is_compressed:
                dicom_data.decompress()

        sanitize_dicom_metadata(dicom_data)

        if not hasattr(dicom_data, 'pixel_array'):
            raise ValueError("No pixel data found")

        pixel_array = dicom_data.pixel_array
        if pixel_array is None or pixel_array.size == 0:
            raise ValueError("Empty pixel array")

        pixel_array = np.array(pixel_array, copy=True)

        if pixel_array.dtype != np.uint16:
            if pixel_array.max() <= 1.0:
                pixel_array = (pixel_array * 65535).astype(np.uint16)
            elif pixel_array.dtype == np.int16:
                pixel_array = pixel_array.astype(np.int32) + 32768
                pixel_array = np.clip(pixel_array, 0, 65535).astype(np.uint16)
            else:
                pixel_array = np.clip(pixel_array, 0, 65535).astype(np.uint16)

        return pixel_array, dicom_data, True

    except Exception as e:
        logger.error(f"Failed to load DICOM file {file_path}: {e}")
        return None, None, None


def ensure_volume_shape(volume_data, target_shape=(64, 128, 128)):
    """Adjust frame count to target; keep spatial dimensions unchanged"""
    if volume_data.ndim == 2:
        volume_data = np.expand_dims(volume_data, axis=0)

    if volume_data.ndim == 3:
        frames, height, width = volume_data.shape
    else:
        logger.warning(f"Unexpected volume shape: {volume_data.shape}")
        return volume_data

    target_frames = target_shape[0]
    if frames < target_frames:
        padding = np.zeros((target_frames - frames, height, width), dtype=volume_data.dtype)
        volume_data = np.concatenate([volume_data, padding], axis=0)
    elif frames > target_frames:
        volume_data = volume_data[:target_frames, :, :]

    return volume_data


def normalize_volume(volume):
    """Min-Max normalize volume to [0, 1]"""
    volume = volume.astype(np.float32)
    vmin = np.min(volume)
    vmax = np.max(volume)
    if vmax > vmin:
        volume = (volume - vmin) / (vmax - vmin)
    return volume


# ========== SIXTEENTH PROJECTION PROCESSING ==========

def create_sixteenth_projection(volume_data, projection_type='alternating'):
    """Create sixteenth projection: keep every 16th frame, zero-fill others.

    Args:
        volume_data: 3D array (frames, height, width)
        projection_type: 'alternating' keeps frames 0, 16, 32, 48

    Returns:
        sixteenth_volume: Same shape as input; 4 frames with data, 60 zeros
    """
    frames, height, width = volume_data.shape
    sixteenth_volume = np.zeros_like(volume_data, dtype=volume_data.dtype)

    if projection_type == 'alternating':
        selected_indices = np.arange(0, frames, 16)
        sixteenth_volume[selected_indices] = volume_data[selected_indices]
    else:
        raise ValueError(f"Unknown projection type: {projection_type}")

    logger.info(f"Sixteenth projection created: {frames} total frames, "
                f"{len(selected_indices)} with data, "
                f"{frames - len(selected_indices)} zeroed")
    return sixteenth_volume


# ========== QUALITY METRICS (4 metrics) ==========

def calculate_quality_metrics(original, reconstructed):
    """Calculate 4 quality metrics using shared normalization.

    Normalization is based on the original volume's min/max so that
    both volumes are mapped to [0, 1] on the same intensity scale.

    Metrics:
        1. SSIM - Structural Similarity Index
        2. PSNR - Peak Signal-to-Noise Ratio (dB)
        3. MAE  - Mean Absolute Error
        4. ME   - Mean Error (bias indicator; positive = overestimation)

    Args:
        original: Ground truth volume (frames, H, W)
        reconstructed: Processed volume (frames, H, W)

    Returns:
        dict with keys 'ssim', 'psnr', 'mae', 'me' or None on failure
    """
    try:
        if original.shape != reconstructed.shape:
            logger.warning(f"Shape mismatch: {original.shape} vs {reconstructed.shape}")
            return None

        # Shared normalization based on original's min/max
        orig_f = original.astype(np.float32)
        recon_f = reconstructed.astype(np.float32)

        global_min = np.min(orig_f)
        global_max = np.max(orig_f)

        if global_max > global_min:
            orig_norm = (orig_f - global_min) / (global_max - global_min)
            recon_norm = (recon_f - global_min) / (global_max - global_min)
        else:
            orig_norm = np.zeros_like(orig_f)
            recon_norm = np.zeros_like(recon_f)

        # 1. SSIM
        ssim_value = ssim(orig_norm, recon_norm, data_range=1.0, channel_axis=None)

        # Error map (reconstructed - original)
        diff = recon_norm - orig_norm
        mse = np.mean(diff ** 2)

        # 2. PSNR
        if mse == 0:
            psnr_value = float('inf')
        else:
            psnr_value = 10.0 * np.log10(1.0 / mse)

        # 3. MAE
        mae_value = np.mean(np.abs(diff))

        # 4. ME (bias)
        me_value = np.mean(diff)

        return {
            'ssim': float(ssim_value),
            'psnr': float(psnr_value),
            'mae': float(mae_value),
            'me': float(me_value)
        }

    except Exception as e:
        logger.error(f"Error calculating quality metrics: {e}")
        return None


# ========== DICOM SAVE ==========

def save_dicom_volume(volume_data, original_dicom, output_path, description="Processed"):
    """Save 3D volume as multi-frame DICOM with metadata from original."""
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Try copy-based approach first
        try:
            new_dicom = original_dicom.copy()
            new_dicom.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
            for attr in ['DerivationDescription', 'DerivationCodeSequence',
                         'SourceImageSequence', 'ReferencedImageSequence',
                         'WindowCenter', 'WindowWidth', 'RescaleIntercept',
                         'RescaleSlope', 'SmallestImagePixelValue', 'LargestImagePixelValue']:
                if hasattr(new_dicom, attr):
                    delattr(new_dicom, attr)
        except Exception:
            new_dicom = pydicom.Dataset()
            for tag in ['PatientName', 'PatientID', 'PatientBirthDate', 'PatientSex',
                        'StudyDate', 'StudyTime', 'StudyDescription', 'StudyID',
                        'SeriesNumber', 'Modality',
                        'Manufacturer', 'ManufacturerModelName', 'InstitutionName']:
                if hasattr(original_dicom, tag):
                    setattr(new_dicom, tag, getattr(original_dicom, tag))

        new_dicom.SOPInstanceUID = pydicom.uid.generate_uid()
        new_dicom.StudyInstanceUID = validate_and_fix_uid(
            getattr(original_dicom, 'StudyInstanceUID', None)
        )
        new_dicom.SeriesInstanceUID = pydicom.uid.generate_uid()
        new_dicom.SeriesDescription = description

        frames, height, width = volume_data.shape
        new_dicom.Rows = height
        new_dicom.Columns = width
        new_dicom.NumberOfFrames = frames

        if volume_data.dtype != np.uint16:
            volume_data = normalize_volume(volume_data)
            volume_data = (volume_data * 65535).astype(np.uint16)

        volume_data = np.ascontiguousarray(volume_data, dtype=np.uint16)
        new_dicom.PixelData = volume_data.tobytes()

        now = datetime.now()
        new_dicom.StudyDate = now.strftime('%Y%m%d')
        new_dicom.StudyTime = now.strftime('%H%M%S')
        new_dicom.SeriesDate = now.strftime('%Y%m%d')
        new_dicom.SeriesTime = now.strftime('%H%M%S')

        sanitize_dicom_metadata(new_dicom)

        file_meta = pydicom.dataset.FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = '1.2.840.10008.5.1.4.1.1.7'
        file_meta.MediaStorageSOPInstanceUID = new_dicom.SOPInstanceUID
        file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = pydicom.uid.generate_uid()
        new_dicom.file_meta = file_meta

        try:
            new_dicom.save_as(output_path, enforce_file_format=True)
        except Exception:
            pydicom.dcmwrite(output_path, new_dicom, enforce_file_format=True)

        return True

    except Exception as e:
        logger.error(f"Failed to save DICOM volume to {output_path}: {e}")
        try:
            fallback_path = output_path.replace('.dcm', '_fallback.npy')
            os.makedirs(os.path.dirname(fallback_path), exist_ok=True)
            np.save(fallback_path, volume_data)
            logger.info(f"Saved fallback numpy file: {fallback_path}")
        except Exception as fe:
            logger.error(f"Fallback save also failed: {fe}")
        return False


# ========== SINGLE FILE PROCESSING ==========

def process_single_file(file_path, output_dir, projection_type='alternating'):
    """Process one DICOM file: create sixteenth projection, compute metrics, save both volumes."""
    try:
        filename = os.path.basename(file_path)
        logger.info(f"Processing: {filename}")

        pixel_array, dicom_data, success = load_dicom_file(file_path)
        if not success or pixel_array is None:
            return None

        volume_data = ensure_volume_shape(pixel_array, target_shape=(64, 128, 128))
        sixteenth_volume = create_sixteenth_projection(volume_data, projection_type)

        # Quality metrics: full original vs sixteenth projection (shared normalization)
        metrics_result = calculate_quality_metrics(volume_data, sixteenth_volume)

        if metrics_result:
            frames = volume_data.shape[0]
            selected_count = len(np.arange(0, frames, 16))
            metrics = {
                'filename': filename,
                'original_frames': frames,
                'sixteenth_frames_with_data': selected_count,
                'sixteenth_frames_total': sixteenth_volume.shape[0],
                'reduction_ratio': f"1/{frames // selected_count}",
                'ssim': metrics_result['ssim'],
                'psnr': metrics_result['psnr'],
                'mae': metrics_result['mae'],
                'me': metrics_result['me']
            }
        else:
            metrics = None

        # Save sixteenth and full volumes as DICOM
        sixteenth_path = os.path.join(output_dir, 'Sixteenth_Projection', filename)
        save_ok_sixteenth = save_dicom_volume(
            sixteenth_volume, dicom_data, sixteenth_path,
            description="Sixteenth_Projection_Input_64Frames_4Data_60Zeros"
        )

        full_path = os.path.join(output_dir, 'Full_Volume', filename)
        save_ok_full = save_dicom_volume(
            volume_data, dicom_data, full_path,
            description="Full_Volume_Target_64Frames"
        )

        if save_ok_sixteenth and save_ok_full:
            logger.info(f"OK: {filename} | Sixteenth: 4 data + 60 zeros | Full: 64 data")
            if metrics:
                logger.info(f"  SSIM={metrics['ssim']:.4f}  PSNR={metrics['psnr']:.2f}dB  "
                            f"MAE={metrics['mae']:.4f}  ME={metrics['me']:.6f}")
            return metrics
        else:
            logger.error(f"Save failed for: {filename}")
            return None

    except Exception as e:
        logger.error(f"Error processing {file_path}: {e}")
        return None


# ========== BATCH PROCESSING ==========

def process_sixteenth_projection_data(base_dir, debug_first_file=False,
                                      projection_type='alternating'):
    """Process all DICOM files in Data_Bone directory."""
    try:
        data_dir = os.path.join(base_dir, "Data_Bone")
        results_dir = os.path.join(base_dir, "1_PreProcessing_Sixteenth")

        if not os.path.exists(data_dir):
            logger.error(f"Data directory not found: {data_dir}")
            return None, None

        os.makedirs(os.path.join(results_dir, 'Sixteenth_Projection'), exist_ok=True)
        os.makedirs(os.path.join(results_dir, 'Full_Volume'), exist_ok=True)
        os.makedirs(os.path.join(results_dir, 'Reports'), exist_ok=True)

        dicom_files = [f for f in os.listdir(data_dir) if f.endswith('.dcm')]
        if not dicom_files:
            logger.error(f"No DICOM files found in {data_dir}")
            return None, None

        logger.info(f"Found {len(dicom_files)} DICOM files")
        if debug_first_file:
            logger.info("DEBUG MODE: Processing only first file")
            dicom_files = dicom_files[:1]

        quality_metrics = []
        processed_count = 0
        failed_count = 0

        for idx, filename in enumerate(dicom_files, 1):
            file_path = os.path.join(data_dir, filename)
            logger.info(f"\nFile {idx}/{len(dicom_files)}: {filename}")

            metrics = process_single_file(file_path, results_dir,
                                          projection_type=projection_type)
            if metrics:
                quality_metrics.append(metrics)
                processed_count += 1
            else:
                failed_count += 1

        if quality_metrics:
            metrics_path = os.path.join(results_dir, "Reports", "quality_metrics_sixteenth.csv")
            save_csv_data(quality_metrics, metrics_path)

        stats = {
            'total_files': len(dicom_files),
            'processed_successfully': processed_count,
            'failed': failed_count,
            'quality_metrics': quality_metrics,
            'projection_type': projection_type
        }

        logger.info(f"\nBatch complete: {processed_count}/{len(dicom_files)} OK, "
                     f"{failed_count} failed")
        return results_dir, stats

    except Exception as e:
        logger.error(f"Error in batch processing: {e}")
        return None, None


# ========== K-FOLD DATASET CREATION ==========

def create_kfold_datasets(base_dir, results_dir, n_splits=5, test_ratio=0.1):
    """Create 5-fold cross-validation datasets.
    Hold-out test set (10%) is fixed across all folds.
    Remaining 90% is split into train/val via KFold.
    Final ratio per fold: Train~72%, Val~18%, Test=10%
    """
    try:
        sixteenth_dir = os.path.join(results_dir, 'Sixteenth_Projection')
        full_dir = os.path.join(results_dir, 'Full_Volume')

        sixteenth_files = sorted([f for f in os.listdir(sixteenth_dir) if f.endswith('.dcm')])
        full_files = sorted([f for f in os.listdir(full_dir) if f.endswith('.dcm')])

        if len(sixteenth_files) != len(full_files):
            logger.error("Mismatch between sixteenth and full volume file counts")
            return None

        total_files = len(sixteenth_files)
        test_size = int(total_files * test_ratio)

        logger.info(f"Creating {n_splits}-fold datasets from {total_files} files")
        logger.info(f"Hold-out test: {test_size} files ({test_size/total_files*100:.1f}%)")

        np.random.seed(42)
        shuffled = np.random.permutation(total_files)
        test_indices = shuffled[:test_size]
        train_val_indices = shuffled[test_size:]
        test_files = [sixteenth_files[i] for i in test_indices]

        kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        kfold_base = os.path.join(results_dir, 'KFold')
        os.makedirs(kfold_base, exist_ok=True)

        fold_info = []

        for fold, (train_idx, val_idx) in enumerate(kfold.split(train_val_indices), 1):
            logger.info(f"\nCreating Fold {fold}...")

            train_orig_idx = train_val_indices[train_idx]
            val_orig_idx = train_val_indices[val_idx]

            train_files = [sixteenth_files[i] for i in train_orig_idx]
            val_files = [sixteenth_files[i] for i in val_orig_idx]

            # Create directory structure
            for data_type in ['Sixteenth_Projection', 'Full_Volume']:
                for split in ['Train', 'Val', 'Test']:
                    os.makedirs(os.path.join(kfold_base, data_type,
                                             f'Fold_{fold}', split), exist_ok=True)

            # Copy files to fold directories
            src_dirs = {'Sixteenth_Projection': sixteenth_dir, 'Full_Volume': full_dir}
            split_map = {'Train': train_files, 'Val': val_files, 'Test': test_files}

            for data_type, src_dir in src_dirs.items():
                for split_name, file_list in split_map.items():
                    dst_dir = os.path.join(kfold_base, data_type,
                                           f'Fold_{fold}', split_name)
                    for fname in file_list:
                        shutil.copy2(os.path.join(src_dir, fname),
                                     os.path.join(dst_dir, fname))

            train_pct = len(train_files) / total_files * 100
            val_pct = len(val_files) / total_files * 100
            test_pct = len(test_files) / total_files * 100

            fold_info.append({
                'fold': fold,
                'train_size': len(train_files),
                'val_size': len(val_files),
                'test_size': len(test_files),
                'train_percentage': f"{train_pct:.1f}%",
                'val_percentage': f"{val_pct:.1f}%",
                'test_percentage': f"{test_pct:.1f}%",
                'train_files': train_files,
                'val_files': val_files,
                'test_files': test_files
            })

            logger.info(f"Fold {fold}: Train={len(train_files)} ({train_pct:.1f}%), "
                        f"Val={len(val_files)} ({val_pct:.1f}%), "
                        f"Test={len(test_files)} ({test_pct:.1f}%)")

        info_path = os.path.join(results_dir, "Reports", "kfold_splits_info.json")
        with open(info_path, 'w') as f:
            json.dump(fold_info, f, indent=2)
        logger.info(f"K-Fold info saved: {info_path}")

        return fold_info

    except Exception as e:
        logger.error(f"Error creating K-Fold datasets: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None


# ========== PYTORCH DATASET AND DATALOADER ==========

class SixteenthProjectionDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for sixteenth-projection data.
    Input:  64-frame volume (4 with data, 60 zeros)
    Target: 64-frame volume (all frames with data)
    """
    def __init__(self, sixteenth_dir, full_dir):
        self.sixteenth_dir = sixteenth_dir
        self.full_dir = full_dir
        self.sixteenth_files = sorted([f for f in os.listdir(sixteenth_dir) if f.endswith('.dcm')])
        self.full_files = sorted([f for f in os.listdir(full_dir) if f.endswith('.dcm')])
        if len(self.sixteenth_files) != len(self.full_files):
            raise ValueError("Mismatch between sixteenth and full volume files")

    def __len__(self):
        return len(self.sixteenth_files)

    def __getitem__(self, idx):
        sixteenth_data, _, _ = load_dicom_file(
            os.path.join(self.sixteenth_dir, self.sixteenth_files[idx]))
        full_data, _, _ = load_dicom_file(
            os.path.join(self.full_dir, self.full_files[idx]))

        sixteenth_norm = normalize_volume(sixteenth_data)
        full_norm = normalize_volume(full_data)

        sixteenth_tensor = torch.from_numpy(sixteenth_norm).unsqueeze(0).float()
        full_tensor = torch.from_numpy(full_norm).unsqueeze(0).float()

        return sixteenth_tensor, full_tensor, self.sixteenth_files[idx]


def create_fold_dataloaders(base_dir, fold, batch_size=1, num_workers=0):
    """Create Train/Val/Test DataLoaders for a given fold (1-5)."""
    try:
        results_dir = os.path.join(base_dir, "1_PreProcessing_Sixteenth")
        kfold_base = os.path.join(results_dir, "KFold")

        loaders = {}
        for split in ['Train', 'Val', 'Test']:
            sixteenth_dir = os.path.join(kfold_base, 'Sixteenth_Projection',
                                         f'Fold_{fold}', split)
            full_dir = os.path.join(kfold_base, 'Full_Volume',
                                    f'Fold_{fold}', split)

            if not os.path.exists(sixteenth_dir):
                logger.error(f"Directory not found: {sixteenth_dir}")
                return None

            dataset = SixteenthProjectionDataset(sixteenth_dir, full_dir)
            loaders[split.lower()] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(split == 'Train'),
                num_workers=num_workers
            )
            logger.info(f"Fold {fold} {split}: {len(dataset)} samples")

        return loaders

    except Exception as e:
        logger.error(f"Error creating DataLoaders for fold {fold}: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None


# ========== TESTING FUNCTIONS ==========

def test_sixteenth_projection_creation():
    """Quick test of sixteenth projection logic"""
    logger.info("Testing sixteenth projection creation...")
    test_vol = np.random.rand(64, 128, 128).astype(np.float32)
    sixteenth_vol = create_sixteenth_projection(test_vol, 'alternating')

    assert sixteenth_vol.shape[0] == 64, "Should maintain 64 frames"
    assert np.sum(sixteenth_vol != 0) > 0, "Should have non-zero values"
    assert np.all(sixteenth_vol[1:16] == 0) and np.all(sixteenth_vol[17:32] == 0) and np.all(sixteenth_vol[33:48] == 0), "Non-selected frames should be zero"
    assert np.allclose(sixteenth_vol[0::16], test_vol[0::16]), "Selected frames should match"
    logger.info("[OK] Sixteenth projection test passed!")


def test_dataloader():
    """Test DataLoader by loading one batch from each split"""
    try:
        logger.info("\n" + "=" * 70)
        logger.info("Testing DataLoader...")
        logger.info("=" * 70)

        base_dir = "E:\\Project_1\\Bone_Sixteenth"
        kfold_base = os.path.join(base_dir, "1_PreProcessing_Sixteenth", "KFold")

        if not os.path.exists(kfold_base):
            logger.error(f"KFold directory not found: {kfold_base}")
            return False

        dataloaders = create_fold_dataloaders(base_dir, fold=1, batch_size=1)
        if not dataloaders:
            logger.error("Failed to create dataloaders")
            return False

        for split_name in ['train', 'val', 'test']:
            loader = dataloaders[split_name]
            sixteenth, full, filename = next(iter(loader))
            logger.info(f"  {split_name.capitalize()}: {filename[0]} | "
                        f"Input={sixteenth.shape} | Target={full.shape} | "
                        f"Range=[{sixteenth.min():.4f}, {sixteenth.max():.4f}]")

        total = sum(len(dataloaders[s].dataset) for s in ['train', 'val', 'test'])
        for s in ['train', 'val', 'test']:
            n = len(dataloaders[s].dataset)
            logger.info(f"  {s.capitalize()}: {n} samples ({n/total*100:.1f}%)")

        logger.info("[OK] DataLoader test passed!")
        return True

    except Exception as e:
        logger.error(f"DataLoader test failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


# ========== REPORTING ==========

def generate_detailed_report(results_dir, stats):
    """Generate JSON report with statistics for all 4 quality metrics."""
    try:
        qm = stats['quality_metrics']
        if not qm:
            logger.warning("No quality metrics available for report")
            return None

        def metric_stats(values):
            arr = np.array(values)
            return {
                'mean': float(np.mean(arr)),
                'std': float(np.std(arr)),
                'min': float(np.min(arr)),
                'max': float(np.max(arr)),
                'median': float(np.median(arr)),
                'q25': float(np.percentile(arr, 25)),
                'q75': float(np.percentile(arr, 75))
            }

        ssim_vals = [m['ssim'] for m in qm]

        report_data = {
            'Processing_Info': {
                'projection_type': stats.get('projection_type', 'alternating'),
                'normalization': 'shared_min_max (based on original volume)',
                'reduction_ratio': '1/16',
                'total_frames': 64,
                'frames_with_data': 4,
                'frames_with_zeros': 60,
                'total_files': len(qm),
                'success_rate': f"{len(qm) / stats['total_files'] * 100:.2f}%",
                'processing_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            },
            'Quality_Statistics': {
                'SSIM': metric_stats([m['ssim'] for m in qm]),
                'PSNR': metric_stats([m['psnr'] for m in qm]),
                'MAE': metric_stats([m['mae'] for m in qm]),
                'ME': metric_stats([m['me'] for m in qm])
            },
            'Quality_Assessment': {
                'excellent_ssim_count': int(np.sum(np.array(ssim_vals) > 0.9)),
                'good_ssim_count': int(np.sum((np.array(ssim_vals) > 0.7) &
                                               (np.array(ssim_vals) <= 0.9))),
                'poor_ssim_count': int(np.sum(np.array(ssim_vals) <= 0.7))
            }
        }

        report_path = os.path.join(results_dir, "Reports",
                                    "detailed_analysis_sixteenth_projection.json")
        with open(report_path, 'w') as f:
            json.dump(report_data, f, indent=4)
        logger.info(f"Detailed report saved: {report_path}")
        return report_data

    except Exception as e:
        logger.error(f"Failed to generate detailed report: {e}")
        return None


# ========== MAIN EXECUTION ==========

def main():
    """Main pipeline: process -> report -> K-Fold -> DataLoaders"""

    PROCESS_ALL_FILES = True

    print("\n" + "=" * 70)
    print("SIXTEENTH PROJECTION PREPROCESSING PIPELINE v3.0")
    print("=" * 70)
    print("Features:")
    print("  - Alternating projection (1/16 reduction, 4/64 frames)")
    print("  - Shared normalization (original min/max)")
    print("  - 4 quality metrics: SSIM, PSNR, MAE, ME")
    print("  - 5-Fold Cross-Validation with hold-out test set")
    print(f"  - Mode: {'FULL (all files)' if PROCESS_ALL_FILES else 'DEBUG (first file)'}")
    print("=" * 70 + "\n")

    # Step 1: Process all files
    print("[Step 1/5] Processing sixteenth projection data...")
    results_dir, stats = process_sixteenth_projection_data(
        base_dir="E:\\Project_1\\Bone_Sixteenth",
        debug_first_file=not PROCESS_ALL_FILES,
        projection_type='alternating'
    )

    if not results_dir:
        print("[ERROR] Processing failed")
        return None, None, None

    print(f"[OK] Step 1: {stats['processed_successfully']}/{stats['total_files']} "
          f"files processed")

    # Step 2: Generate report
    print("\n[Step 2/5] Generating detailed report...")
    report = generate_detailed_report(results_dir, stats)
    print("[OK] Step 2: Report generated" if report
          else "[WARN] Step 2: Report skipped")

    # Step 3: Create K-Fold datasets
    print("\n[Step 3/5] Creating K-Fold cross-validation datasets...")
    fold_info = create_kfold_datasets(
        base_dir="E:\\Project_1\\Bone_Sixteenth",
        results_dir=results_dir
    )
    if fold_info:
        print(f"[OK] Step 3: {len(fold_info)} folds created")
    else:
        print("[WARN] Step 3: K-Fold creation failed")

    # Step 4: Create DataLoaders
    print("\n[Step 4/5] Creating DataLoaders...")
    all_dataloaders = {}
    for fold in range(1, 6):
        try:
            all_dataloaders[fold] = create_fold_dataloaders(
                base_dir="E:\\Project_1\\Bone_Sixteenth",
                fold=fold, batch_size=1, num_workers=0
            )
            print(f"  [OK] Fold {fold} DataLoaders created")
        except Exception as e:
            logger.error(f"Error creating DataLoader for fold {fold}: {e}")

    if all_dataloaders:
        print(f"[OK] Step 4: DataLoaders ready for {len(all_dataloaders)} folds")

    # Step 5: Save DataLoader configuration
    print("\n[Step 5/5] Saving configuration...")
    try:
        dl_info = {
            "creation_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "split_type": "5_fold_cross_validation",
            "split_ratio": "Train~72%, Val~18%, Test=10%",
            "processing_method": "sixteenth_projection",
            "normalization": "shared_min_max (based on original volume)",
            "quality_metrics": "SSIM, PSNR, MAE, ME",
            "reduction_ratio": "1/16",
            "total_frames": 64,
            "frames_with_data": 4,
            "frames_with_zeros": 60,
            "n_folds": len(all_dataloaders),
            "dataset_info": {
                "input_shape": "(1, 64, H, W) - 4 frames with data, 60 zeros",
                "target_shape": "(1, 64, H, W) - all frames with data",
                "data_type": "normalized float32 [0, 1]"
            }
        }

        if fold_info:
            dl_info["folds_summary"] = [
                {"fold": f["fold"], "train": f["train_size"],
                 "val": f["val_size"], "test": f["test_size"]}
                for f in fold_info
            ]

        info_path = os.path.join(results_dir, "Reports", "dataloader_info.json")
        with open(info_path, 'w') as f:
            json.dump(dl_info, f, indent=2)
        print("[OK] Step 5: Configuration saved")
    except Exception as e:
        logger.warning(f"Could not save DataLoader info: {e}")

    # ===== Final Summary =====
    print("\n" + "=" * 70)
    print("SIXTEENTH PROJECTION PIPELINE COMPLETED")
    print("=" * 70)

    print(f"\nProcessing:")
    print(f"  Method: Alternating sixteenth projection (1/16 reduction)")
    print(f"  Frames: 64 total (4 data + 60 zeros)")
    print(f"  Files: {stats['processed_successfully']}/{stats['total_files']} "
          f"({stats['processed_successfully']/stats['total_files']*100:.1f}% success)")

    if fold_info:
        print(f"\nCross-Validation:")
        print(f"  Method: 5-Fold + Hold-out Test")
        print(f"  {'Fold':<6} {'Train':<8} {'Val':<8} {'Test':<8}")
        print(f"  {'-'*30}")
        for fd in fold_info:
            print(f"  {fd['fold']:<6} {fd['train_size']:<8} "
                  f"{fd['val_size']:<8} {fd['test_size']:<8}")

    if stats['quality_metrics']:
        qm = stats['quality_metrics']
        print(f"\nQuality Metrics (4 metrics, shared normalization):")
        print(f"  Samples: {len(qm)}")
        print(f"  SSIM: {np.mean([m['ssim'] for m in qm]):.4f} "
              f"+/- {np.std([m['ssim'] for m in qm]):.4f}")
        print(f"  PSNR: {np.mean([m['psnr'] for m in qm]):.2f} "
              f"+/- {np.std([m['psnr'] for m in qm]):.2f} dB")
        print(f"  MAE:  {np.mean([m['mae'] for m in qm]):.4f} "
              f"+/- {np.std([m['mae'] for m in qm]):.4f}")
        print(f"  ME:   {np.mean([m['me'] for m in qm]):.6f} "
              f"+/- {np.std([m['me'] for m in qm]):.6f}")

    print("\n" + "=" * 70)
    print("Output files:")
    print(f"  1. Metrics:   {os.path.join(results_dir, 'Reports', 'quality_metrics_sixteenth.csv')}")
    print(f"  2. Report:    {os.path.join(results_dir, 'Reports', 'detailed_analysis_sixteenth_projection.json')}")
    print(f"  3. K-Fold:    {os.path.join(results_dir, 'KFold')}")
    print(f"  4. Fold info: {os.path.join(results_dir, 'Reports', 'kfold_splits_info.json')}")
    print(f"  5. DL config: {os.path.join(results_dir, 'Reports', 'dataloader_info.json')}")
    print("\nReady for UNet training with 5-Fold Cross-Validation")
    print("=" * 70)

    return results_dir, fold_info, all_dataloaders


# ========== ENTRY POINT ==========

if __name__ == "__main__":
    if len(sys.argv) > 1:
        cmd = sys.argv[1].lower()
        if cmd == 'test':
            print("Testing sixteenth projection functionality...")
            test_sixteenth_projection_creation()
            sys.exit()
        elif cmd == 'dataloader_test':
            print("Testing DataLoader functionality...")
            test_dataloader()
            sys.exit()
        else:
            print(f"Unknown argument: {sys.argv[1]}")
            print("Available: test, dataloader_test")
            sys.exit()

    results_dir, fold_info, all_dataloaders = main()

    if results_dir:
        print("\nRunning DataLoader test...")
        if test_dataloader():
            print("\nAll systems ready for UNet training!")
        else:
            print("\nDataLoader issues detected - check dataset paths")

    print("\nScript execution completed.")