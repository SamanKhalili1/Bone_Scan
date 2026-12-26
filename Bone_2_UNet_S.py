"""
UNet3D Training Pipeline — 6-Layer Architecture with Comprehensive Metrics
===========================================================================
- Input shape: (64, 128, 128)
- 6 encoder-decoder levels
- Residual blocks + attention gates
- Multi-scale SSIM + gradient loss
- Color visualizations on reference image
- Full 5-fold cross-validation
- Comprehensive metrics: SSIM, PSNR, MAE, RMSE, ME
- Best model selection and detailed reporting
- Mixed Precision Training Support
- Robust Memory Management
"""

import os
import gc
import time
import traceback
import logging
from pathlib import Path
import json
from datetime import datetime
import shutil

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler

import numpy as np
import pydicom
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from skimage.transform import resize
from tqdm import tqdm

# Set CUDA memory management
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


# =====================================================================
# CONFIGURATION
# =====================================================================

class Config:
    BASE_DIR = "E:\\Project_1\\Bone_Sixteenth"
    RESULTS_DIR = os.path.join(BASE_DIR, "2_Results")
    FINAL_RESULTS_DIR = os.path.join(RESULTS_DIR, "Final_Results")

    # Model
    BASE_CHANNELS = 12
    INPUT_SHAPE = (64, 128, 128)
    DROPOUT_RATE = 0.15

    # Training
    BATCH_SIZE = 4
    LEARNING_RATE = 3e-5
    WEIGHT_DECAY = 5e-5
    MAX_EPOCHS = 500
    PATIENCE = 80
    MIN_EPOCHS = 300
    USE_MIXED_PRECISION = True

    # Targets
    TARGET_SSIM = 0.95
    TARGET_PSNR = 35.0

    # Scheduler
    WARMUP_EPOCHS = 30
    PLATEAU_PATIENCE = 30
    LR_FACTOR = 0.6
    MIN_LR = 5e-8

    # Visualization
    VIZ_INTERVAL = 20
    REFERENCE_FILE = os.path.join(BASE_DIR, "1_PreProcessing_Sixteenth", "Sixteenth_Projection", "01.dcm")

    # Cross-validation
    NUM_FOLDS = 5
    NUM_WORKERS = 0
    MEMORY_FRACTION = 0.90
    SEED = 42


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


# =====================================================================
# UTILITIES
# =====================================================================

def set_seed(seed=42):
    """Set random seeds for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def setup_device():
    """Setup and configure device"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(Config.MEMORY_FRACTION)
        torch.cuda.empty_cache()
        logger.info(f"GPU: {torch.cuda.get_device_name()}")
        logger.info(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    return device


def resize_volume(volume, target_shape):
    """Resize 3D volume to target shape"""
    if volume.shape == target_shape:
        return volume
    resized = np.zeros(target_shape, dtype=np.float32)
    depth_scale = volume.shape[0] / target_shape[0]
    for i in range(target_shape[0]):
        src_idx = int(i * depth_scale)
        if src_idx < volume.shape[0]:
            resized[i] = resize(
                volume[src_idx], target_shape[1:], preserve_range=True, anti_aliasing=True
            )
    return resized


def load_dicom_volume(file_path, target_shape=(64, 128, 128)):
    """Load and preprocess DICOM volume"""
    try:
        dcm = pydicom.dcmread(file_path, force=True)
        volume = dcm.pixel_array.astype(np.float32)
        if volume.ndim == 2:
            volume = np.expand_dims(volume, 0)
        if volume.shape != target_shape:
            volume = resize_volume(volume, target_shape)
        volume = volume / (volume.max() + 1e-8)
        return volume, dcm, True
    except Exception as e:
        logger.error(f"Failed to load {file_path}: {e}")
        return np.zeros(target_shape, dtype=np.float32), None, False


def calculate_ssim_3d(pred, target, window_size=11):
    """Calculate 3D SSIM"""
    C1, C2 = (0.01 ** 2), (0.03 ** 2)
    pad = window_size // 2
    mu1 = F.avg_pool3d(pred, window_size, stride=1, padding=pad)
    mu2 = F.avg_pool3d(target, window_size, stride=1, padding=pad)
    mu1_sq, mu2_sq = mu1 ** 2, mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.avg_pool3d(pred ** 2, window_size, stride=1, padding=pad) - mu1_sq
    sigma2_sq = F.avg_pool3d(target ** 2, window_size, stride=1, padding=pad) - mu2_sq
    sigma12 = F.avg_pool3d(pred * target, window_size, stride=1, padding=pad) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return torch.clamp(ssim_map.mean(), 0.0, 1.0)


def calculate_psnr(pred, target):
    """Calculate PSNR"""
    mse = torch.mean((pred - target) ** 2)
    if mse < 1e-10:
        return torch.tensor(100.0)
    return torch.clamp(20 * torch.log10(1.0 / torch.sqrt(mse)), 0, 100)


def calculate_mae(pred, target):
    """Calculate Mean Absolute Error"""
    return torch.mean(torch.abs(pred - target))


def calculate_rmse(pred, target):
    """Calculate Root Mean Square Error"""
    mse = torch.mean((pred - target) ** 2)
    return torch.sqrt(mse)


def calculate_me(pred, target):
    """Calculate Mean Error (bias)"""
    return torch.mean(pred - target)


# =====================================================================
# MODEL BLOCKS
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


class UNet3D(nn.Module):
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
# LOSS FUNCTIONS
# =====================================================================

class SSIMLoss(nn.Module):
    """SSIM Loss"""
    def __init__(self, window_size=11):
        super().__init__()
        self.window_size = window_size

    def forward(self, pred, target):
        return 1 - calculate_ssim_3d(pred, target, self.window_size)


class GradientLoss(nn.Module):
    """Gradient Loss for edge preservation"""
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        pred_dx = pred[:, :, 1:, :, :] - pred[:, :, :-1, :, :]
        pred_dy = pred[:, :, :, 1:, :] - pred[:, :, :, :-1, :]
        pred_dz = pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1]
        
        target_dx = target[:, :, 1:, :, :] - target[:, :, :-1, :, :]
        target_dy = target[:, :, :, 1:, :] - target[:, :, :, :-1, :]
        target_dz = target[:, :, :, :, 1:] - target[:, :, :, :, :-1]
        
        loss_dx = F.l1_loss(pred_dx, target_dx)
        loss_dy = F.l1_loss(pred_dy, target_dy)
        loss_dz = F.l1_loss(pred_dz, target_dz)
        
        return (loss_dx + loss_dy + loss_dz) / 3.0


class PerceptualLoss(nn.Module):
    """Perceptual Loss using pooling"""
    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool3d(2)

    def forward(self, pred, target):
        pred_pooled = self.pool(pred)
        target_pooled = self.pool(target)
        return F.l1_loss(pred_pooled, target_pooled)


class CombinedLoss(nn.Module):
    """Combined loss function"""
    def __init__(self):
        super().__init__()
        self.ssim_loss = SSIMLoss()
        self.gradient_loss = GradientLoss()
        self.perceptual_loss = PerceptualLoss()

    def forward(self, pred, target):
        ssim = self.ssim_loss(pred, target)
        l1 = F.l1_loss(pred, target)
        gradient = self.gradient_loss(pred, target)
        perceptual = self.perceptual_loss(pred, target)
        
        total_loss = ssim + 0.3 * l1 + 0.1 * gradient + 0.05 * perceptual
        return total_loss


# =====================================================================
# DATASET
# =====================================================================

class MedicalDataset(Dataset):
    """Medical imaging dataset for training"""
    def __init__(self, base_dir, fold, split):
        self.base_dir = Path(base_dir)
        self.fold = fold
        self.split = split
        
        # Direct path to fold directories
        self.sixteenth_dir = self.base_dir / "1_PreProcessing_Sixteenth" / "KFold" / "Sixteenth_Projection" / f"Fold_{fold}" / split
        self.full_dir = self.base_dir / "1_PreProcessing_Sixteenth" / "KFold" / "Full_Volume" / f"Fold_{fold}" / split
        
        # Check if directories exist
        if not self.sixteenth_dir.exists():
            raise FileNotFoundError(f"Sixteenth projection directory not found: {self.sixteenth_dir}")
        if not self.full_dir.exists():
            raise FileNotFoundError(f"Full projection directory not found: {self.full_dir}")
        
        # Get common files from both directories
        sixteenth_files = set([f for f in os.listdir(self.sixteenth_dir) if f.lower().endswith(('.dcm', '.dicom'))])
        full_files = set([f for f in os.listdir(self.full_dir) if f.lower().endswith(('.dcm', '.dicom'))])
        
        # Find intersection
        self.files = sorted(list(sixteenth_files.intersection(full_files)))
        
        if len(self.files) == 0:
            raise ValueError(f"No common files found in fold {fold} {split}")
        
        logger.info(f"Loaded {len(self.files)} files for Fold {fold} - {split}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filename = self.files[idx]
        
        sixteenth_path = self.sixteenth_dir / filename
        full_path = self.full_dir / filename
        
        sixteenth_vol, _, _ = load_dicom_volume(str(sixteenth_path), Config.INPUT_SHAPE)
        full_vol, _, _ = load_dicom_volume(str(full_path), Config.INPUT_SHAPE)
        
        sixteenth_tensor = torch.FloatTensor(sixteenth_vol).unsqueeze(0)
        full_tensor = torch.FloatTensor(full_vol).unsqueeze(0)
        
        return sixteenth_tensor, full_tensor


# =====================================================================
# TRAINER
# =====================================================================

class Trainer:
    """Training manager for model"""
    def __init__(self, model, device, save_dir, fold):
        self.model = model
        self.device = device
        self.save_dir = Path(save_dir)
        self.fold = fold
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.criterion = CombinedLoss()
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=Config.LEARNING_RATE,
            weight_decay=Config.WEIGHT_DECAY
        )
        
        # Mixed precision setup
        self.scaler = GradScaler('cuda') if Config.USE_MIXED_PRECISION else None

        if Config.USE_MIXED_PRECISION:
            logger.info("Mixed Precision Training: ENABLED")
        else:
            logger.info("Mixed Precision Training: DISABLED")
        
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=Config.LR_FACTOR,
            patience=Config.PLATEAU_PATIENCE,
            min_lr=Config.MIN_LR
        )
        
        self.best_ssim = 0.0
        self.patience_counter = 0
        self.history = {
            'train_loss': [], 'val_loss': [],
            'val_ssim': [], 'val_psnr': [],
            'val_mae': [], 'val_rmse': [], 'val_me': [],
            'learning_rates': []
        }

    def train_epoch(self, loader, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        progress_bar = tqdm(loader, desc=f"Epoch {epoch}")
        for batch_idx, (sixteenth_proj, full_proj) in enumerate(progress_bar):
            sixteenth_proj = sixteenth_proj.to(self.device)
            full_proj = full_proj.to(self.device)
            
            self.optimizer.zero_grad()
            
            if Config.USE_MIXED_PRECISION and self.scaler is not None:
                # Mixed precision training
                with autocast('cuda'):
                    output = self.model(sixteenth_proj)
                    loss = self.criterion(output, full_proj)
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Standard training
                output = self.model(sixteenth_proj)
                loss = self.criterion(output, full_proj)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        return total_loss / len(loader)

    def validate(self, loader):
        """Validate model"""
        self.model.eval()
        total_loss = 0
        metrics = {
            'ssim': [], 'psnr': [],
            'mae': [], 'rmse': [], 'me': []
        }
        
        with torch.no_grad():
            for sixteenth_proj, full_proj in loader:
                sixteenth_proj = sixteenth_proj.to(self.device)
                full_proj = full_proj.to(self.device)
                
                if Config.USE_MIXED_PRECISION:
                    with autocast('cuda'):
                        output = self.model(sixteenth_proj)
                        loss = self.criterion(output, full_proj)
                else:
                    output = self.model(sixteenth_proj)
                    loss = self.criterion(output, full_proj)
                
                total_loss += loss.item()
                
                # Calculate metrics (outside autocast for accuracy)
                metrics['ssim'].append(calculate_ssim_3d(output, full_proj).item())
                metrics['psnr'].append(calculate_psnr(output, full_proj).item())
                metrics['mae'].append(calculate_mae(output, full_proj).item())
                metrics['rmse'].append(calculate_rmse(output, full_proj).item())
                metrics['me'].append(calculate_me(output, full_proj).item())
        
        avg_metrics = {k: np.mean(v) for k, v in metrics.items()}
        avg_metrics['loss'] = total_loss / len(loader)
        
        return avg_metrics

    def visualize_predictions(self, epoch):
        """Generate visualization"""
        if not os.path.exists(Config.REFERENCE_FILE):
            logger.warning(f"Reference file not found: {Config.REFERENCE_FILE}")
            return
        
        try:
            sixteenth_proj_vol, _, success_sixteenth = load_dicom_volume(Config.REFERENCE_FILE, Config.INPUT_SHAPE)
            
            full_ref_path = Config.REFERENCE_FILE.replace("Sixteenth_Projection", "Full_Volume")
            full_proj_vol, _, success_full = load_dicom_volume(full_ref_path, Config.INPUT_SHAPE)
            
            if not (success_sixteenth and success_full):
                logger.warning("Failed to load reference volumes")
                return
            
            self.model.eval()
            with torch.no_grad():
                sixteenth_tensor = torch.FloatTensor(sixteenth_proj_vol).unsqueeze(0).unsqueeze(0).to(self.device)
                
                if Config.USE_MIXED_PRECISION:
                    with autocast('cuda'):
                        pred_tensor = self.model(sixteenth_tensor)
                else:
                    pred_tensor = self.model(sixteenth_tensor)
                
                pred_vol = pred_tensor.squeeze().cpu().numpy()
            
            mid_slice = Config.INPUT_SHAPE[0] // 2
            sixteenth_slice = sixteenth_proj_vol[mid_slice]
            pred_slice = pred_vol[mid_slice]
            full_slice = full_proj_vol[mid_slice]
            
            ssim_score = calculate_ssim_3d(pred_tensor, torch.FloatTensor(full_proj_vol).unsqueeze(0).unsqueeze(0).to(self.device))
            
            fig = plt.figure(figsize=(15, 5))
            gs = GridSpec(1, 3, figure=fig)
            
            ax1 = fig.add_subplot(gs[0, 0])
            ax1.imshow(sixteenth_slice, cmap='hot', aspect='auto')
            ax1.set_title('Sixteenth Projection', fontsize=12, fontweight='bold')
            ax1.axis('off')
            
            ax2 = fig.add_subplot(gs[0, 1])
            ax2.imshow(pred_slice, cmap='hot', aspect='auto')
            ax2.set_title(f'Prediction (SSIM: {ssim_score:.4f})', fontsize=12, fontweight='bold')
            ax2.axis('off')
            
            ax3 = fig.add_subplot(gs[0, 2])
            ax3.imshow(full_slice, cmap='hot', aspect='auto')
            ax3.set_title('Full Volume', fontsize=12, fontweight='bold')
            ax3.axis('off')
            
            plt.tight_layout()
            viz_dir = self.save_dir / "visualizations"
            viz_dir.mkdir(exist_ok=True)
            plt.savefig(viz_dir / f"comparison_epoch_{epoch:03d}.png", dpi=150, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logger.error(f"Visualization failed: {e}")

    def train(self, train_loader, val_loader):
        """Main training loop"""
        logger.info(f"\nStarting training for Fold {self.fold}")
        logger.info(f"Train samples: {len(train_loader.dataset)}, Val samples: {len(val_loader.dataset)}")
        
        for epoch in range(1, Config.MAX_EPOCHS + 1):
            # Get current learning rate with warmup
            if epoch <= Config.WARMUP_EPOCHS:
                warmup_factor = epoch / Config.WARMUP_EPOCHS
                current_lr = Config.LEARNING_RATE * warmup_factor
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = current_lr
            else:
                current_lr = self.optimizer.param_groups[0]['lr']
            
            # Training
            train_loss = self.train_epoch(train_loader, epoch)
            
            # Validation every 2 epochs (except epoch 1)
            if epoch == 1 or epoch % 2 == 0:
                val_metrics = self.validate(val_loader)
            else:
                # Reuse previous validation metrics
                val_metrics = {
                    'loss': self.history['val_loss'][-1] if self.history['val_loss'] else 0.0,
                    'ssim': self.history['val_ssim'][-1] if self.history['val_ssim'] else 0.0,
                    'psnr': self.history['val_psnr'][-1] if self.history['val_psnr'] else 0.0,
                    'mae': self.history['val_mae'][-1] if self.history['val_mae'] else 0.0,
                    'rmse': self.history['val_rmse'][-1] if self.history['val_rmse'] else 0.0,
                    'me': self.history['val_me'][-1] if self.history['val_me'] else 0.0
                }
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_ssim'].append(val_metrics['ssim'])
            self.history['val_psnr'].append(val_metrics['psnr'])
            self.history['val_mae'].append(val_metrics['mae'])
            self.history['val_rmse'].append(val_metrics['rmse'])
            self.history['val_me'].append(val_metrics['me'])
            self.history['learning_rates'].append(current_lr)
            
            # Scheduler step (only after warmup and when validation is performed)
            if epoch > Config.WARMUP_EPOCHS and (epoch == 1 or epoch % 2 == 0):
                self.scheduler.step(val_metrics['ssim'])
            
            # Logging
            logger.info(
                f"Epoch {epoch}/{Config.MAX_EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
                f"SSIM: {val_metrics['ssim']:.4f} | PSNR: {val_metrics['psnr']:.2f} | "
                f"MAE: {val_metrics['mae']:.6f} | LR: {current_lr:.2e}"
            )
            
            # Visualization
            if epoch % Config.VIZ_INTERVAL == 0 or epoch == 1:
                self.visualize_predictions(epoch)
            
            # Save best model (only when validation is performed)
            if epoch == 1 or epoch % 2 == 0:
                if val_metrics['ssim'] > self.best_ssim:
                    self.best_ssim = val_metrics['ssim']
                    self.patience_counter = 0
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'scaler_state_dict': self.scaler.state_dict() if self.scaler else None,
                        'best_ssim': self.best_ssim,
                        'metrics': val_metrics
                    }, self.save_dir / "best_model.pth")
                    logger.info(f"✓ New best model saved (SSIM: {self.best_ssim:.4f})")
                else:
                    self.patience_counter += 1
            
            # Early stopping check
            if epoch >= Config.MIN_EPOCHS and self.patience_counter >= Config.PATIENCE:
                logger.info(f"\nEarly stopping triggered at epoch {epoch}")
                break
            
            # Target achievement check
            if val_metrics['ssim'] >= Config.TARGET_SSIM and val_metrics['psnr'] >= Config.TARGET_PSNR:
                logger.info(f"\n🎯 Target metrics achieved at epoch {epoch}!")
                logger.info(f"SSIM: {val_metrics['ssim']:.4f} >= {Config.TARGET_SSIM}")
                logger.info(f"PSNR: {val_metrics['psnr']:.2f} >= {Config.TARGET_PSNR}")
                break
        
        # Save final model
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scaler_state_dict': self.scaler.state_dict() if self.scaler else None,
            'history': self.history
        }, self.save_dir / "final_model.pth")
        
        # Generate final plots and reports
        self._plot_training_curves()
        self._save_training_report(val_metrics)
        
        return {
            'fold': self.fold,
            'best_ssim': self.best_ssim,
            'final_epoch': epoch,
            'metrics': val_metrics,
            'history': self.history
        }

    def _plot_training_curves(self):
        """Plot training curves"""
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        
        # Loss
        axes[0, 0].plot(self.history['train_loss'], label='Train', linewidth=2)
        axes[0, 0].plot(self.history['val_loss'], label='Validation', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # SSIM
        axes[0, 1].plot(self.history['val_ssim'], linewidth=2, color='green')
        axes[0, 1].axhline(y=Config.TARGET_SSIM, color='r', linestyle='--', label=f'Target ({Config.TARGET_SSIM})')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('SSIM')
        axes[0, 1].set_title('Validation SSIM')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # PSNR
        axes[1, 0].plot(self.history['val_psnr'], linewidth=2, color='blue')
        axes[1, 0].axhline(y=Config.TARGET_PSNR, color='r', linestyle='--', label=f'Target ({Config.TARGET_PSNR})')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('PSNR (dB)')
        axes[1, 0].set_title('Validation PSNR')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # MAE
        axes[1, 1].plot(self.history['val_mae'], linewidth=2, color='orange')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('MAE')
        axes[1, 1].set_title('Validation MAE')
        axes[1, 1].grid(True, alpha=0.3)
        
        # RMSE
        axes[2, 0].plot(self.history['val_rmse'], linewidth=2, color='purple')
        axes[2, 0].set_xlabel('Epoch')
        axes[2, 0].set_ylabel('RMSE')
        axes[2, 0].set_title('Validation RMSE')
        axes[2, 0].grid(True, alpha=0.3)
        
        # Learning Rate
        axes[2, 1].plot(self.history['learning_rates'], linewidth=2, color='red')
        axes[2, 1].set_xlabel('Epoch')
        axes[2, 1].set_ylabel('Learning Rate')
        axes[2, 1].set_title('Learning Rate Schedule')
        axes[2, 1].set_yscale('log')
        axes[2, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / "training_curves.png", dpi=150, bbox_inches='tight')
        plt.close()

    def _save_training_report(self, final_metrics):
        """Save training reports"""
        report_path = self.save_dir / "training_history.json"
        report = {
            'fold': self.fold,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'config': {
                'base_channels': Config.BASE_CHANNELS,
                'input_shape': Config.INPUT_SHAPE,
                'dropout_rate': Config.DROPOUT_RATE,
                'batch_size': Config.BATCH_SIZE,
                'learning_rate': Config.LEARNING_RATE,
                'weight_decay': Config.WEIGHT_DECAY,
                'max_epochs': Config.MAX_EPOCHS,
                'patience': Config.PATIENCE,
                'min_epochs': Config.MIN_EPOCHS,
                'mixed_precision': Config.USE_MIXED_PRECISION,
                'target_ssim': Config.TARGET_SSIM,
                'target_psnr': Config.TARGET_PSNR
            },
            'best_ssim': self.best_ssim,
            'final_metrics': final_metrics,
            'training_history': self.history
        }
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=4)
        
        logger.info(f"Training report saved to: {report_path}")
        
        # Save metrics report
        metrics_report = {
            'fold': self.fold,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'best_ssim': self.best_ssim,
            'final_metrics': {
                'ssim': {
                    'mean': final_metrics['ssim'],
                    'std': np.std(self.history['val_ssim'][-10:])
                },
                'psnr': {
                    'mean': final_metrics['psnr'],
                    'std': np.std(self.history['val_psnr'][-10:])
                },
                'mae': {
                    'mean': final_metrics['mae'],
                    'std': np.std(self.history['val_mae'][-10:])
                },
                'rmse': {
                    'mean': final_metrics['rmse'],
                    'std': np.std(self.history['val_rmse'][-10:])
                },
                'me': {
                    'mean': final_metrics['me'],
                    'std': np.std(self.history['val_me'][-10:])
                }
            }
        }
        
        metrics_path = self.save_dir / "metrics_report.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics_report, f, indent=4)
        
        logger.info(f"Metrics report saved to: {metrics_path}")


# =====================================================================
# TRAINING HELPER FUNCTIONS
# =====================================================================

def train_fold(fold):
    """Train a single fold with proper error handling"""
    try:
        # Setup device
        device = setup_device()
        
        # Create datasets
        train_dataset = MedicalDataset(Config.BASE_DIR, fold, 'Train')
        val_dataset = MedicalDataset(Config.BASE_DIR, fold, 'Val')
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=Config.BATCH_SIZE,
            shuffle=True,
            num_workers=Config.NUM_WORKERS,
            pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=Config.BATCH_SIZE,
            shuffle=False,
            num_workers=Config.NUM_WORKERS,
            pin_memory=True
        )
        
        # Create model and trainer
        model = UNet3D(Config.BASE_CHANNELS, Config.DROPOUT_RATE).to(device)
        save_dir = Path(Config.RESULTS_DIR) / f"Fold_{fold}"
        trainer = Trainer(model, device, save_dir, fold)
        
        # Train
        result = trainer.train(train_loader, val_loader)
        
        # Cleanup
        del model, trainer, train_loader, val_loader, train_dataset, val_dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        return result
        
    except Exception as e:
        logger.error(f"Error in train_fold({fold}): {str(e)}")
        traceback.print_exc()
        raise


def generate_final_summary(all_results):
    """Generate final summary from all fold results"""
    try:
        # Create final results directory
        final_results_dir = Path(Config.FINAL_RESULTS_DIR)
        final_results_dir.mkdir(parents=True, exist_ok=True)
        
        # Collect metrics from all folds
        all_metrics = {
            'ssim': [],
            'psnr': [],
            'mae': [],
            'rmse': [],
            'me': []
        }
        
        fold_summaries = []
        
        for result in all_results:
            if result is not None:
                fold_summaries.append({
                    'fold': result['fold'],
                    'best_ssim': result['best_ssim'],
                    'ssim': result['metrics']['ssim'],
                    'psnr': result['metrics']['psnr'],
                    'mae': result['metrics']['mae'],
                    'rmse': result['metrics']['rmse'],
                    'me': result['metrics']['me']
                })
                
                all_metrics['ssim'].append(result['metrics']['ssim'])
                all_metrics['psnr'].append(result['metrics']['psnr'])
                all_metrics['mae'].append(result['metrics']['mae'])
                all_metrics['rmse'].append(result['metrics']['rmse'])
                all_metrics['me'].append(result['metrics']['me'])
        
        # Calculate average metrics
        avg_metrics = {
            metric: {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values)
            }
            for metric, values in all_metrics.items()
        }
        
        # Find best fold
        best_fold_idx = np.argmax(all_metrics['ssim'])
        best_fold = fold_summaries[best_fold_idx]
        
        # Save comprehensive text report
        report_path = final_results_dir / "final_summary_report.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("FINAL CROSS-VALIDATION SUMMARY REPORT\n")
            f.write("="*70 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Folds: {Config.NUM_FOLDS}\n")
            f.write(f"Mixed Precision: {Config.USE_MIXED_PRECISION}\n\n")
            
            # Individual fold results
            f.write("\nINDIVIDUAL FOLD RESULTS\n")
            f.write("-"*70 + "\n")
            for fold_summary in fold_summaries:
                f.write(f"\nFold {fold_summary['fold']}:\n")
                f.write(f"  SSIM:  {fold_summary['ssim']:.4f}\n")
                f.write(f"  PSNR:  {fold_summary['psnr']:.2f} dB\n")
                f.write(f"  MAE:   {fold_summary['mae']:.6f}\n")
                f.write(f"  RMSE:  {fold_summary['rmse']:.6f}\n")
                f.write(f"  ME:    {fold_summary['me']:.6f}\n")
            
            # Average metrics
            f.write("\n\nAVERAGE METRICS ACROSS ALL FOLDS\n")
            f.write("-"*70 + "\n")
            for metric_name, stats in avg_metrics.items():
                f.write(f"\n{metric_name.upper()}:\n")
                f.write(f"  Mean:  {stats['mean']:.6f}\n")
                f.write(f"  Std:   {stats['std']:.6f}\n")
                f.write(f"  Min:   {stats['min']:.6f}\n")
                f.write(f"  Max:   {stats['max']:.6f}\n")
            
            # Best fold
            f.write("\n\nBEST PERFORMING FOLD\n")
            f.write("-"*70 + "\n")
            f.write(f"Fold: {best_fold['fold']}\n")
            f.write(f"  SSIM:  {best_fold['ssim']:.4f}\n")
            f.write(f"  PSNR:  {best_fold['psnr']:.2f} dB\n")
            f.write(f"  MAE:   {best_fold['mae']:.6f}\n")
            f.write(f"  RMSE:  {best_fold['rmse']:.6f}\n")
            f.write(f"  ME:    {best_fold['me']:.6f}\n")
            
            f.write("\n" + "="*70 + "\n")
        
        # Save JSON summary
        json_summary = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'num_folds': Config.NUM_FOLDS,
            'mixed_precision': Config.USE_MIXED_PRECISION,
            'individual_folds': fold_summaries,
            'average_metrics': avg_metrics,
            'best_fold': best_fold
        }
        
        json_path = final_results_dir / "final_summary.json"
        with open(json_path, 'w') as f:
            json.dump(json_summary, f, indent=4)
        
        # Copy best model to final results
        results_dir = Path(Config.RESULTS_DIR)
        best_model_source = results_dir / f"fold_{best_fold['fold']}" / "best_model.pth"
        best_model_dest = final_results_dir / "best_model.pth"
        
        if best_model_source.exists():
            shutil.copy2(best_model_source, best_model_dest)
            logger.info(f"\nBest model (Fold {best_fold['fold']}) copied to: {best_model_dest}")
        
        # Print summary to console
        logger.info("\n" + "="*70)
        logger.info("FINAL SUMMARY")
        logger.info("="*70)
        logger.info(f"\nAverage Metrics Across {len(all_results)} Folds:")
        logger.info(f"  SSIM:  {avg_metrics['ssim']['mean']:.4f} ± {avg_metrics['ssim']['std']:.4f}")
        logger.info(f"  PSNR:  {avg_metrics['psnr']['mean']:.2f} ± {avg_metrics['psnr']['std']:.2f} dB")
        logger.info(f"  MAE:   {avg_metrics['mae']['mean']:.6f} ± {avg_metrics['mae']['std']:.6f}")
        logger.info(f"  RMSE:  {avg_metrics['rmse']['mean']:.6f} ± {avg_metrics['rmse']['std']:.6f}")
        logger.info(f"  ME:    {avg_metrics['me']['mean']:.6f} ± {avg_metrics['me']['std']:.6f}")
        
        logger.info(f"\nBest Fold: {best_fold['fold']}")
        logger.info(f"  SSIM:  {best_fold['ssim']:.4f}")
        logger.info(f"  PSNR:  {best_fold['psnr']:.2f} dB")
        logger.info(f"  MAE:   {best_fold['mae']:.6f}")
        logger.info(f"  RMSE:  {best_fold['rmse']:.6f}")
        logger.info(f"  ME:    {best_fold['me']:.6f}")
        
        logger.info(f"\nResults saved to: {final_results_dir}")
        logger.info(f"  - Summary report: {report_path}")
        logger.info(f"  - JSON summary: {json_path}")
        logger.info(f"  - Best model: {best_model_dest}")
        logger.info("="*70)
        
    except Exception as e:
        logger.error(f"Error generating final summary: {str(e)}")
        traceback.print_exc()
        raise


# =====================================================================
# MAIN
# =====================================================================

def main():
    """Main training pipeline with robust memory management"""
    try:
        logger.info("="*70)
        logger.info("Enhanced UNet3D Training with Comprehensive Metrics (6-Layer)")
        logger.info("Mixed Precision Training Support")
        logger.info("="*70)
        
        # Setup
        set_seed(Config.SEED)
        
        # GPU info
        if torch.cuda.is_available():
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        logger.info("")
        
        logger.info("="*70)
        logger.info("STARTING 5-FOLD CROSS-VALIDATION")
        logger.info("="*70)
        
        all_results = []
        original_batch_size = Config.BATCH_SIZE
        
        for fold in range(1, Config.NUM_FOLDS + 1):
            logger.info("")
            logger.info("="*60)
            logger.info(f"FOLD {fold}")
            logger.info("="*60)
            
            # Reset batch size to original
            Config.BATCH_SIZE = original_batch_size
            
            # Aggressive memory cleanup before starting fold
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            gc.collect()
            
            # Small delay to ensure cleanup completes
            time.sleep(3)
            
            fold_success = False
            retry_count = 0
            max_retries = 2
            
            while not fold_success and retry_count <= max_retries:
                try:
                    if retry_count > 0:
                        # Reduce batch size for retry
                        Config.BATCH_SIZE = max(1, original_batch_size - retry_count)
                        logger.info(f"Retry {retry_count}: Reducing batch size to {Config.BATCH_SIZE}")
                        
                        # More aggressive cleanup before retry
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            torch.cuda.synchronize()
                        gc.collect()
                        time.sleep(5)
                    
                    # Train the fold
                    result = train_fold(fold)
                    all_results.append(result)
                    fold_success = True
                    
                    # Cleanup after successful training
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                    gc.collect()
                    time.sleep(2)
                    
                    logger.info(f"Fold {fold} completed successfully!")
                    
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        retry_count += 1
                        logger.error(f"Fold {fold} attempt {retry_count} failed: CUDA OOM")
                        
                        # Emergency cleanup
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            torch.cuda.synchronize()
                        gc.collect()
                        time.sleep(5)
                        
                        if retry_count > max_retries:
                            logger.error(f"Fold {fold} failed after {max_retries} retries. Skipping...")
                            break
                    else:
                        logger.error(f"Fold {fold} failed with non-OOM error: {str(e)}")
                        break
                        
                except Exception as e:
                    logger.error(f"Fold {fold} failed with unexpected error: {str(e)}")
                    traceback.print_exc()
                    break
            
            # Reset batch size after fold
            Config.BATCH_SIZE = original_batch_size
        
        # Generate final summary if we have at least 2 folds
        logger.info("")
        logger.info("="*70)
        logger.info("CROSS-VALIDATION COMPLETED")
        logger.info("="*70)
        
        if len(all_results) >= 2:
            logger.info("")
            logger.info("="*70)
            logger.info("GENERATING FINAL SUMMARY")
            logger.info("="*70)
            
            generate_final_summary(all_results)
        else:
            logger.warning(f"Only {len(all_results)} fold(s) completed. Need at least 2 for summary.")
        
        logger.info("")
        logger.info("="*70)
        logger.info("TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("="*70)
        
    except Exception as e:
        logger.error(f"Training pipeline failed: {str(e)}")
        traceback.print_exc()
        raise
    finally:
        # Final cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    main()
