"""
PyTorch model architectures for multi-modal plant disease classification.

Three architectures:
1. MultiModal3DCNN: 3D-CNN for HS + 2D-CNN for MS/RGB + Transformer cross-attention fusion
2. MultiModal2DCNN: 2D-CNN branches for each modality with SE-attention
3. SpectralTransformer: Patch-based transformer for HS with CNN for MS/RGB
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


# ======================================================================
# BUILDING BLOCKS
# ======================================================================

class SE3D(nn.Module):
    """Squeeze-and-Excitation block for 3D feature maps."""
    def __init__(self, ch, r=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(),
            nn.Linear(ch, max(ch // r, 4)), nn.ReLU(True),
            nn.Linear(max(ch // r, 4), ch), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)


class SE2D(nn.Module):
    """Squeeze-and-Excitation block for 2D feature maps."""
    def __init__(self, ch, r=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(ch, max(ch // r, 4)), nn.ReLU(True),
            nn.Linear(max(ch // r, 4), ch), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1)


# ======================================================================
# ENCODERS
# ======================================================================

class HS3DEncoder(nn.Module):
    """3D-CNN encoder for Hyperspectral: (N,1,125,32,32) -> (N,out_dim)"""
    def __init__(self, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=(7, 3, 3), padding=(3, 1, 1)),
            nn.BatchNorm3d(16), nn.ReLU(True), SE3D(16),
            nn.MaxPool3d((2, 2, 2)),
            nn.Conv3d(16, 32, kernel_size=(5, 3, 3), padding=(2, 1, 1)),
            nn.BatchNorm3d(32), nn.ReLU(True), SE3D(32),
            nn.MaxPool3d((2, 2, 2)),
            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(64), nn.ReLU(True), SE3D(64),
            nn.MaxPool3d((2, 2, 2)),
            nn.AdaptiveAvgPool3d(1), nn.Flatten(),
        )
        self.proj = nn.Linear(64, out_dim)

    def forward(self, x):
        return self.proj(self.net(x))


class MS2DEncoder(nn.Module):
    """2D-CNN encoder for Multispectral: (N,5,64,64) -> (N,out_dim)"""
    def __init__(self, in_ch=5, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(True), SE2D(32),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True), SE2D(64),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True), SE2D(128),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.proj = nn.Linear(128, out_dim)

    def forward(self, x):
        return self.proj(self.net(x))


class RGB2DEncoder(nn.Module):
    """2D-CNN encoder for RGB: (N,3,64,64) -> (N,out_dim)"""
    def __init__(self, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(True), SE2D(32),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True), SE2D(64),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True), SE2D(128),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.proj = nn.Linear(128, out_dim)

    def forward(self, x):
        return self.proj(self.net(x))


class CrossAttentionFusion(nn.Module):
    """Transformer cross-attention fusion of 3 modality tokens."""
    def __init__(self, d_model=128, nhead=4, num_layers=2):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 4, dropout=0.1, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, tokens):
        return self.transformer(tokens).mean(dim=1)


# ======================================================================
# FULL MODELS
# ======================================================================

class MultiModal3DCNN(nn.Module):
    """
    3D-CNN + Transformer Fusion model. Best single model (OOF F1 ~0.72).
    HS processed with 3D convolutions, MS/RGB with 2D, fused via cross-attention.
    """
    def __init__(self, n_classes=3, d_model=128):
        super().__init__()
        self.hs_enc = HS3DEncoder(out_dim=d_model)
        self.ms_enc = MS2DEncoder(in_ch=5, out_dim=d_model)
        self.rgb_enc = RGB2DEncoder(out_dim=d_model)
        self.fusion = CrossAttentionFusion(d_model=d_model, nhead=4, num_layers=2)
        self.classifier = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(d_model, 64), nn.ReLU(True),
            nn.Dropout(0.3), nn.Linear(64, n_classes),
        )

    def forward(self, hs, ms, rgb):
        f_hs = self.hs_enc(hs)
        f_ms = self.ms_enc(ms)
        f_rgb = self.rgb_enc(rgb)
        tokens = torch.stack([f_hs, f_ms, f_rgb], dim=1)
        fused = self.fusion(tokens)
        return self.classifier(fused)


class MultiModal2DCNN(nn.Module):
    """
    2D-CNN model with SE-attention. OOF F1 ~0.71.
    HS treated as 2D image with 125 spectral channels.
    """
    def __init__(self, n_hs=125, n_ms=5, n_classes=3):
        super().__init__()
        self.hs_branch = nn.Sequential(
            nn.Conv2d(n_hs, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True), SE2D(64),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True), SE2D(128),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.ms_branch = nn.Sequential(
            nn.Conv2d(n_ms, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(True), SE2D(32),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True), SE2D(64),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.rgb_branch = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(True), SE2D(32),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True), SE2D(64),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(128 + 64 + 64, 128), nn.ReLU(True),
            nn.Dropout(0.3), nn.Linear(128, n_classes),
        )

    def forward(self, hs, ms, rgb):
        f_hs = self.hs_branch(hs)
        f_ms = self.ms_branch(ms)
        f_rgb = self.rgb_branch(rgb)
        return self.head(torch.cat([f_hs, f_ms, f_rgb], dim=1))


# ======================================================================
# DATASETS
# ======================================================================

class PlantDataset3D(Dataset):
    """Dataset for 3D-CNN (HS as 5D tensor: N,1,C,H,W)."""
    def __init__(self, hs, ms, rgb, hs_p99, ms_p99, labels=None, augment=False):
        self.hs = hs
        self.ms = ms
        self.rgb = rgb
        self.labels = labels
        self.augment = augment
        self.hs_p99 = hs_p99
        self.ms_p99 = ms_p99

    def __len__(self):
        return len(self.hs)

    def __getitem__(self, idx):
        hs = self.hs[idx].transpose(2, 0, 1).copy().astype(np.float32)
        ms = self.ms[idx].transpose(2, 0, 1).copy().astype(np.float32)
        rgb = self.rgb[idx].transpose(2, 0, 1).copy().astype(np.float32)

        hs = np.clip(hs / (self.hs_p99 + 1e-8), 0, 1)
        ms = np.clip(ms / (self.ms_p99 + 1e-8), 0, 1)
        rgb = rgb / 255.0

        if self.augment:
            if np.random.random() > 0.5:
                hs = hs[:, :, ::-1].copy()
                ms = ms[:, :, ::-1].copy()
                rgb = rgb[:, :, ::-1].copy()
            if np.random.random() > 0.5:
                hs = hs[:, ::-1, :].copy()
                ms = ms[:, ::-1, :].copy()
                rgb = rgb[:, ::-1, :].copy()
            k = np.random.randint(4)
            if k > 0:
                hs = np.rot90(hs, k, (1, 2)).copy()
                ms = np.rot90(ms, k, (1, 2)).copy()
                rgb = np.rot90(rgb, k, (1, 2)).copy()
            if np.random.random() > 0.5:
                hs = np.clip(hs + np.random.normal(0, 0.015, hs.shape).astype(np.float32), 0, 1)
            if np.random.random() > 0.7:
                start = np.random.randint(0, 115)
                length = np.random.randint(3, 10)
                hs[start:start + length] = 0

        hs_3d = np.expand_dims(hs, axis=0)  # (1, 125, 32, 32)
        return (
            torch.from_numpy(np.ascontiguousarray(hs_3d)),
            torch.from_numpy(np.ascontiguousarray(ms)),
            torch.from_numpy(np.ascontiguousarray(rgb)),
            self.labels[idx] if self.labels is not None else -1,
        )


class PlantDataset2D(Dataset):
    """Dataset for 2D-CNN (HS as 4D tensor: N,C,H,W)."""
    def __init__(self, hs, ms, rgb, hs_p99, ms_p99, labels=None, augment=False):
        self.hs = hs
        self.ms = ms
        self.rgb = rgb
        self.labels = labels
        self.augment = augment
        self.hs_p99 = hs_p99
        self.ms_p99 = ms_p99

    def __len__(self):
        return len(self.hs)

    def __getitem__(self, idx):
        hs = self.hs[idx].transpose(2, 0, 1).copy().astype(np.float32)
        ms = self.ms[idx].transpose(2, 0, 1).copy().astype(np.float32)
        rgb = self.rgb[idx].transpose(2, 0, 1).copy().astype(np.float32)

        hs = np.clip(hs / (self.hs_p99 + 1e-8), 0, 1)
        ms = np.clip(ms / (self.ms_p99 + 1e-8), 0, 1)
        rgb = rgb / 255.0

        if self.augment:
            if np.random.random() > 0.5:
                hs = hs[:, :, ::-1].copy()
                ms = ms[:, :, ::-1].copy()
                rgb = rgb[:, :, ::-1].copy()
            if np.random.random() > 0.5:
                hs = hs[:, ::-1, :].copy()
                ms = ms[:, ::-1, :].copy()
                rgb = rgb[:, ::-1, :].copy()
            k = np.random.randint(4)
            if k > 0:
                hs = np.rot90(hs, k, (1, 2)).copy()
                ms = np.rot90(ms, k, (1, 2)).copy()
                rgb = np.rot90(rgb, k, (1, 2)).copy()
            if np.random.random() > 0.5:
                hs = np.clip(hs + np.random.normal(0, 0.015, hs.shape).astype(np.float32), 0, 1)
            if np.random.random() > 0.7:
                start = np.random.randint(0, 115)
                length = np.random.randint(3, 10)
                hs[start:start + length] = 0

        return (
            torch.from_numpy(np.ascontiguousarray(hs)),
            torch.from_numpy(np.ascontiguousarray(ms)),
            torch.from_numpy(np.ascontiguousarray(rgb)),
            self.labels[idx] if self.labels is not None else -1,
        )
