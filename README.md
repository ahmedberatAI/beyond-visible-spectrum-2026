# Beyond Visible Spectrum: AI for Agriculture 2026

**Kaggle Competition** | [ICPR 2026](https://www.kaggle.com/competitions/beyond-visible-spectrum-ai-for-agriculture-2026) | Macro F1: **0.81052**

3-class plant disease classification (Health / Rust / Other) using multi-modal imaging: Hyperspectral (125 bands), Multispectral (5 bands), and RGB.

## Approach

77-model ensemble with OOF probability stacking:

```
                   ┌──────────────────┐
                   │   Raw Data       │
                   │ HS (32x32x125)   │
                   │ MS (64x64x5)     │
                   │ RGB (64x64x3)    │
                   └────────┬─────────┘
                            │
              ┌─────────────┼─────────────┐
              ▼             ▼             ▼
     ┌────────────┐  ┌───────────┐  ┌──────────┐
     │  Neural    │  │ Spectral  │  │ Texture  │
     │  Networks  │  │ Features  │  │ Features │
     │  (6 CNN)   │  │ (467 dim) │  │ (363 dim)│
     └─────┬──────┘  └─────┬─────┘  └─────┬────┘
           │               │               │
           │         ┌─────┴─────┐   ┌─────┴─────┐
           │         │  ML Models│   │  ML Models│
           │         │  (21 mod) │   │  (24 mod) │
           │         └─────┬─────┘   └─────┬─────┘
           │               │               │
           │         ┌─────┴─────────┬─────┘
           │         │  Combined     │
           │         │  Features     │
           │         │  (830 dim)    │
           │         └──────┬────────┘
           │                │
           │          ┌─────┴─────┐
           │          │ ML Models │
           │          │ (10 mod)  │
           │          └─────┬─────┘
           │                │
           └───────┬────────┘
                   ▼
          ┌────────────────┐
          │ OOF Stacking   │
          │ (77 models)    │
          │ XGBoost Meta   │
          │ OOF F1=0.7430  │
          └────────┬───────┘
                   ▼
          ┌────────────────┐
          │  Submission    │
          │  Macro F1:     │
          │  0.81052       │
          └────────────────┘
```

### Model Families

| Family | Count | Best Single OOF F1 | Description |
|--------|-------|---------------------|-------------|
| 3D-CNN | 3 | 0.7202 | 3D-Conv on HS + 2D on MS/RGB + Transformer cross-attention fusion |
| 2D-CNN | 3 | 0.7151 | 2D-Conv with SE-attention, HS treated as 125-channel image |
| Spectral ML | 21 | 0.6965 | XGBoost/CatBoost/LightGBM/RF/ET on 467 spectral features |
| Texture ML | 24 | 0.6951 | Same classifiers on 363 GLCM/LBP/RGB/wavelet features |
| Combined ML | 10 | 0.7159 | Same classifiers on 830 merged features |
| Meta-signature | 6 | 0.7148 | Vegetation indices + pixel-level stats + PCA |

### Key Techniques

- **Multi-modal fusion**: 3D convolutions for spectral dimension + cross-attention transformer
- **SE-attention**: Squeeze-and-Excitation blocks in all CNN branches
- **Mixup augmentation**: Alpha=0.3 with spectral band dropout
- **Test-time augmentation**: 4 geometric transforms (flip/rotate)
- **Spectral features**: NDVI, GNDVI, EVI, SAVI, red-edge position, 25+ vegetation indices
- **Texture features**: GLCM, LBP, wavelet decomposition, Fourier, absorption band analysis
- **OOF stacking**: 5-fold CV, multi-seed XGBoost meta-learner on 77x3=231 probability features

## Dataset

| Split | Samples | Labels |
|-------|---------|--------|
| Train | 600 | 200 Health, 200 Rust, 200 Other |
| Test  | 300 | Hidden |

Three modalities per sample:
- **Hyperspectral (HS)**: 32x32 pixels, 125 spectral bands (400-1000nm), `.tif`
- **Multispectral (MS)**: 64x64 pixels, 5 bands, `.tif`
- **RGB**: 64x64 pixels, 3 channels, `.png`

## Repository Structure

```
├── README.md
├── requirements.txt
├── run_pipeline.py          # End-to-end pipeline entry point
├── src/
│   ├── config.py            # Paths, constants, hyperparameters
│   ├── data.py              # Data loading (HS/MS/RGB)
│   ├── features.py          # Spectral (467) + Texture (363) feature extraction
│   ├── models.py            # PyTorch architectures (3D-CNN, 2D-CNN)
│   ├── train_nn.py          # Neural network training (5-fold CV, multi-seed)
│   ├── train_ml.py          # ML model training (XGBoost, CatBoost, LightGBM, etc.)
│   ├── ensemble.py          # OOF probability stacking
│   └── predict.py           # Submission generation
└── results/
    └── submission.csv       # Final submission (Macro F1: 0.81052)
```

## Reproducing

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set up data

Download competition data from Kaggle and place it so the directory structure is:
```
data/Kaggle_Prepared/
├── train/
│   ├── HS/    # 600 .tif files
│   ├── MS/    # 600 .tif files
│   └── RGB/   # 600 .png files
└── val/
    ├── HS/    # 300 .tif files
    ├── MS/    # 300 .tif files
    └── RGB/   # 300 .png files
```

Or set the environment variable: `export BV_DATA_DIR=/path/to/Kaggle_Prepared`

### 3. Run the pipeline

```bash
# Full pipeline (GPU recommended, ~2-3 hours)
python run_pipeline.py

# Or run individual steps:
python run_pipeline.py --step train_nn    # ~1.5 hours on GPU
python run_pipeline.py --step train_ml    # ~30 minutes
python run_pipeline.py --step ensemble    # ~2 minutes
python run_pipeline.py --step predict     # ~1 second
```

## Results

| Metric | Score |
|--------|-------|
| Public Leaderboard | **0.81052** |
| OOF Stacking F1 | 0.7430 |
| Best Single Model (3D-CNN) | 0.7202 |
