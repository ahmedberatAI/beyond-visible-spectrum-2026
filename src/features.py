"""
Feature extraction: spectral (467 features) + texture (363 features).

Two independent feature families that capture complementary signal:
- Spectral: vegetation indices, band statistics, derivatives, PCA, spatial patterns
- Texture: GLCM, LBP, RGB color/gradient, wavelet, Fourier, absorption analysis
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import argrelextrema
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
import pywt
import cv2

from .config import N_HS_BANDS, WAVELENGTHS, get_band_idx


# ======================================================================
# SPECTRAL FEATURES (from V17 pipeline, ~467 features)
# ======================================================================

def extract_spectral_features(hs, ms):
    """
    Extract spectral features from one HS (32,32,125) + MS (64,64,5) sample.

    Features include:
    - Mean/std spectrum per band
    - Percentiles and higher-order statistics for key bands
    - First/second spectral derivatives
    - Vegetation indices (NDVI, GNDVI, EVI, SAVI, etc.)
    - Spectral segment statistics
    - Spatial features (center-vs-edge ratio, spatial variance)
    - MS band ratios and cross-modal features
    """
    feats = {}
    eps = 1e-6
    mean_spec = hs.mean(axis=(0, 1))
    std_spec = hs.std(axis=(0, 1))

    # Raw mean spectrum (125 features)
    for i in range(N_HS_BANDS):
        feats[f"hs_mean_{i}"] = mean_spec[i]

    # Std spectrum (every 2nd band)
    for i in range(0, N_HS_BANDS, 2):
        feats[f"hs_std_{i}"] = std_spec[i]

    # Percentiles and higher-order stats for key bands
    key_bands = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 124]
    for b in key_bands:
        band_data = hs[:, :, b].flatten()
        feats[f"hs_p10_{b}"] = np.percentile(band_data, 10)
        feats[f"hs_p25_{b}"] = np.percentile(band_data, 25)
        feats[f"hs_p75_{b}"] = np.percentile(band_data, 75)
        feats[f"hs_p90_{b}"] = np.percentile(band_data, 90)
        feats[f"hs_skew_{b}"] = float(stats.skew(band_data))
        feats[f"hs_kurt_{b}"] = float(stats.kurtosis(band_data))

    # Spectral derivatives
    d1 = np.diff(mean_spec)
    for i in range(0, len(d1), 2):
        feats[f"hs_d1_{i}"] = d1[i]
    d2 = np.diff(d1)
    for i in range(0, len(d2), 4):
        feats[f"hs_d2_{i}"] = d2[i]

    # Vegetation indices
    red_idx, nir_idx, green_idx, blue_idx = 52, 83, 31, 10
    red_edge_idx = 62
    red = mean_spec[red_idx] + eps
    nir = mean_spec[nir_idx] + eps
    green = mean_spec[green_idx] + eps
    blue = mean_spec[blue_idx] + eps
    red_edge = mean_spec[red_edge_idx] + eps

    feats["ndvi"] = (nir - red) / (nir + red)
    feats["gndvi"] = (nir - green) / (nir + green)
    feats["ndre"] = (nir - red_edge) / (nir + red_edge)
    feats["evi"] = 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1)
    feats["savi"] = 1.5 * (nir - red) / (nir + red + 0.5)
    feats["pri"] = (mean_spec[25] - mean_spec[27]) / (mean_spec[25] + mean_spec[27] + eps)
    feats["ari"] = 1 / green - 1 / red_edge
    feats["cri"] = 1 / (mean_spec[25] + eps) - 1 / (mean_spec[35] + eps)
    feats["sipi"] = (nir - mean_spec[8]) / (nir - red)

    # Spectral shape features
    feats["red_edge_slope"] = mean_spec[red_edge_idx] - mean_spec[red_idx]
    feats["nir_plateau"] = mean_spec[90] - mean_spec[80]
    feats["vis_slope"] = mean_spec[50] - mean_spec[10]
    feats["total_reflectance"] = mean_spec.sum()
    feats["spectral_entropy"] = float(stats.entropy(mean_spec / (mean_spec.sum() + eps)))

    # Segment-based features
    n_seg = 10
    seg_sz = N_HS_BANDS // n_seg
    for s in range(n_seg):
        start = s * seg_sz
        end = start + seg_sz if s < n_seg - 1 else N_HS_BANDS
        seg = mean_spec[start:end]
        feats[f"seg_mean_{s}"] = seg.mean()
        feats[f"seg_std_{s}"] = seg.std()
        feats[f"seg_max_{s}"] = seg.max()
        feats[f"seg_range_{s}"] = seg.max() - seg.min()

    # Spatial: center vs edge ratio
    center = hs[12:20, 12:20, :].mean(axis=(0, 1))
    edge = np.concatenate([
        hs[:4, :, :].reshape(-1, N_HS_BANDS),
        hs[-4:, :, :].reshape(-1, N_HS_BANDS),
        hs[:, :4, :].reshape(-1, N_HS_BANDS),
        hs[:, -4:, :].reshape(-1, N_HS_BANDS),
    ]).mean(axis=0)
    center_edge_ratio = center / (edge + eps)
    for i in range(0, N_HS_BANDS, 10):
        feats[f"hs_ce_ratio_{i}"] = center_edge_ratio[i]

    # Spatial variance per key band
    for b in [20, 40, 60, 80, 100]:
        feats[f"hs_spatial_var_{b}"] = hs[:, :, b].var()

    # MS features
    ms_mean = ms.mean(axis=(0, 1))
    ms_std = ms.std(axis=(0, 1))
    for i in range(5):
        feats[f"ms_mean_{i}"] = ms_mean[i]
        feats[f"ms_std_{i}"] = ms_std[i]

    feats["ms_ratio_01"] = ms_mean[0] / (ms_mean[1] + eps)
    feats["ms_ratio_02"] = ms_mean[0] / (ms_mean[2] + eps)
    feats["ms_ratio_12"] = ms_mean[1] / (ms_mean[2] + eps)
    feats["ms_ratio_34"] = ms_mean[3] / (ms_mean[4] + eps)
    feats["ms_ndvi"] = (ms_mean[4] - ms_mean[2]) / (ms_mean[4] + ms_mean[2] + eps)

    # MS spatial features
    ms_center = ms[24:40, 24:40, :].mean(axis=(0, 1))
    ms_edge = np.concatenate([ms[:8, :, :].reshape(-1, 5), ms[-8:, :, :].reshape(-1, 5)]).mean(axis=0)
    for i in range(5):
        feats[f"ms_ce_ratio_{i}"] = ms_center[i] / (ms_edge[i] + eps)
        feats[f"ms_spatial_var_{i}"] = ms[:, :, i].var()

    # Cross-modal HS-MS correlation
    hs_5band = [mean_spec[i * 25:(i + 1) * 25].mean() for i in range(5)]
    for i in range(5):
        feats[f"cross_ratio_{i}"] = hs_5band[i] / (ms_mean[i] + eps)

    return feats


# ======================================================================
# TEXTURE FEATURES (from V18 pipeline, ~363 features)
# ======================================================================

def _quantize_band(band, levels=32):
    bmin, bmax = band.min(), band.max()
    if bmax - bmin < 1e-8:
        return np.zeros_like(band, dtype=np.uint8)
    normalized = (band - bmin) / (bmax - bmin)
    return (normalized * (levels - 1)).astype(np.uint8)


def _extract_glcm(band_2d, prefix, levels=32):
    feats = {}
    q = _quantize_band(band_2d, levels)
    glcm = graycomatrix(
        q, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=levels, symmetric=True, normed=True,
    )
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]:
        vals = graycoprops(glcm, prop).flatten()
        feats[f"{prefix}_glcm_{prop}_mean"] = vals.mean()
        feats[f"{prefix}_glcm_{prop}_std"] = vals.std()
    return feats


def _extract_lbp(band_2d, prefix):
    feats = {}
    bmin, bmax = band_2d.min(), band_2d.max()
    if bmax - bmin < 1e-8:
        normalized = np.zeros_like(band_2d)
    else:
        normalized = ((band_2d - bmin) / (bmax - bmin) * 255).astype(np.float64)
    lbp = local_binary_pattern(normalized, P=8, R=1, method="uniform")
    n_bins = 10
    hist, _ = np.histogram(lbp, bins=n_bins, range=(0, n_bins), density=True)
    for i in range(n_bins):
        feats[f"{prefix}_lbp_{i}"] = hist[i]
    return feats


def _extract_wavelet(spectrum, prefix):
    feats = {}
    coeffs = pywt.wavedec(spectrum, "db4", level=4)
    for level, c in enumerate(coeffs):
        feats[f"{prefix}_wl{level}_mean"] = c.mean()
        feats[f"{prefix}_wl{level}_std"] = c.std()
        feats[f"{prefix}_wl{level}_energy"] = np.sum(c ** 2)
        feats[f"{prefix}_wl{level}_max"] = np.abs(c).max()
    return feats


def _extract_absorption(spectrum, prefix):
    feats = {}
    eps = 1e-8
    maxima_idx = argrelextrema(spectrum, np.greater, order=5)[0]
    if len(maxima_idx) < 2:
        maxima_idx = np.array([0, len(spectrum) - 1])
    continuum = np.interp(np.arange(len(spectrum)), maxima_idx, spectrum[maxima_idx])
    cr = spectrum / (continuum + eps)

    feats[f"{prefix}_cr_min"] = cr.min()
    feats[f"{prefix}_cr_mean"] = cr.mean()
    feats[f"{prefix}_cr_std"] = cr.std()

    deepest_idx = np.argmin(cr)
    feats[f"{prefix}_abs_position"] = deepest_idx / len(spectrum)
    feats[f"{prefix}_abs_depth"] = 1 - cr[deepest_idx]

    half_depth = 1 - 0.5 * (1 - cr[deepest_idx])
    below_half = np.where(cr < half_depth)[0]
    feats[f"{prefix}_abs_width"] = (
        (below_half[-1] - below_half[0]) / len(spectrum) if len(below_half) > 0 else 0.0
    )

    absorption_bands = np.where(cr < 0.95)[0]
    if len(absorption_bands) > 0:
        feats[f"{prefix}_n_absorptions"] = np.sum(np.diff(absorption_bands) > 3) + 1
    else:
        feats[f"{prefix}_n_absorptions"] = 0
    return feats


def _extract_rgb_features(rgb):
    feats = {}
    eps = 1e-6

    if rgb.max() > 255:
        rgb_u8 = (rgb / rgb.max() * 255).astype(np.uint8)
    elif rgb.max() <= 1.0:
        rgb_u8 = (rgb * 255).astype(np.uint8)
    else:
        rgb_u8 = rgb.astype(np.uint8)

    # Color histograms
    for c, cname in enumerate(["r", "g", "b"]):
        ch = rgb_u8[:, :, c]
        feats[f"rgb_{cname}_mean"] = ch.mean()
        feats[f"rgb_{cname}_std"] = ch.std()
        feats[f"rgb_{cname}_median"] = np.median(ch)
        feats[f"rgb_{cname}_p10"] = np.percentile(ch, 10)
        feats[f"rgb_{cname}_p90"] = np.percentile(ch, 90)
        hist, _ = np.histogram(ch, bins=8, range=(0, 256), density=True)
        for i in range(8):
            feats[f"rgb_{cname}_hist_{i}"] = hist[i]

    # HSV features
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV)
    for c, cname in enumerate(["h", "s", "v"]):
        ch = hsv[:, :, c].astype(np.float32)
        feats[f"hsv_{cname}_mean"] = ch.mean()
        feats[f"hsv_{cname}_std"] = ch.std()

    # Color ratios
    r = rgb[:, :, 0].mean() + eps
    g = rgb[:, :, 1].mean() + eps
    b = rgb[:, :, 2].mean() + eps
    feats["rgb_rg_ratio"] = r / g
    feats["rgb_rb_ratio"] = r / b
    feats["rgb_gb_ratio"] = g / b
    feats["rgb_excess_green"] = 2 * g - r - b
    feats["rgb_excess_red"] = 1.4 * r - g
    feats["rgb_greenness"] = g / (r + g + b)
    feats["rgb_redness"] = r / (r + g + b)

    # Gradient features
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sobelx ** 2 + sobely ** 2)
    feats["rgb_grad_mean"] = grad_mag.mean()
    feats["rgb_grad_std"] = grad_mag.std()
    feats["rgb_grad_max"] = grad_mag.max()

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    feats["rgb_lap_mean"] = np.abs(lap).mean()
    feats["rgb_lap_std"] = lap.std()

    # GLCM and LBP on grayscale
    feats.update(_extract_glcm(gray.astype(np.float32), "rgb"))
    feats.update(_extract_lbp(gray.astype(np.float32), "rgb"))

    # Center vs edge
    h, w = rgb.shape[:2]
    ch, cw = h // 4, w // 4
    center_rgb = rgb[ch:3 * ch, cw:3 * cw, :].mean(axis=(0, 1))
    full_rgb = rgb.mean(axis=(0, 1))
    for c, cname in enumerate(["r", "g", "b"]):
        feats[f"rgb_ce_{cname}"] = center_rgb[c] / (full_rgb[c] + eps)

    return feats


def _extract_interband(hs):
    feats = {}
    mean_spec = hs.mean(axis=(0, 1))
    groups = {
        "vis": slice(0, 40),
        "rededge": slice(40, 70),
        "nir": slice(70, 105),
        "swir": slice(105, 125),
    }
    group_means = {}
    for gname, sl in groups.items():
        pixels = hs[:, :, sl].reshape(-1, sl.stop - sl.start)
        group_means[gname] = pixels.mean(axis=0)

    for i, (g1, m1) in enumerate(group_means.items()):
        for g2, m2 in list(group_means.items())[i + 1:]:
            min_len = min(len(m1), len(m2))
            if min_len > 1:
                corr = np.corrcoef(m1[:min_len], m2[:min_len])[0, 1]
                feats[f"interband_{g1}_{g2}_corr"] = corr if np.isfinite(corr) else 0

    band_diffs = np.diff(mean_spec)
    feats["spectral_roughness"] = np.std(band_diffs)
    feats["spectral_smoothness"] = 1.0 / (np.std(band_diffs) + 1e-6)

    autocorr_1 = np.corrcoef(mean_spec[:-1], mean_spec[1:])[0, 1]
    feats["spectral_autocorr_1"] = autocorr_1 if np.isfinite(autocorr_1) else 0
    autocorr_5 = np.corrcoef(mean_spec[:-5], mean_spec[5:])[0, 1]
    feats["spectral_autocorr_5"] = autocorr_5 if np.isfinite(autocorr_5) else 0

    return feats


def _extract_fourier(spectrum, prefix):
    feats = {}
    fft = np.fft.fft(spectrum)
    power = np.abs(fft[: len(spectrum) // 2]) ** 2
    feats[f"{prefix}_fft_dc"] = power[0]
    feats[f"{prefix}_fft_total_power"] = power.sum()
    feats[f"{prefix}_fft_peak_freq"] = np.argmax(power[1:]) + 1
    total = power.sum() + 1e-8
    for i in range(min(10, len(power))):
        feats[f"{prefix}_fft_{i}"] = power[i] / total
    return feats


def extract_texture_features(hs, ms, rgb):
    """
    Extract texture/RGB/wavelet features from one sample.

    Features include:
    - GLCM texture on key HS and MS bands
    - LBP histograms on key HS and MS bands
    - RGB color, gradient, and texture features
    - Wavelet decomposition of spectral curves
    - Absorption band analysis (continuum removal)
    - Inter-band correlation features
    - Fourier features from spectral signatures
    """
    feats = {}
    mean_spec = hs.mean(axis=(0, 1))

    # GLCM and LBP on key HS bands
    for b in [20, 40, 52, 62, 83, 100]:
        feats.update(_extract_glcm(hs[:, :, b], f"hs_b{b}"))
        feats.update(_extract_lbp(hs[:, :, b], f"hs_b{b}"))

    # GLCM and LBP on MS bands
    for b in range(5):
        feats.update(_extract_glcm(ms[:, :, b], f"ms_b{b}"))
        feats.update(_extract_lbp(ms[:, :, b], f"ms_b{b}"))

    # RGB features
    feats.update(_extract_rgb_features(rgb))

    # Wavelet on mean spectrum
    feats.update(_extract_wavelet(mean_spec, "hs"))

    # Absorption analysis
    feats.update(_extract_absorption(mean_spec, "hs"))

    # Inter-band correlations
    feats.update(_extract_interband(hs))

    # Fourier features
    feats.update(_extract_fourier(mean_spec, "hs"))

    # MS wavelet
    ms_mean = ms.mean(axis=(0, 1))
    if len(ms_mean) >= 4:
        coeffs = pywt.wavedec(ms_mean, "db2", level=1)
        for level, c in enumerate(coeffs):
            feats[f"ms_wl{level}_mean"] = c.mean()
            feats[f"ms_wl{level}_energy"] = np.sum(c ** 2)

    return feats


# ======================================================================
# BATCH EXTRACTION HELPERS
# ======================================================================

def extract_feature_matrix(data, feature_fn, verbose=True):
    """
    Extract features for all samples in a dataset dict.

    Args:
        data: dict with 'hs', 'ms', 'rgb' arrays.
        feature_fn: function(hs_sample, ms_sample, rgb_sample) -> dict.
        verbose: print progress.

    Returns:
        X: np.ndarray of shape (n_samples, n_features)
        feature_names: list of feature names
    """
    n = len(data["hs"])
    feat_list = []
    for i in range(n):
        if verbose and i % 100 == 0:
            print(f"  Extracting features: {i}/{n}...", flush=True)
        f = feature_fn(data["hs"][i], data["ms"][i], data["rgb"][i])
        feat_list.append(f)

    df = pd.DataFrame(feat_list).replace([np.inf, -np.inf], np.nan).fillna(0)
    return df.values.astype(np.float32), list(df.columns)


def build_feature_sets(train_data, val_data):
    """
    Build all feature sets used in the pipeline.

    Returns dict of {name: (train_X, val_X, feature_names)}.
    """
    print("\n[Features] Extracting spectral features...")
    spec_train, spec_names = extract_feature_matrix(
        train_data, lambda hs, ms, rgb: extract_spectral_features(hs, ms)
    )
    spec_val, _ = extract_feature_matrix(
        val_data, lambda hs, ms, rgb: extract_spectral_features(hs, ms), verbose=False
    )

    print("[Features] Extracting texture features...")
    tex_train, tex_names = extract_feature_matrix(
        train_data, lambda hs, ms, rgb: extract_texture_features(hs, ms, rgb)
    )
    tex_val, _ = extract_feature_matrix(
        val_data, lambda hs, ms, rgb: extract_texture_features(hs, ms, rgb), verbose=False
    )

    # PCA on spectral
    scaler = StandardScaler()
    spec_train_s = scaler.fit_transform(spec_train)
    spec_val_s = scaler.transform(spec_val)
    pca50 = PCA(n_components=50, random_state=42)
    spec_train_pca = pca50.fit_transform(spec_train_s)
    spec_val_pca = pca50.transform(spec_val_s)

    # Combined
    combo_train = np.hstack([spec_train, tex_train])
    combo_val = np.hstack([spec_val, tex_val])
    combo_names = spec_names + tex_names

    feature_sets = {
        "spectral": (spec_train, spec_val, spec_names),
        "spectral_pca": (
            np.hstack([spec_train, spec_train_pca]),
            np.hstack([spec_val, spec_val_pca]),
            spec_names + [f"pca_{i}" for i in range(50)],
        ),
        "texture": (tex_train, tex_val, tex_names),
        "combined": (combo_train, combo_val, combo_names),
    }

    print(f"[Features] Spectral: {spec_train.shape[1]}, Texture: {tex_train.shape[1]}, "
          f"Combined: {combo_train.shape[1]}")
    return feature_sets
