# audio_detector.py
"""
Lightweight hybrid audio deepfake backend.
Provides AudioDeepfakeDetector.predict(filepath, sr=None) -> dict
No heavy models required. Works offline. Fast.
"""

import numpy as np
import soundfile as sf
from pathlib import Path
import json

# Try to use librosa when available (better features). Fallback to soundfile.
try:
    import librosa
except Exception:
    librosa = None

def safe_load_audio(path, sr=None):
    """
    Load audio path. If librosa available, resample to sr.
    Return (y: np.float32, fs: int)
    """
    if librosa:
        y, fs = librosa.load(path, sr=sr, mono=True)
        return y.astype(np.float32), fs
    data, fs = sf.read(path)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    # if sr requested but librosa not available, return native rate (no resample)
    return data.astype(np.float32), fs

# ---- Feature extractors ----
def mfcc_variability(y, sr, n_mfcc=13):
    if librosa is None:
        return 0.5
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    stds = np.std(mfcc, axis=1)
    means = np.mean(np.abs(mfcc), axis=1) + 1e-8
    ratios = stds / means
    val = np.median(ratios)
    return float(np.tanh(val * 2.5))

def spectral_artifact_score(y, sr):
    if librosa is None:
        return 0.5
    flat = librosa.feature.spectral_flatness(y=y + 1e-8)
    flat_med = float(np.median(flat))
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    contrast_med = float(np.median(contrast))
    artifact = float(np.clip(flat_med * 0.8 + (1.0 - np.tanh(contrast_med * 0.2)) * 0.2, 0.0, 1.0))
    return artifact

def embedding_stability_proxy(y, sr, hop_length=512, n_mels=64):
    if librosa is None:
        return 0.5
    S = np.abs(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, hop_length=hop_length))
    S = S / (np.maximum(1e-8, np.sum(S, axis=0, keepdims=True)))
    if S.shape[1] < 3:
        return 0.5
    sims = []
    for i in range(1, S.shape[1]):
        a = S[:, i - 1]
        b = S[:, i]
        denom = (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
        sims.append(np.dot(a, b) / denom)
    median_sim = float(np.median(sims))
    return float(np.clip(median_sim, 0.0, 1.0))

def clarity_score(y):
    if len(y) < 256:
        return 0.5
    energy = np.mean(y ** 2)
    noise = (np.median(np.abs(y - np.median(y))) ** 2) + 1e-8
    snr = energy / noise
    return float(np.tanh(np.sqrt(snr) / 3.0))

def compute_hybrid_score(y, sr):
    """
    Combine features into a single final_score in [0,1] where 1 means strongly real.
    """
    try:
        mfcc_var = mfcc_variability(y, sr)
        spec_art = spectral_artifact_score(y, sr)
        emb_stab = embedding_stability_proxy(y, sr)
        clarity = clarity_score(y)

        w_mfcc = 0.32
        w_clarity = 0.28
        w_spec = 0.22
        w_emb = 0.18

        real_raw = (w_mfcc * mfcc_var + w_clarity * clarity) - (w_spec * spec_art + w_emb * emb_stab)
        final = 1.0 / (1.0 + np.exp(-5.0 * (real_raw)))
        final = float(np.clip(final, 0.0, 1.0))

        return {
            "final_score": final,
            "mfcc_variability": float(mfcc_var),
            "spectral_artifact_score": float(spec_art),
            "embedding_stability": float(emb_stab),
            "clarity_score": float(clarity),
        }
    except Exception:
        return {
            "final_score": 0.5,
            "mfcc_variability": 0.5,
            "spectral_artifact_score": 0.5,
            "embedding_stability": 0.5,
            "clarity_score": 0.5,
        }

# ---- Detector wrapper ----
class AudioDeepfakeDetector:
    def __init__(self, db_config=None, default_sr=16000):
        """
        db_config not required here; present for compatibility.
        """
        self.db_config = db_config
        self.default_sr = default_sr

    def predict(self, filepath, sr=None):
        """
        filepath: path to audio file
        sr: sampling rate (optional)
        returns: dict with keys:
          filename, real_prob, fake_prob, notes, mfcc_variability, spectral_artifact_score, embedding_stability, clarity_score
        """
        sr = sr or self.default_sr
        try:
            y, fs = safe_load_audio(filepath, sr=sr)
            metrics = compute_hybrid_score(y, fs)
            final = metrics["final_score"]
            result = {
                "filename": Path(filepath).name,
                "real_prob": float(final),
                "fake_prob": float(1.0 - final),
                "notes": "hybrid_local",
                **metrics
            }
            return result
        except Exception as e:
            # return neutral error response
            return {
                "filename": Path(filepath).name,
                "real_prob": 0.5,
                "fake_prob": 0.5,
                "notes": f"error:{str(e)[:200]}",
                "mfcc_variability": 0.5,
                "spectral_artifact_score": 0.5,
                "embedding_stability": 0.5,
                "clarity_score": 0.5
            }

    # Optional convenience functions (not required)
    def summary(self):
        return {"type": "hybrid_local", "notes": "lightweight hybrid detector"}
