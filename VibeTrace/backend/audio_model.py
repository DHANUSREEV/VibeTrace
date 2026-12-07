"""Audio features and optional trained PyTorch scene model.

No checkpoint ships with the project. Before training, embeddings use the
spectral-v1 extractor and scene classification is reported as unavailable.
"""
from __future__ import annotations

import io
import os
from pathlib import Path

import librosa
import numpy as np

SCENES = ["temple", "market", "main_road", "bus_stand", "school", "hospital", "office", "residential", "factory", "beach", "park", "hill_station"]
MODEL_PATH = Path(os.getenv("VIBETRACE_MODEL_PATH", str(Path(__file__).resolve().parent.parent / "models" / "scene_classifier.pt")))


def extract_audio(data: bytes):
    y, sr = librosa.load(io.BytesIO(data), sr=16000, mono=True)
    if y.size == 0:
        raise ValueError("The recording is empty")
    duration = float(len(y) / sr)
    # Model input: MFCC (40), first/second deltas (40 each), spectral contrast (7).
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
    features = np.concatenate((mfcc, d1, d2, contrast), axis=0).astype(np.float32)
    if features.shape[1] < 200:
        features = np.pad(features, ((0, 0), (0, 200 - features.shape[1])))
    else:
        features = features[:, :200]
    # 512-bin log-mel pooled vector is also the pretraining fallback fingerprint.
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=256, n_mels=128, power=2.0)
    pooled = np.log1p(mel).mean(axis=1)
    spectral = np.interp(np.linspace(0, 1, 512), np.linspace(0, 1, len(pooled)), pooled).astype(np.float32)
    norm = float(np.linalg.norm(spectral))
    if norm:
        spectral /= norm
    rms = float(np.sqrt(np.mean(np.square(y))))
    return features, spectral, {"duration": duration, "sample_rate": sr, "rms": rms}


class AudioSceneModel:
    def __init__(self):
        self.model = None
        self.classes = SCENES
        self.version = "spectral-v1"
        if not MODEL_PATH.exists():
            return
        import torch
        from .train_model import SceneCNN
        checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        self.classes = checkpoint["classes"]
        self.model = SceneCNN(len(self.classes))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.torch = torch
        self.version = f"scene-cnn:{MODEL_PATH.stat().st_mtime_ns}"

    def infer(self, features, spectral_embedding):
        if self.model is None:
            return {"scene": None, "scene_confidence": None, "embedding": spectral_embedding, "model_version": self.version}
        torch = self.torch
        with torch.inference_mode():
            probs, embedding = self.model(torch.from_numpy(features[None, None, :, :]))
            probs = torch.softmax(probs, dim=1)[0].numpy()
            embedding = embedding[0].numpy()
        return {"scene": self.classes[int(probs.argmax())], "scene_confidence": float(probs.max()), "embedding": embedding.astype(np.float32), "model_version": self.version}


def encode_vector(values) -> str:
    return "[" + ",".join(f"{float(x):.8g}" for x in values) + "]"
