"""Train a scene classifier from WAV files arranged as data/<scene>/*.wav.

Example: python -m backend.train_model --data data/tn_audio --output models/scene_classifier.pt
This trains a scene model only; gather representative, consented data and evaluate
on held-out locations before using its output for verification decisions.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def feature_from_file(path):
    y, sr = librosa.load(path, sr=16000, mono=True, duration=20)
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    x = np.concatenate((m, librosa.feature.delta(m), librosa.feature.delta(m, order=2), librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)), axis=0)
    x = x[:, :200]
    if x.shape[1] < 200:
        x = np.pad(x, ((0, 0), (0, 200 - x.shape[1])))
    return x.astype(np.float32)


class AudioFolder(Dataset):
    def __init__(self, root):
        root = Path(root)
        self.classes = sorted(p.name for p in root.iterdir() if p.is_dir())
        raw = []
        for scene in self.classes:
            folder = root / scene
            for wav in folder.rglob("*.wav"):
                relative = wav.relative_to(folder)
                location = relative.parts[0] if len(relative.parts) > 1 else f"single:{wav.stem}"
                raw.append((wav, self.classes.index(scene), f"{scene}/{location}"))
        locations = {name: i for i, name in enumerate(sorted({item[2] for item in raw}))}
        self.items = [(path, label, locations[location]) for path, label, location in raw]
        if len(self.classes) < 2 or not self.items:
            raise SystemExit("Need at least two scene folders containing WAV files")
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        path, label, location = self.items[i]
        return torch.from_numpy(feature_from_file(path))[None], torch.tensor(label), torch.tensor(location)


class SceneCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(128, 256), nn.ReLU())
        self.embedding = nn.Linear(256, 512)
        self.classifier = nn.Linear(512, n_classes)
    def forward(self, x):
        h = self.encoder(x)
        e = nn.functional.normalize(self.embedding(h), dim=1)
        return self.classifier(e), e


def batch_triplet_loss(embeddings, locations, margin=0.2):
    distances = torch.cdist(embeddings, embeddings, p=2)
    same = locations[:, None].eq(locations[None, :])
    same.fill_diagonal_(False)
    different = ~locations[:, None].eq(locations[None, :])
    losses = []
    for i in range(len(embeddings)):
        if same[i].any() and different[i].any():
            hardest_positive = distances[i][same[i]].max()
            hardest_negative = distances[i][different[i]].min()
            losses.append(torch.relu(hardest_positive-hardest_negative+margin))
    return torch.stack(losses).mean() if losses else embeddings.sum()*0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="models/scene_classifier.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    ds = AudioFolder(args.data)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    model = SceneCNN(len(ds.classes))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        model.train(); total = 0.0
        for x, y, locations in loader:
            opt.zero_grad(); logits, embedding = model(x)
            loss = loss_fn(logits, y) + 0.25 * batch_triplet_loss(embedding, locations)
            loss.backward(); opt.step(); total += loss.item() * len(y)
        print(f"epoch {epoch + 1}/{args.epochs} loss={total / len(ds):.4f}")
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"classes": ds.classes, "state_dict": model.state_dict()}, output)
    print(f"Saved checkpoint: {output}")


if __name__ == "__main__": main()
