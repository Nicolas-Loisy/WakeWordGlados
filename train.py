"""
Entraîne le modèle wake word 'hey GLaDOS' à partir de vos enregistrements.

Pipeline :
  1. Calcule les embeddings Google speech_embedding de vos WAV positifs
  2. Télécharge les features de parole négatives (~176 Mo, une seule fois)
  3. Entraîne un petit DNN PyTorch et exporte en .onnx

Prérequis :
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install openWakeWord sounddevice scipy huggingface_hub

Usage :
  python train.py                     # tout automatique
  python train.py --epochs 300
  python train.py --skip_download     # si les features négatives sont déjà là
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wav_io
import torch
import torch.nn as nn

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

POSITIVE_DIR = Path("./wakeword_data/positive")
FEATURES_DIR = Path("./wakeword_data/features")
MODEL_DIR    = Path("./models/wakeword")
MODEL_NAME   = "hey_glados"

HF_REPO      = "davidscripka/openwakeword_features"
HF_FILENAME  = "validation_set_features.npy"  # ~176 Mo — parole négative
CLIP_SAMPLES = 32000   # 2 s × 16 000 Hz
N_FRAMES     = 16      # fenêtres de 16 frames (= ~1.28 s d'embeddings)
EMBED_DIM    = 96      # dimension des embeddings Google speech_embedding


# ---------------------------------------------------------------------------
# Modèle DNN (identique à celui d'openWakeWord mais sans importer openwakeword.train)
# ---------------------------------------------------------------------------

class WakeWordModel(nn.Module):
    def __init__(self, n_frames: int = N_FRAMES, embed_dim: int = EMBED_DIM, layer_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_frames * embed_dim, layer_dim),
            nn.LayerNorm(layer_dim),
            nn.ReLU(),
            nn.Linear(layer_dim, layer_dim),
            nn.LayerNorm(layer_dim),
            nn.ReLU(),
            nn.Linear(layer_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Étape 1 : Chargement et embeddings des WAV positifs
# ---------------------------------------------------------------------------

def load_wavs(wav_dir: Path) -> np.ndarray:
    files = sorted(wav_dir.glob("*.wav"))
    if not files:
        log.error(f"Aucun fichier WAV dans {wav_dir.resolve()}")
        sys.exit(1)

    clips = []
    for f in files:
        try:
            sr, data = wav_io.read(str(f))
            if data.ndim > 1:
                data = data[:, 0]
            if sr != 16000:
                log.warning(f"{f.name}: {sr} Hz ignoré (attendu 16000)")
                continue
            if len(data) < CLIP_SAMPLES:
                data = np.pad(data, (0, CLIP_SAMPLES - len(data)))
            else:
                data = data[:CLIP_SAMPLES]
            clips.append(data.astype(np.int16))
        except Exception as e:
            log.warning(f"Impossible de lire {f.name}: {e}")

    if not clips:
        log.error("Aucun WAV valide trouvé.")
        sys.exit(1)

    log.info(f"Chargé {len(clips)} clips depuis {wav_dir}")
    return np.array(clips)


def compute_positive_features(clips: np.ndarray, cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        log.info(f"Features positives en cache : {cache_path}")
        return np.load(str(cache_path))

    import openwakeword
    from openwakeword.utils import AudioFeatures

    log.info("Téléchargement des modèles openWakeWord (melspectrogram + embedding)…")
    openwakeword.utils.download_models()

    log.info("Calcul des embeddings positifs…")
    F = AudioFeatures(inference_framework="onnx")
    features = F.embed_clips(clips, batch_size=min(32, len(clips)))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(cache_path), features)
    log.info(f"Features positives sauvegardées : shape={features.shape}")
    return features


# ---------------------------------------------------------------------------
# Étape 2 : Téléchargement des features négatives
# ---------------------------------------------------------------------------

def download_neg_features(skip: bool) -> Path:
    dest = FEATURES_DIR / HF_FILENAME
    if dest.exists():
        log.info(f"Features négatives déjà présentes : {dest}")
        return dest

    if skip:
        log.error(f"--skip_download mais {dest} introuvable.")
        sys.exit(1)

    log.info(f"Téléchargement {HF_FILENAME} (~176 Mo) depuis HuggingFace…")
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
        hf_hub_download(
            repo_id=HF_REPO,
            filename=HF_FILENAME,
            repo_type="dataset",
            local_dir=str(FEATURES_DIR),
        )
    except Exception as e:
        log.error(f"Téléchargement échoué : {e}")
        sys.exit(1)

    log.info("Téléchargement terminé.")
    return dest


# ---------------------------------------------------------------------------
# Étape 3 : DataLoaders
# ---------------------------------------------------------------------------

def make_windows(arr: np.ndarray, n_frames: int) -> np.ndarray:
    """(N, frames, 96) → (K, n_frames, 96) par fenêtres non chevauchantes."""
    if arr.ndim == 2:
        # format (N_seq, 96) — séquences continues de frames
        total = arr.shape[0]
        n = total // n_frames
        if n == 0:
            return np.empty((0, n_frames, EMBED_DIM), dtype=np.float32)
        return arr[:n * n_frames].reshape(n, n_frames, EMBED_DIM).astype(np.float32)
    elif arr.ndim == 3:
        # format (N_clips, frames, 96) — clips individuels
        frames = arr.shape[1]
        if frames >= n_frames:
            return arr[:, -n_frames:, :].astype(np.float32)
        # pad
        pad = np.zeros((arr.shape[0], n_frames - frames, EMBED_DIM), dtype=np.float32)
        return np.concatenate([arr.astype(np.float32), pad], axis=1)
    else:
        raise ValueError(f"Forme inattendue : {arr.shape}")


def build_dataloaders(pos_features: np.ndarray, neg_path: Path, n_frames: int = N_FRAMES):
    log.info("Préparation des données d'entraînement…")

    neg_raw = np.load(str(neg_path), mmap_mode="r")  # (N, 96)
    log.info(f"Features négatives chargées : {neg_raw.shape}")

    neg_windows = make_windows(neg_raw, n_frames)
    pos_windows = make_windows(pos_features, n_frames)
    log.info(f"Négatifs : {len(neg_windows)} fenêtres  |  Positifs : {len(pos_windows)} fenêtres")

    # Split 80/20 sur les négatifs
    split = int(len(neg_windows) * 0.8)
    neg_train = neg_windows[:split]
    neg_val   = neg_windows[split:]

    # Sur-échantillonnage des positifs pour équilibrer
    ratio = max(1, len(neg_train) // max(1, len(pos_windows)))
    pos_train = np.tile(pos_windows, (ratio, 1, 1))

    # Training loader
    X_tr = np.vstack([pos_train, neg_train])
    y_tr = np.hstack([np.ones(len(pos_train)), np.zeros(len(neg_train))]).astype(np.float32)
    idx = np.random.permutation(len(y_tr))
    X_tr, y_tr = X_tr[idx], y_tr[idx]

    train_ds = torch.utils.data.TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=256, shuffle=True)

    # Validation loader
    X_val = np.vstack([pos_windows, neg_val])
    y_val = np.hstack([np.ones(len(pos_windows)), np.zeros(len(neg_val))]).astype(np.float32)
    val_ds = torch.utils.data.TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=512)

    log.info(f"Train : {len(y_tr)} samples  |  Val : {len(y_val)} samples")
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Étape 4 : Entraînement
# ---------------------------------------------------------------------------

def train(model: WakeWordModel, train_loader, val_loader, epochs: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device : {device}")
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCELoss()

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            pred = model(X_batch).squeeze(1)
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y_batch)
        scheduler.step()

        if epoch % max(1, epochs // 20) == 0 or epoch == epochs:
            model.eval()
            val_loss, correct, total = 0.0, 0, 0
            tp, fp, tn, fn = 0, 0, 0, 0
            with torch.no_grad():
                for X_v, y_v in val_loader:
                    X_v, y_v = X_v.to(device), y_v.to(device)
                    pred_v = model(X_v).squeeze(1)
                    val_loss += criterion(pred_v, y_v).item() * len(y_v)
                    pred_cls = (pred_v >= 0.5).float()
                    correct += (pred_cls == y_v).sum().item()
                    total += len(y_v)
                    tp += ((pred_cls == 1) & (y_v == 1)).sum().item()
                    fp += ((pred_cls == 1) & (y_v == 0)).sum().item()
                    tn += ((pred_cls == 0) & (y_v == 0)).sum().item()
                    fn += ((pred_cls == 0) & (y_v == 1)).sum().item()
            val_loss /= total
            acc = correct / total * 100
            recall = tp / max(1, tp + fn) * 100
            fpr = fp / max(1, fp + tn) * 100
            avg_train = total_loss / sum(len(b[0]) for b in train_loader)
            log.info(
                f"Époque {epoch:3d}/{epochs}  "
                f"train_loss={avg_train:.4f}  val_loss={val_loss:.4f}  "
                f"acc={acc:.1f}%  recall={recall:.1f}%  FPR={fpr:.2f}%"
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)
        log.info(f"Meilleur modèle restauré (val_loss={best_val_loss:.4f})")
    return model


# ---------------------------------------------------------------------------
# Étape 5 : Export ONNX
# ---------------------------------------------------------------------------

def export_onnx(model: WakeWordModel, output_path: Path, n_frames: int = N_FRAMES):
    model.eval()
    dummy = torch.randn(1, n_frames, EMBED_DIM)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model.cpu(),
        dummy,
        str(output_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}},
        opset_version=13,
    )
    log.info(f"Modèle exporté : {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Entraîner le wake word hey GLaDOS")
    parser.add_argument("--positive_dir", default=str(POSITIVE_DIR))
    parser.add_argument("--epochs", type=int, default=100, help="Époques d'entraînement (défaut: 100)")
    parser.add_argument("--skip_download", action="store_true")
    args = parser.parse_args()

    log.info("=== Entraînement wake word hey GLaDOS ===")

    clips       = load_wavs(Path(args.positive_dir))
    pos_feat    = compute_positive_features(clips, FEATURES_DIR / "positive_features.npy")
    neg_path    = download_neg_features(skip=args.skip_download)
    train_ld, val_ld = build_dataloaders(pos_feat, neg_path)

    model = WakeWordModel(n_frames=N_FRAMES, embed_dim=EMBED_DIM, layer_dim=128)
    model = train(model, train_ld, val_ld, epochs=args.epochs)

    onnx_path = MODEL_DIR / f"{MODEL_NAME}.onnx"
    export_onnx(model, onnx_path)

    log.info("")
    log.info("=" * 55)
    log.info(f"Modèle prêt : {onnx_path}")
    log.info(f"Testez avec : py -3.11 scripts/test_live.py")
    log.info("=" * 55)


if __name__ == "__main__":
    main()
