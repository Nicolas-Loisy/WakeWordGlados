"""
Teste le modèle wake word en temps réel depuis le micro.

Usage:
    python scripts/test_live.py
    python scripts/test_live.py --model ./models/wakeword/hey_glados.onnx --threshold 0.7
    python scripts/test_live.py --list
"""
import argparse
import sys
from pathlib import Path

CHUNK = 1280  # 80 ms à 16kHz (taille attendue par openWakeWord en streaming)


def list_devices():
    import sounddevice as sd
    print("\nPériphériques audio disponibles :")
    print(sd.query_devices())
    print()


def run(model_path: str, threshold: float, device: int | None):
    import numpy as np
    import sounddevice as sd
    import openwakeword

    model_file = Path(model_path)
    if not model_file.exists():
        print(f"[ERREUR] Modèle introuvable : {model_file.resolve()}")
        print("Lancez d'abord : python train.py")
        sys.exit(1)

    print(f"\nChargement du modèle : {model_file}")
    oww = openwakeword.Model(
        wakeword_models=[str(model_file)],
        inference_framework="onnx",
    )

    model_key = list(oww.models.keys())[0]
    print(f"Modèle chargé : {model_key}")
    print(f"Seuil         : {threshold}")
    print(f"\nGLaDOS en ligne. En attente du wake word...")
    print("(Ctrl+C pour quitter)\n")

    detections = 0

    def audio_callback(indata: np.ndarray, frames: int, time_info, status):
        nonlocal detections
        if status:
            print(f"[AUDIO STATUS] {status}", flush=True)

        audio = indata[:, 0].astype(np.int16)
        prediction = oww.predict(audio)
        score = prediction.get(model_key, 0.0)

        if score >= threshold:
            detections += 1
            print(f"*** Wake word détecté ! (score={score:.3f}, n={detections}) ***", flush=True)
        elif score > 0.3:
            print(f"  score={score:.3f}", flush=True)

    try:
        with sd.InputStream(
            samplerate=16000,
            channels=1,
            dtype="int16",
            blocksize=CHUNK,
            device=device,
            callback=audio_callback,
        ):
            while True:
                sd.sleep(100)
    except KeyboardInterrupt:
        print(f"\nArrêt. {detections} détection(s) au total.")


def main():
    parser = argparse.ArgumentParser(description="Test live du wake word hey GLaDOS")
    parser.add_argument("--model", default="./models/wakeword/hey_glados.onnx", help="Chemin vers le modèle .onnx")
    parser.add_argument("--threshold", type=float, default=0.8, help="Seuil de détection (défaut: 0.8)")
    parser.add_argument("--device", type=int, default=None, help="Index du périphérique audio")
    parser.add_argument("--list", action="store_true", help="Lister les périphériques audio et quitter")
    args = parser.parse_args()

    if args.list:
        list_devices()
        return

    run(args.model, args.threshold, args.device)


if __name__ == "__main__":
    main()
