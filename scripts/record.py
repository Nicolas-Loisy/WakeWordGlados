"""
Session d'enregistrement interactive pour les échantillons positifs du wake word.

Usage:
    python scripts/record.py
    python scripts/record.py --output_dir ./wakeword_data/positive --duration 2.5
    python scripts/record.py --list     # lister les périphériques audio

Commandes pendant la session :
    [Entrée]  enregistrer un échantillon
    l         lister les périphériques audio
    q         quitter
"""
import argparse
from pathlib import Path

import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav

SAMPLE_RATE = 16000
PHRASE = "hey GLaDOS"


def list_devices():
    print("\nPériphériques audio disponibles :")
    print(sd.query_devices())
    print()


def record_sample(duration: float, device: int | None = None) -> np.ndarray:
    print(f"  Parlez maintenant ({duration}s)... ", end="", flush=True)
    audio = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        device=device,
    )
    sd.wait()
    print("OK")
    return audio.flatten()


def save_wav(path: Path, audio: np.ndarray):
    wav.write(str(path), SAMPLE_RATE, audio)


def main():
    parser = argparse.ArgumentParser(description="Enregistrer des échantillons de wake word")
    parser.add_argument("--output_dir", default="./wakeword_data/positive", help="Dossier de sortie")
    parser.add_argument("--duration", type=float, default=2.0, help="Durée d'enregistrement en secondes (défaut: 2.0)")
    parser.add_argument("--device", type=int, default=None, help="Index du périphérique audio (voir --list)")
    parser.add_argument("--list", action="store_true", help="Lister les périphériques audio et quitter")
    args = parser.parse_args()

    if args.list:
        list_devices()
        return

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Trouver le prochain index disponible
    existing = sorted(output_dir.glob("sample_*.wav"))
    next_idx = len(existing) + 1

    print(f"\n=== Session d'enregistrement — wake word : « {PHRASE} » ===")
    print(f"  Dossier   : {output_dir.resolve()}")
    print(f"  Durée     : {args.duration}s par sample")
    print(f"  Départ    : sample_{next_idx:03d}.wav")
    print()
    print("Conseils : variez le débit, la distance au micro, l'intonation.")
    print("Visez 150+ échantillons pour un bon modèle.")
    print()
    print("Commandes : [Entrée] enregistrer | [l] lister les appareils | [q] quitter")
    print()

    recorded = 0
    while True:
        try:
            cmd = input(f"[{next_idx:03d}] > ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            break

        if cmd in ("q", "quit", "exit"):
            break
        elif cmd == "l":
            list_devices()
            continue
        else:
            try:
                audio = record_sample(args.duration, args.device)
                out_path = output_dir / f"sample_{next_idx:03d}.wav"
                save_wav(out_path, audio)
                amplitude = int(np.abs(audio).max())
                print(f"  Sauvegardé : {out_path.name}  (amplitude max={amplitude})")
                if amplitude < 500:
                    print("  [AVERTISSEMENT] Amplitude très faible — vérifiez votre micro.")
                next_idx += 1
                recorded += 1
            except Exception as e:
                print(f"  [ERREUR] {e}")

    print(f"\n{recorded} échantillon(s) enregistré(s) cette session. Total dans le dossier : {next_idx - 1}")


if __name__ == "__main__":
    main()
