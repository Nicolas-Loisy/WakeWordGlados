"""
Lance les étapes du pipeline wake word 'hey GLaDOS'.

Étapes disponibles :
  record     — session d'enregistrement micro interactif
  check      — vérifie la qualité des WAV positifs
  train      — calcule les features, télécharge les négatifs, entraîne, exporte
  test       — teste le modèle .onnx en temps réel depuis le micro

Usage :
  python pipeline.py record
  python pipeline.py check
  python pipeline.py train [--steps 50000]
  python pipeline.py test
  python pipeline.py all     # check → train (sans record ni test)
"""
import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]):
    print(f"\n>>> {' '.join(cmd)}\n", flush=True)
    subprocess.run(cmd, check=True)


def step_record():
    run([sys.executable, "scripts/record.py"])


def step_check():
    run([sys.executable, "scripts/check_audio.py"])


def step_train(extra_args: list[str]):
    run([sys.executable, "train.py"] + extra_args)


def step_test():
    run([sys.executable, "scripts/test_live.py"])


def main():
    parser = argparse.ArgumentParser(description="Pipeline wake word hey GLaDOS")
    parser.add_argument(
        "step",
        nargs="?",
        default="all",
        choices=["record", "check", "train", "test", "all"],
        help="Étape à exécuter (défaut: all = check + train)",
    )
    parser.add_argument("--steps", type=int, default=50000, help="Étapes d'entraînement (pour train)")
    args = parser.parse_args()

    extra = ["--steps", str(args.steps)]

    if args.step == "record":
        step_record()
    elif args.step == "check":
        step_check()
    elif args.step == "train":
        step_train(extra)
    elif args.step == "test":
        step_test()
    elif args.step == "all":
        print("\n" + "=" * 55)
        print("  Étape 1/2 : vérification des WAV")
        print("=" * 55)
        step_check()
        print("\n" + "=" * 55)
        print("  Étape 2/2 : entraînement")
        print("=" * 55)
        step_train(extra)

    print("\nPipeline terminé.")


if __name__ == "__main__":
    main()
