"""
Vérifie la qualité des fichiers WAV dans le dossier des exemples positifs.

Usage:
    python scripts/check_audio.py
    python scripts/check_audio.py --input_dir ./wakeword_data/positive
"""
import argparse
import wave
from pathlib import Path


def check_wav(path: Path) -> list[str]:
    issues = []
    try:
        with wave.open(str(path)) as w:
            sr = w.getframerate()
            ch = w.getnchannels()
            sw = w.getsampwidth()
            dur = w.getnframes() / sr

            if sr != 16000:
                issues.append(f"sample rate {sr} Hz (attendu 16000)")
            if ch != 1:
                issues.append(f"{ch} canaux (attendu mono=1)")
            if sw != 2:
                issues.append(f"sample width {sw * 8} bits (attendu 16-bit)")
            if dur < 0.5:
                issues.append(f"durée {dur:.2f}s trop courte (min 0.5s)")
            if dur > 4.0:
                issues.append(f"durée {dur:.2f}s trop longue (max 4s)")
    except Exception as e:
        issues.append(f"erreur lecture: {e}")
    return issues


def main():
    parser = argparse.ArgumentParser(description="Vérifier la qualité des WAV")
    parser.add_argument("--input_dir", default="./wakeword_data/positive", help="Dossier des WAV à vérifier")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    files = sorted(input_dir.glob("*.wav"))

    if not files:
        print(f"Aucun fichier WAV trouvé dans {input_dir.resolve()}")
        return

    print(f"Vérification de {len(files)} fichier(s) dans {input_dir.resolve()}\n")

    ok_count = 0
    error_count = 0
    for f in files:
        issues = check_wav(f)
        if issues:
            print(f"  [KO] {f.name}: {', '.join(issues)}")
            error_count += 1
        else:
            ok_count += 1

    if error_count == 0:
        print(f"  Tous les fichiers sont OK.")

    print(f"\nRésultat : {ok_count} OK  |  {error_count} erreur(s)  |  {len(files)} total")

    if ok_count < 100:
        print(f"\n[INFO] {ok_count} échantillon(s) valide(s) — visez au moins 100 avant d'entraîner.")
    elif ok_count < 200:
        print(f"\n[INFO] {ok_count} échantillons — correct pour un premier modèle, 200+ donnera de meilleurs résultats.")
    else:
        print(f"\n[OK] {ok_count} échantillons — vous pouvez lancer l'entraînement.")


if __name__ == "__main__":
    main()
