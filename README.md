# WakeWordGlados

Pipeline d'entraînement de wake word personnalisé basé sur [OpenWakeWord](https://github.com/dscripka/openWakeWord).

Conçu pour « hey GLaDOS » mais **utilisable pour n'importe quelle phrase de réveil** — il suffit de changer la phrase enregistrée et le nom du modèle dans `train.py`.

---

## Prérequis

Python 3.11+

```bash
pip install openWakeWord onnxruntime sounddevice numpy "scipy<1.15" onnx huggingface_hub
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

---

## Démarrage rapide

```bash
# 1. Enregistrer ~150 répétitions de votre phrase
python scripts/record.py

# 2. Vérifier la qualité des WAV
python scripts/check_audio.py

# 3. Entraîner et exporter le modèle
python train.py

# 4. Tester en temps réel
python scripts/test_live.py
```

Le guide complet est dans [wakeword.md](wakeword.md).

---

## Adapter à une autre phrase

Dans `train.py`, modifiez simplement :

```python
MODEL_NAME = "hey_glados"   # → nom du fichier .onnx produit
```

Le reste du pipeline est identique : enregistrez votre phrase cible avec `scripts/record.py`, lancez `train.py`, testez avec `scripts/test_live.py`.

---

## Structure

```
WakeWordGlados/
├── scripts/
│   ├── record.py           enregistrement micro interactif
│   ├── check_audio.py      vérification qualité WAV
│   └── test_live.py        test en temps réel
├── wakeword_data/
│   ├── positive/           vos enregistrements WAV
│   └── features/           cache des embeddings
├── models/wakeword/        modèle .onnx exporté
├── train.py                pipeline complet
├── config.yaml             config intégration GLaDOS
└── wakeword.md             guide détaillé
```
