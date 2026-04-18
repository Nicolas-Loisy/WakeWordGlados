# Wake word « hey GLaDOS »

Pipeline d'entraînement d'un wake word personnalisé en français basé sur [OpenWakeWord](https://github.com/dscripka/openWakeWord).

---

## Vue d'ensemble

```
Micro 16kHz → embeddings Google speech_embedding (ONNX) → DNN custom (PyTorch) → score [0,1]
```

Le modèle custom est un petit réseau fully-connected entraîné sur :
- **Positifs** : vos enregistrements de « hey GLaDOS »
- **Négatifs** : features de parole générale téléchargées depuis HuggingFace (~176 Mo)

Sortie : `models/wakeword/hey_glados.onnx`

---

## Installation

```bash
# Dépendances principales
pip install openWakeWord onnxruntime sounddevice numpy "scipy<1.15" onnx huggingface_hub

# PyTorch CPU (versions précises requises pour la compatibilité)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

Python 3.11 recommandé.

---

## Workflow

### Étape 1 — Enregistrer des échantillons

```bash
python scripts/record.py
```

Session interactive : appuyez sur Entrée pour enregistrer 2 secondes, `q` pour quitter.

Chaque fichier est sauvegardé dans `wakeword_data/positive/sample_NNN.wav` (16kHz, mono, 16-bit PCM).

**Visez 150+ enregistrements.** Variez :
- Débit et intonation
- Distance au micro
- Pièces différentes
- Avec ou sans bruit de fond

Pour lister vos périphériques audio :

```bash
python scripts/record.py --list
python scripts/record.py --device 2  # utiliser le périphérique n°2
```

### Étape 2 — Vérifier la qualité

```bash
python scripts/check_audio.py
```

Vérifie que chaque WAV est bien 16kHz / mono / 16-bit et entre 0.5 et 4 secondes.

### Étape 3 — Entraîner

```bash
python train.py
```

Ce script :
1. Calcule les embeddings Google speech\_embedding de vos WAV (via `openwakeword.utils.AudioFeatures`)
2. Télécharge `validation_set_features.npy` (~176 Mo) depuis HuggingFace la première fois
3. Entraîne le DNN (100 époques par défaut)
4. Exporte `models/wakeword/hey_glados.onnx`

Options :

```bash
python train.py --epochs 200          # plus d'époques si recall insuffisant
python train.py --skip_download       # si les features négatives sont déjà là
```

Les features positives sont mises en cache dans `wakeword_data/features/positive_features.npy` — recalculées uniquement si absentes.

### Étape 4 — Tester en temps réel

```bash
python scripts/test_live.py
```

Charge le modèle ONNX et écoute en continu depuis le micro. Affiche le score à chaque détection.

```bash
python scripts/test_live.py --threshold 0.7   # seuil plus permissif
python scripts/test_live.py --list            # lister les périphériques
```

---

## Raccourcis Makefile

```bash
make record    # enregistrer
make check     # vérifier les WAV
make train     # entraîner (STEPS=50000 par défaut)
make test      # tester en live
make all       # check + train
```

---

## Intégration GLaDOS

Placez le modèle dans `models/` et configurez `config.yaml` :

```yaml
wakeword:
  provider: openwakeword
  model: ./models/wakeword/hey_glados.onnx
  threshold: 0.8
```

---

## Réglages

| Problème | Solution |
|---|---|
| Trop de faux positifs | Augmentez `--threshold` (ex. `0.85`) ou `--epochs` |
| Wake word non détecté | Baissez `--threshold` (ex. `0.7`) ou ajoutez des enregistrements |
| Recall < 90% | Augmentez `--epochs 200` et ajoutez des variantes d'enregistrement |

---

## Structure du projet

```
WakeWordGlados/
├── scripts/
│   ├── record.py           enregistrement micro interactif
│   ├── check_audio.py      vérification qualité WAV
│   └── test_live.py        test en temps réel
├── wakeword_data/
│   ├── positive/           vos enregistrements WAV
│   └── features/           cache des embeddings (généré automatiquement)
├── models/wakeword/        modèle .onnx exporté
├── train.py                pipeline complet
├── pipeline.py             lanceur des étapes
├── config.yaml             config intégration GLaDOS
└── requirements.txt
```

---

## Ressources

- [openWakeWord — dépôt officiel](https://github.com/dscripka/openWakeWord)
- [Dataset HuggingFace — features négatives](https://huggingface.co/datasets/davidscripka/openwakeword_features)
- [Piper TTS](https://github.com/rhasspy/piper) — pour générer des échantillons synthétiques supplémentaires
