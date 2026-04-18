PYTHON = py -3.11
STEPS  = 50000

.PHONY: setup record check train test all devices

## Installer les dépendances (openWakeWord + PyTorch CPU + outils)
setup:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install torch --index-url https://download.pytorch.org/whl/cpu

## Lister les périphériques audio
devices:
	$(PYTHON) scripts/record.py --list

## Enregistrer des échantillons depuis le micro
record:
	$(PYTHON) scripts/record.py

## Vérifier la qualité des WAV enregistrés
check:
	$(PYTHON) scripts/check_audio.py

## Calculer les features, télécharger les négatifs, entraîner, exporter
train:
	$(PYTHON) train.py --steps $(STEPS)

## Tester le modèle en temps réel depuis le micro
test:
	$(PYTHON) scripts/test_live.py

## Pipeline complet : vérification + entraînement
all:
	$(PYTHON) pipeline.py all --steps $(STEPS)
