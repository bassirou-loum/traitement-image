#!/usr/bin/env bash
# ─── Setup du Système de Pointage ────────────────────────────────────────────
set -e

PYTHON="/usr/local/opt/python@3.11/bin/python3.11"
if ! command -v "$PYTHON" &>/dev/null; then
  PYTHON="python3"
fi

echo "Python utilisé : $($PYTHON --version)"
echo ""

# Virtualenv
if [ ! -d ".venv" ]; then
  echo "➤ Création du virtualenv..."
  "$PYTHON" -m venv .venv
fi

source .venv/bin/activate
echo "➤ Mise à jour de pip..."
pip install --upgrade pip --quiet

echo "➤ Installation des dépendances..."
# --prefer-binary force les wheels pré-compilés (évite la compilation depuis les sources)
pip install --prefer-binary cmake
pip install --prefer-binary dlib
pip install --prefer-binary face-recognition
pip install --prefer-binary "opencv-python-headless>=4.8.0"
pip install --prefer-binary "mediapipe>=0.10.0"
pip install --prefer-binary flask "numpy>=1.24.0,<2.0.0"

echo ""
echo "✓ Installation terminée !"
echo ""
echo "Pour démarrer l'application :"
echo "  source .venv/bin/activate"
echo "  python app.py"
echo ""
echo "Puis ouvrez : http://localhost:5000"
