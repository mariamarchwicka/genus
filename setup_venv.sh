#!/usr/bin/env bash
set -e

VENV_DIR="venv"
ACTIVATE_PATH="${VENV_DIR}/bin/activate"

# Create new venv if missing or not activatable
if [[ ! -f "${ACTIVATE_PATH}" ]] || ! source "${ACTIVATE_PATH}" 2>/dev/null; then
	rm -rf "${VENV_DIR}"
	python3 -m venv "${VENV_DIR}"
	# shellcheck disable=SC1090
	source "${ACTIVATE_PATH}"
	python -m pip install --upgrade pip
fi
if [[ -f "requirements.txt" ]]; then
	python -m pip install -r requirements.txt
fi
source "${ACTIVATE_PATH}"
