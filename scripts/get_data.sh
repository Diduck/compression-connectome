#!/bin/sh
# Télécharge les données d'entrée du modèle de Shiu et al. (FlyWire v783), ~104 Mo.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/raw
for f in Connectivity_783.parquet Completeness_783.csv; do
  [ -s "data/raw/$f" ] || curl -sSL -o "data/raw/$f" "https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/main/$f"
done
ls -l data/raw
