"""Lista os plugins e métricas do M100 (Zenodo 7588815) e mostra as colunas de cada uma.
Uso: python src/preprocessing/inspecionar_m100.py data/raw/20-04
"""
import os
import sys
import pandas as pd

raiz = sys.argv[1] if len(sys.argv) > 1 else "data/raw/20-04"
if not os.path.isdir(raiz):
    sys.exit(f"Pasta não encontrada: {raiz}. Confira o nome da pasta extraída do .tar.")

for dirpath, dirs, files in sorted(os.walk(raiz)):
    pq = [f for f in files if f.endswith(".parquet")]
    if not pq:
        continue
    caminho = os.path.join(dirpath, pq[0])
    try:
        df = pd.read_parquet(caminho)
        print(f"{os.path.relpath(dirpath, raiz)} | {len(pq)} arquivo(s) | "
              f"{len(df)} linhas no 1º | colunas: {list(df.columns)}")
    except Exception as e:
        print(f"{os.path.relpath(dirpath, raiz)} | erro ao ler: {e}")
