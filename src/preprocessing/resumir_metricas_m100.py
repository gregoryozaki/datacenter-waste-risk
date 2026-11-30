"""Resume as métricas IPMI do M100 que interessam ao projeto (faixa de valores e intervalo de amostragem).
Uso: python src/preprocessing/resumir_metricas_m100.py data/raw/year_month=20-04
"""
import os
import sys
import pandas as pd

raiz = sys.argv[1] if len(sys.argv) > 1 else "data/raw/year_month=20-04"
metricas = [
    "ambient", "ps0_input_power", "ps1_input_power", "gv100card0", "gv100card1",
    "p0_power", "p1_power", "p0_mem_power", "fan_disk_power", "pcie",
    "fan0_0", "gpu0_core_temp", "gpu0_mem_temp", "p0_vdd_temp", "dimm0_temp",
]

for m in metricas:
    pasta = os.path.join(raiz, "plugin=ipmi_pub", f"metric={m}")
    if not os.path.isdir(pasta):
        print(f"{m}: pasta não encontrada")
        continue
    df = pd.read_parquet(pasta, columns=["timestamp", "value", "node"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    v = pd.to_numeric(df["value"], errors="coerce")
    um_no = df[df["node"] == df["node"].iloc[0]].sort_values("timestamp")
    passo = um_no["timestamp"].diff().median()
    print(f"{m:16s} nós={df['node'].nunique():4d} "
          f"período={df['timestamp'].min():%d/%m %H:%M}→{df['timestamp'].max():%d/%m %H:%M} "
          f"passo≈{passo} | min={v.min():.1f} p50={v.median():.1f} p95={v.quantile(.95):.1f} max={v.max():.1f}")
