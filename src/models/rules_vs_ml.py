"""Regras direto vs. modelo treinado no sintético, quando a telemetria vem incompleta ou ruidosa.

Pergunta do revisor: se o rótulo vem das regras, por que não aplicar as regras direto?
Resposta testada aqui: com telemetria completa as regras são o próprio rótulo (F1 = 1 por construção),
mas na operação real os sensores falham ou vêm ruidosos. Comparamos, nos nó-horas reais com
telemetria completa (o rótulo de referência é calculado com os dados completos):

  - Regras aplicadas direto nos dados degradados (NaN faz a regra não pontuar).
  - Regras com fallback por mediana: entradas ausentes viram a mediana do sintético.
  - Regras com fallback físico: entradas ausentes são estimadas pelas relações do gerador
    (ex.: potência da GPU a partir da potência do nó; alocação a partir de load/GPU), resto pela mediana.
  - RF treinado no sintético completo, aplicado nos dados degradados (imputação pela mediana).
  - RF treinado no sintético sem o grupo que falta (o operador sabe qual sensor caiu).

Cenários: completo; sem telemetria de GPU; sem dados do escalonador (jobs); sem IPMI (potência
e ventoinha do nó); ruído de sensor (ruído multiplicativo gaussiano em todas as leituras contínuas).

Uso (na raiz do projeto):
    python src/models/rules_vs_ml.py
    python src/models/rules_vs_ml.py --real data/interim/m100_22-07_node_hour.csv --out results/tables/22-07
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import f1_score

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(RAIZ, "src", "generator"))
from risk_index import compute_risk  # noqa: E402
from train_eval import CLASSES, FEATURES, GPU_COLS, modelos  # noqa: E402

GRUPOS = {
    "GPU telemetry lost": ["gpu_power_w", "gpu_power_ratio", "gpu_util_pct", "gpu_util_max_pct",
                           "gpu_mem_used_pct", "gpu_power_limit_w", "gpu_temp_c"],
    "Scheduler (jobs) lost": ["node_allocated", "gpus_allocated", "n_jobs", "job_failed",
                              "failed_job_runtime_h"],
    "Node IPMI lost": ["node_power_w", "node_power_max_w", "fan_speed", "ambient_temp_c"],
    "GPU power lost only": ["gpu_power_w", "gpu_power_ratio", "gpu_power_limit_w"],
    "GPU utilization lost only": ["gpu_util_pct", "gpu_util_max_pct"],
}
CONTINUAS = ["node_power_w", "node_power_max_w", "gpu_power_w", "gpu_util_pct", "gpu_util_max_pct",
             "gpu_mem_used_pct", "gpu_temp_c", "ambient_temp_c", "outside_temp_c",
             "crac_compressor_pct", "fan_speed", "cpu_util_pct", "load_one"]


def com_ruido(df, sigma, rng):
    d = df.copy()
    for c in CONTINUAS:
        d[c] = d[c] * (1 + rng.normal(0, sigma, len(d)))
        if c.endswith("_pct"):
            d[c] = d[c].clip(0, 100)
    d["gpu_power_ratio"] = d["gpu_power_w"] / d["gpu_power_limit_w"]
    d["energy_kwh"] = d["node_power_w"] / 1000
    return d


ENTRADAS = ["node_power_w", "gpu_power_w", "gpu_util_max_pct", "gpu_temp_c", "fan_speed", "cpu_util_pct",
            "node_allocated", "gpus_allocated", "job_failed", "failed_job_runtime_h", "energy_kwh",
            "carbon_intensity_gco2_kwh"]


def fallback_mediana(df, med):
    d = df.copy()
    for c in ENTRADAS:
        if c in med and c != "carbon_intensity_gco2_kwh":
            d[c] = d[c].fillna(med[c])
    return d


def fallback_fisico(df, cfg, med):
    """Estima entradas ausentes com as relações físicas do gerador (config.yaml, seção physics)."""
    ph, hw = cfg["physics"], cfg["hardware"]
    base = float(np.mean(hw["node_base_w"]))
    k = float(np.mean(ph["gpu_w_per_util"]))
    idle = float(np.mean(hw["gpu_idle_w"]))
    d = df.copy()
    cpu = d["cpu_util_pct"].fillna(med["cpu_util_pct"])
    est_gpu = ((d["node_power_w"] - base - ph["node_w_per_cpu_util"] * cpu) / hw["n_gpus"]).clip(idle, hw["gpu_tdp_w"])
    d["gpu_power_w"] = d["gpu_power_w"].fillna(est_gpu)
    d["gpu_util_max_pct"] = d["gpu_util_max_pct"].fillna(((d["gpu_power_w"] - idle) / k).clip(0, 100))
    d["gpu_temp_c"] = d["gpu_temp_c"].fillna(ph["temp_b0"] + ph["temp_per_ambient"] * d["ambient_temp_c"]
                                             + ph["temp_per_gpu_w"] * d["gpu_power_w"])
    d["node_power_w"] = d["node_power_w"].fillna(base + hw["n_gpus"] * d["gpu_power_w"]
                                                 + ph["node_w_per_cpu_util"] * cpu)
    d["energy_kwh"] = d["energy_kwh"].fillna(d["node_power_w"] / 1000)
    d["fan_speed"] = d["fan_speed"].fillna(ph["fan_base"] + ph["fan_per_w_above_knee"]
                                           * (d["node_power_w"] - ph["fan_knee_w"]).clip(lower=0))
    ocupado = ((d["load_one"] > 1) | (d["gpu_util_max_pct"] > 5) | (d["gpu_mem_used_pct"] > 5)).astype(int)
    d["node_allocated"] = d["node_allocated"].fillna(ocupado)
    d["gpus_allocated"] = d["gpus_allocated"].fillna(hw["n_gpus"] * d["node_allocated"])
    d["job_failed"] = d["job_failed"].fillna(0)
    d["failed_job_runtime_h"] = d["failed_job_runtime_h"].fillna(0)
    return fallback_mediana(d, med)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default=os.path.join(RAIZ, "data", "synthetic", "synthetic_v2.csv"))
    ap.add_argument("--real", default=os.path.join(RAIZ, "data", "interim", "m100_22-06_node_hour.csv"))
    ap.add_argument("--config", default=os.path.join(RAIZ, "src", "generator", "config.yaml"))
    ap.add_argument("--out", default=os.path.join(RAIZ, "results", "tables"))
    ap.add_argument("--noise", type=float, nargs="*", default=[0.05, 0.10, 0.20])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)
    cod = {c: i for i, c in enumerate(CLASSES)}
    rng = np.random.default_rng(a.seed)

    s = pd.read_csv(a.synthetic)
    ys = s["risk_level"].map(cod).to_numpy()
    r = pd.read_csv(a.real)
    r = r[r[GPU_COLS].notna().all(axis=1)].reset_index(drop=True)  # referência: telemetria completa
    _, ref = compute_risk(r, cfg)
    y = ref.map(cod).to_numpy()
    print(f"Real com telemetria completa: {len(r)} nó-horas | classes {np.round(np.bincount(y, minlength=3) / len(y), 3)}")

    base = modelos(a.seed)["RandomForest"]
    rf_full = clone(base).fit(s[FEATURES], ys)
    med = s[[c for c in ENTRADAS if c in s.columns]].median()

    def f1(p):
        return f1_score(y, p, average="macro")

    def regras(df):
        return compute_risk(df, cfg)[1].map(cod).to_numpy()

    linhas = []
    linhas.append({"scenario": "Complete telemetry", "rules": f1(regras(r)),
                   "rules_median_fallback": f1(regras(fallback_mediana(r, med))),
                   "rules_physics_fallback": f1(regras(fallback_fisico(r, cfg, med))),
                   "rf_synthetic": f1(rf_full.predict(r[FEATURES])), "rf_synthetic_without_group": np.nan})
    for nome, cols in GRUPOS.items():
        d = r.copy()
        d[cols] = np.nan
        if "node_power_w" in cols:
            d["energy_kwh"] = np.nan
        feats = [f for f in FEATURES if f not in cols]
        rf_sem = clone(base).fit(s[feats], ys)
        linhas.append({"scenario": nome, "rules": f1(regras(d)),
                       "rules_median_fallback": f1(regras(fallback_mediana(d, med))),
                       "rules_physics_fallback": f1(regras(fallback_fisico(d, cfg, med))),
                       "rf_synthetic": f1(rf_full.predict(d[FEATURES])),
                       "rf_synthetic_without_group": f1(rf_sem.predict(d[feats]))})
        print(f"  {nome} ok")
    for sg in a.noise:
        d = com_ruido(r, sg, rng)
        linhas.append({"scenario": f"Sensor noise {int(sg * 100)}%", "rules": f1(regras(d)),
                       "rules_median_fallback": np.nan, "rules_physics_fallback": np.nan,
                       "rf_synthetic": f1(rf_full.predict(d[FEATURES])), "rf_synthetic_without_group": np.nan})
        print(f"  ruído {sg} ok")

    t = pd.DataFrame(linhas).round(4)
    t.to_csv(os.path.join(a.out, "rules_vs_ml.csv"), index=False)
    print("\n== Macro-F1 contra o rótulo da telemetria completa ==")
    print(t.to_string(index=False))
    print(f"\nTabela em {os.path.join(a.out, 'rules_vs_ml.csv')}")


if __name__ == "__main__":
    main()
