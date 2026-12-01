"""Ablação do gerador sintético: o que cada componente contribui para a transferência ao real.

Variantes (todas com os limiares de risco do config.yaml atual, 10.000 instâncias, semente 42):
  - full v2: gerador calibrado atual.
  - uncalibrated v1: primeira versão do gerador, com faixas da literatura (sem regressão no M100).
  - no sensor noise/missing/outliers: sem ruído, faltantes e outliers.
  - uniform scenario priors: os 8 cenários com a mesma probabilidade.
  - stronger noise (16%): ruído relativo dobrado (mais "domain randomization").
  - fan gap closed: ventoinha sem ruído relativo (como no M100, quase constante).
Para cada variante: RF treinado no sintético, macro-F1 em junho e julho, e KS da ventoinha vs. junho.

Uso (na raiz do projeto):
    python src/models/generator_ablation.py
"""
import argparse
import copy
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp
from sklearn.base import clone
from sklearn.metrics import f1_score

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(RAIZ, "src", "generator"))
from generate import generate  # noqa: E402
from risk_index import compute_risk  # noqa: E402
from train_eval import CLASSES, FEATURES, modelos  # noqa: E402


def gerador_v1(caminho):
    spec = importlib.util.spec_from_file_location("generate_v1", caminho)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--june", default=os.path.join(RAIZ, "data", "interim", "m100_22-06_node_hour.csv"))
    ap.add_argument("--july", default=os.path.join(RAIZ, "data", "interim", "m100_22-07_node_hour.csv"))
    ap.add_argument("--config", default=os.path.join(RAIZ, "src", "generator", "config.yaml"))
    ap.add_argument("--v1-generator", default=os.path.join(RAIZ, "src", "generator", "generate_v1.py"))
    ap.add_argument("--v1-config", default=os.path.join(RAIZ, "src", "generator", "config_v1.yaml"))
    ap.add_argument("--out", default=os.path.join(RAIZ, "results", "tables", "revisao"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.config) as fh:
        cfg0 = yaml.safe_load(fh)
    with open(a.v1_config) as fh:
        cfg1 = yaml.safe_load(fh)
    cfg1["risk"] = copy.deepcopy(cfg0["risk"])  # mesmos limiares: só o gerador muda
    cod = {c: i for i, c in enumerate(CLASSES)}
    meses = {}
    for nome, cam in [("june", a.june), ("july", a.july)]:
        r = pd.read_csv(cam)
        meses[nome] = (r, compute_risk(r, cfg0)[1].map(cod).to_numpy())

    def var(**mud):
        c = copy.deepcopy(cfg0)
        for chave, valor in mud.items():
            sec, k = chave.split("__")
            c[sec][k] = valor
        return c

    variantes = {
        "full v2 (calibrated)": (generate, cfg0),
        "uncalibrated v1 (literature ranges)": (gerador_v1(a.v1_generator), cfg1),
        "no sensor noise, missing values or outliers": (generate, var(noise__sensor_rel_sigma=0.0,
                                                                     noise__missing_rate=0.0,
                                                                     noise__outlier_rate=0.0)),
        "uniform scenario priors": (generate, copy.deepcopy(cfg0)),
        "stronger sensor noise (16%)": (generate, var(noise__sensor_rel_sigma=0.16)),
        "fan gap closed (no noise on fan)": (generate, var(noise__exempt=["fan_speed"])),
    }
    nomes_cen = list(cfg0["scenarios"])
    variantes["uniform scenario priors"][1]["scenarios"] = {k: 1 / len(nomes_cen) for k in nomes_cen}

    rf = modelos(a.seed)["RandomForest"]
    fan_real = meses["june"][0]["fan_speed"].dropna().sample(50000, random_state=a.seed)
    linhas = []
    for nome, (gen, cfg) in variantes.items():
        s = gen(cfg, cfg0["n"], cfg0["seed"])
        m = clone(rf).fit(s[FEATURES], s["risk_level"].map(cod))
        dist = s["risk_level"].value_counts(normalize=True)
        linhas.append({"variant": nome, "synthetic_high_pct": 100 * dist.get("high", 0),
                       "ks_fan_vs_june": ks_2samp(s["fan_speed"].dropna(), fan_real).statistic,
                       **{f"macro_f1_{k}": f1_score(y, m.predict(r[FEATURES]), average="macro")
                          for k, (r, y) in meses.items()}})
        print(f"{nome:45s} jun {linhas[-1]['macro_f1_june']:.3f} | jul {linhas[-1]['macro_f1_july']:.3f} "
              f"| KS fan {linhas[-1]['ks_fan_vs_june']:.2f}")
    t = pd.DataFrame(linhas).round(4)
    t.to_csv(os.path.join(a.out, "generator_ablation.csv"), index=False)
    print(f"\nTabela em {os.path.join(a.out, 'generator_ablation.csv')}")


if __name__ == "__main__":
    main()
