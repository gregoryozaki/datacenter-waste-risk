"""Sensibilidade aos limiares das regras: cada limiar a 80% e 120% do valor do config.yaml.

Para cada variação: gera de novo o sintético com o limiar alterado (mesma semente, então os
atributos são os mesmos e só o rótulo muda), recalcula o rótulo do real com o mesmo limiar,
treina o RF no sintético e avalia no real. Também testa todos os limiares juntos a 80% e 120%.
Fica de fora R6 (carbono), que não existe no real.

Uso (na raiz do projeto):
    python src/models/sensitivity_thresholds.py
    python src/models/sensitivity_thresholds.py --real data/interim/m100_22-07_node_hour.csv --out results/tables/22-07
"""
import argparse
import copy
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
from generate import generate  # noqa: E402
from risk_index import compute_risk  # noqa: E402
from train_eval import CLASSES, FEATURES, modelos  # noqa: E402

LIMIARES = {  # parâmetro do config -> regra
    "p_idle_high_w": "R1", "gpu_idle_util_pct": "R2", "failed_min_h": "R3", "failed_long_h": "R3",
    "power_no_work_ratio": "R4", "power_no_work_util": "R4", "hot_no_work_temp_c": "R4b",
    "hot_no_work_util": "R4b", "fan_high": "R5", "fan_low_cpu": "R5", "fan_low_gpu": "R5",
    "stalled_cpu": "R7", "stalled_gpu": "R7",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default=os.path.join(RAIZ, "data", "interim", "m100_22-06_node_hour.csv"))
    ap.add_argument("--config", default=os.path.join(RAIZ, "src", "generator", "config.yaml"))
    ap.add_argument("--out", default=os.path.join(RAIZ, "results", "tables"))
    ap.add_argument("--factors", type=float, nargs="*", default=[0.8, 1.2])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.config) as fh:
        cfg0 = yaml.safe_load(fh)
    cod = {c: i for i, c in enumerate(CLASSES)}
    r = pd.read_csv(a.real)
    rf = modelos(a.seed)["RandomForest"]

    def avaliar(cfg):
        s = generate(cfg, cfg["n"], cfg["seed"])
        _, lvl = compute_risk(r, cfg)
        y = lvl.map(cod).to_numpy()
        m = clone(rf).fit(s[FEATURES], s["risk_level"].map(cod))
        p = m.predict(r[FEATURES])
        dist = np.bincount(y, minlength=3) / len(y)
        return {"real_moderate_pct": 100 * dist[1], "real_high_pct": 100 * dist[2],
                "macro_f1": f1_score(y, p, average="macro"),
                "f1_high": f1_score(y, p, labels=[2], average="macro", zero_division=0)}

    linhas = [{"parameter": "baseline", "rule": "-", "factor": 1.0, "value": np.nan, **avaliar(cfg0)}]
    print(f"baseline: macro-F1 {linhas[0]['macro_f1']:.3f}")
    for par, regra in LIMIARES.items():
        for f in a.factors:
            cfg = copy.deepcopy(cfg0)
            cfg["risk"][par] = cfg0["risk"][par] * f
            linhas.append({"parameter": par, "rule": regra, "factor": f, "value": cfg["risk"][par], **avaliar(cfg)})
            print(f"{par:22s} x{f}: macro-F1 {linhas[-1]['macro_f1']:.3f}")
    for f in a.factors:
        cfg = copy.deepcopy(cfg0)
        for par in LIMIARES:
            cfg["risk"][par] = cfg0["risk"][par] * f
        linhas.append({"parameter": "all thresholds", "rule": "all", "factor": f, "value": np.nan, **avaliar(cfg)})
        print(f"{'todos':22s} x{f}: macro-F1 {linhas[-1]['macro_f1']:.3f}")

    t = pd.DataFrame(linhas).round(4)
    t.to_csv(os.path.join(a.out, "sensitivity_thresholds.csv"), index=False)
    var = t[t["parameter"] != "baseline"]
    print(f"\nmacro-F1: baseline {t['macro_f1'].iloc[0]:.3f} | min {var['macro_f1'].min():.3f} "
          f"({var.loc[var['macro_f1'].idxmin(), 'parameter']} x{var.loc[var['macro_f1'].idxmin(), 'factor']}) "
          f"| max {var['macro_f1'].max():.3f} | mediana {var['macro_f1'].median():.3f}")
    print(f"Tabela em {os.path.join(a.out, 'sensitivity_thresholds.csv')}")


if __name__ == "__main__":
    main()
