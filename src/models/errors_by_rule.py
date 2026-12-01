"""Por classe e por regra: onde o RF treinado no sintético erra em cada mês.

Reporta precisão, recall e F1 de cada classe, e, para os nó-horas moderate previstos como low,
quais regras dispararam (explica por que um mês tem desempenho diferente do outro).

Uso (na raiz do projeto):
    python src/models/errors_by_rule.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import precision_recall_fscore_support

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(RAIZ, "src", "generator"))
from risk_index import compute_risk, rule_points  # noqa: E402
from train_eval import CLASSES, FEATURES, GPU_COLS, modelos  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default=os.path.join(RAIZ, "data", "synthetic", "synthetic_v2.csv"))
    ap.add_argument("--june", default=os.path.join(RAIZ, "data", "interim", "m100_22-06_node_hour.csv"))
    ap.add_argument("--july", default=os.path.join(RAIZ, "data", "interim", "m100_22-07_node_hour.csv"))
    ap.add_argument("--config", default=os.path.join(RAIZ, "src", "generator", "config.yaml"))
    ap.add_argument("--out", default=os.path.join(RAIZ, "results", "tables", "revisao"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)
    cod = {c: i for i, c in enumerate(CLASSES)}
    s = pd.read_csv(a.synthetic)
    m = clone(modelos(42)["RandomForest"]).fit(s[FEATURES], s["risk_level"].map(cod))
    por_classe, regras = [], []
    for mes, cam in [("june", a.june), ("july", a.july)]:
        r = pd.read_csv(cam)
        y = compute_risk(r, cfg)[1].map(cod).to_numpy()
        p = m.predict(r[FEATURES])
        pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
        for i, c in enumerate(CLASSES):
            por_classe.append({"month": mes, "class": c, "precision": pr[i], "recall": rc[i], "f1": f1[i], "support": sup[i]})
        pts = rule_points(r, cfg) > 0
        err = (y == 1) & (p == 0)
        sem_gpu = r[GPU_COLS].isna().any(axis=1).to_numpy()
        linha = {"month": mes, "moderate_to_low_errors": int(err.sum()),
                 "errors_without_gpu_metrics_pct": 100 * sem_gpu[err].mean(),
                 "rule_rate_all_pct": None}
        for c in pts.columns:
            linha[f"{c}_in_errors_pct"] = 100 * pts.loc[err, c].mean()
            linha[f"{c}_rate_all_pct"] = 100 * pts[c].mean()
        linha.pop("rule_rate_all_pct")
        regras.append(linha)
        print(f"\n== {mes}: {err.sum()} moderate previstos como low "
              f"({100 * sem_gpu[err].mean():.1f}% sem métricas de GPU) ==")
        print("Regra   % nos erros   % em todos os nó-horas")
        for c in pts.columns:
            print(f"{c:22s} {100 * pts.loc[err, c].mean():6.1f}   {100 * pts[c].mean():6.2f}")
    t1 = pd.DataFrame(por_classe).round(4)
    t1.to_csv(os.path.join(a.out, "per_class_metrics.csv"), index=False)
    pd.DataFrame(regras).round(3).to_csv(os.path.join(a.out, "errors_by_rule.csv"), index=False)
    print("\n== Por classe ==\n" + t1.to_string(index=False))


if __name__ == "__main__":
    main()
