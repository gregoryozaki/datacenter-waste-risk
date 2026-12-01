"""Intervalos de confiança de 95% no real, com bootstrap por nó.

Treina cada modelo no sintético (como no train_eval.py), prevê todo o mês real e reamostra os NÓS
com reposição (nó-horas do mesmo nó são correlacionados, então reamostrar linhas daria um IC
estreito demais). Para cada reamostra soma as matrizes de confusão dos nós sorteados e calcula
macro-F1, acurácia balanceada e F1 da classe high.

Uso (na raiz do projeto):
    python src/models/bootstrap_ci.py
    python src/models/bootstrap_ci.py --real data/interim/m100_22-07_node_hour.csv --out results/tables/22-07
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import yaml

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(RAIZ, "src", "generator"))
from risk_index import compute_risk  # noqa: E402
from train_eval import CLASSES, FEATURES, modelos  # noqa: E402


def de_confusao(cm):
    """macro-F1, acurácia balanceada e F1 high a partir de uma matriz 3x3 (linhas = verdadeiro)."""
    tp = np.diag(cm).astype(float)
    pred = cm.sum(axis=0)
    true = cm.sum(axis=1)
    prec = np.divide(tp, pred, out=np.zeros(3), where=pred > 0)
    rec = np.divide(tp, true, out=np.zeros(3), where=true > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3), where=(prec + rec) > 0)
    return f1.mean(), rec[true > 0].mean(), f1[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default=os.path.join(RAIZ, "data", "synthetic", "synthetic_v2.csv"))
    ap.add_argument("--real", default=os.path.join(RAIZ, "data", "interim", "m100_22-06_node_hour.csv"))
    ap.add_argument("--config", default=os.path.join(RAIZ, "src", "generator", "config.yaml"))
    ap.add_argument("--out", default=os.path.join(RAIZ, "results", "tables"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--models", nargs="*", help="só estes modelos (padrão: todos)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)
    cod = {c: i for i, c in enumerate(CLASSES)}
    rng = np.random.default_rng(a.seed)

    s = pd.read_csv(a.synthetic)
    r = pd.read_csv(a.real)
    _, lvl = compute_risk(r, cfg)
    yr = lvl.map(cod).to_numpy()
    nos, idx_no = np.unique(r["node"].to_numpy(), return_inverse=True)
    print(f"Real: {len(r)} nó-horas, {len(nos)} nós | {a.n_boot} reamostras por nó")

    ms = modelos(a.seed)
    if a.models:
        ms = {k: v for k, v in ms.items() if k in a.models}
    linhas = []
    for nome, mod in ms.items():
        mod.fit(s[FEATURES], s["risk_level"].map(cod))
        p = np.asarray(mod.predict(r[FEATURES])).astype(int)
        # matriz de confusão de cada nó: (nós, 3, 3)
        cm_no = np.zeros((len(nos), 3, 3), dtype=np.int64)
        np.add.at(cm_no, (idx_no, yr, p), 1)
        pontual = de_confusao(cm_no.sum(axis=0))
        boot = np.empty((a.n_boot, 3))
        for b in range(a.n_boot):
            pesos = np.bincount(rng.integers(0, len(nos), len(nos)), minlength=len(nos))
            boot[b] = de_confusao(np.tensordot(pesos, cm_no, axes=1))
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        linha = {"model": nome}
        for i, m in enumerate(["macro_f1", "balanced_acc", "f1_high"]):
            linha.update({m: pontual[i], f"{m}_ci_low": lo[i], f"{m}_ci_high": hi[i]})
        linhas.append(linha)
        print(f"{nome:22s} macro-F1 {pontual[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] | "
              f"F1 high {pontual[2]:.3f} [{lo[2]:.3f}, {hi[2]:.3f}]")

    t = pd.DataFrame(linhas).round(4)
    t.to_csv(os.path.join(a.out, "bootstrap_ci_real.csv"), index=False)
    print(f"\nTabela em {os.path.join(a.out, 'bootstrap_ci_real.csv')}")


if __name__ == "__main__":
    main()
