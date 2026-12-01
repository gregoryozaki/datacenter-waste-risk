"""Treina no sintético e testa no M100 real (sim-to-real).

1. Validação cruzada repetida no sintético (5 folds x 3 repetições) para cada modelo.
2. Treina cada modelo no sintético inteiro e avalia no M100 real (todos os nó-horas
   e só os que têm métricas de GPU).
3. Salva tabelas em results/tables/ e matrizes de confusão.

Uso (na raiz do projeto):
    python src/models/train_eval.py
    python src/models/train_eval.py --synthetic data/synthetic/synthetic_v2.csv --real data/interim/m100_22-06_node_hour.csv

O rótulo do real é recalculado com o config.yaml atual, para usar sempre os mesmos limiares do sintético.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(RAIZ, "src", "generator"))
from risk_index import compute_risk  # noqa: E402

CLASSES = ["low", "moderate", "high"]

# Atributos usados no treino: só o que existe nos dois lados.
# Fora: carbon (100% vazio no real), energy_kwh (= node_power_w / 1000), ctrl_* (só no sintético),
# scenario/risk_score/risk_level (vazamento).
FEATURES = [
    "node_power_w", "node_power_max_w", "gpu_power_w", "gpu_power_ratio", "gpu_util_pct",
    "gpu_util_max_pct", "gpu_mem_used_pct", "gpu_power_limit_w", "gpu_temp_c", "ambient_temp_c",
    "outside_temp_c", "crac_compressor_pct", "fan_speed", "cpu_util_pct", "load_one",
    "node_allocated", "gpus_allocated", "n_jobs", "job_failed", "failed_job_runtime_h",
]
GPU_COLS = ["gpu_power_w", "gpu_util_pct", "gpu_util_max_pct", "gpu_temp_c"]


def modelos(seed):
    m = {
        "DecisionTree": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                      DecisionTreeClassifier(max_depth=8, random_state=seed)),
        "LogisticRegression": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                            StandardScaler(), LogisticRegression(max_iter=2000)),
        "RandomForest": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                      RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=seed),
    }
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                     tree_method="hist", random_state=seed, n_jobs=-1)
    except ImportError:
        print("(xgboost não instalado: pulando)")
    return m


def metricas(y, p):
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
            "balanced_acc": balanced_accuracy_score(y, p),
            **{f"recall_{c}": r for c, r in zip(CLASSES, np.diag(confusion_matrix(y, p, labels=[0, 1, 2]))
                                                / np.maximum(np.bincount(y, minlength=3), 1))},
            "f1_high": f1_score(y, p, labels=[2], average="macro", zero_division=0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default=os.path.join(RAIZ, "data", "synthetic", "synthetic_v2.csv"))
    ap.add_argument("--real", default=os.path.join(RAIZ, "data", "interim", "m100_22-06_node_hour.csv"))
    ap.add_argument("--config", default=os.path.join(RAIZ, "src", "generator", "config.yaml"))
    ap.add_argument("--out", default=os.path.join(RAIZ, "results", "tables"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models", nargs="*", help="só estes modelos (padrão: todos)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)

    s = pd.read_csv(a.synthetic)
    r = pd.read_csv(a.real)
    r["risk_score"], r["risk_level"] = compute_risk(r, cfg)  # mesmos limiares do sintético
    cod = {c: i for i, c in enumerate(CLASSES)}
    Xs, ys = s[FEATURES], s["risk_level"].map(cod).to_numpy()
    Xr, yr = r[FEATURES], r["risk_level"].map(cod).to_numpy()
    com_gpu = r[GPU_COLS].notna().all(axis=1).to_numpy()
    print(f"Sintético: {len(s)} linhas | Real: {len(r)} nó-horas ({com_gpu.mean():.1%} com métricas de GPU)")
    print("Classes sintético:", np.round(np.bincount(ys, minlength=3) / len(ys), 3))
    print("Classes real:     ", np.round(np.bincount(yr, minlength=3) / len(yr), 3))

    ms = modelos(a.seed)
    if a.models:
        ms = {k: v for k, v in ms.items() if k in a.models}

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=a.seed)
    linhas_cv, linhas_real, cms = [], [], {}
    for nome, mod in ms.items():
        t0 = time.time()
        res = cross_validate(mod, Xs, ys, cv=cv, n_jobs=1,
                             scoring={"accuracy": "accuracy", "macro_f1": "f1_macro",
                                      "balanced_acc": "balanced_accuracy"})
        linhas_cv.append({"model": nome,
                          **{f"{k}_mean": res[f"test_{k}"].mean() for k in ["accuracy", "macro_f1", "balanced_acc"]},
                          **{f"{k}_std": res[f"test_{k}"].std() for k in ["accuracy", "macro_f1", "balanced_acc"]}})

        mod.fit(Xs, ys)
        p = mod.predict(Xr)
        for subset, mask in [("all", np.ones(len(yr), bool)), ("with_gpu_metrics", com_gpu)]:
            linhas_real.append({"model": nome, "subset": subset, "n": int(mask.sum()),
                                **metricas(yr[mask], p[mask])})
        cms[nome] = confusion_matrix(yr, p, labels=[0, 1, 2]).tolist()
        cv_f1 = linhas_cv[-1]["macro_f1_mean"]
        real_f1 = linhas_real[-2]["macro_f1"]
        print(f"{nome:22s} CV macro-F1 {cv_f1:.3f} | real macro-F1 {real_f1:.3f} "
              f"| queda {cv_f1 - real_f1:+.3f}  ({time.time() - t0:.0f}s)")

    tcv = pd.DataFrame(linhas_cv).round(4)
    treal = pd.DataFrame(linhas_real).round(4)
    tcv.to_csv(os.path.join(a.out, "cv_synthetic.csv"), index=False)
    treal.to_csv(os.path.join(a.out, "transfer_real.csv"), index=False)
    with open(os.path.join(a.out, "confusion_real.json"), "w") as fh:
        json.dump({"labels": CLASSES, "rows_true_cols_pred": cms}, fh, indent=1)

    print("\n== Validação cruzada no sintético (5x3) ==")
    print(tcv[["model", "accuracy_mean", "accuracy_std", "macro_f1_mean", "macro_f1_std",
               "balanced_acc_mean"]].to_string(index=False))
    print("\n== Treino no sintético, teste no M100 real ==")
    print(treal.to_string(index=False))
    melhor = treal[treal.subset == "all"].sort_values("macro_f1").iloc[-1]["model"]
    print(f"\nMatriz de confusão no real ({melhor}; linhas = verdadeiro, colunas = previsto; {CLASSES}):")
    print(np.array(cms[melhor]))
    print(f"\nRelatório por classe ({melhor}, real):")
    ms[melhor].fit(Xs, ys)
    print(classification_report(yr, ms[melhor].predict(Xr), target_names=CLASSES, digits=3))
    print(f"Tabelas salvas em {a.out}")


if __name__ == "__main__":
    main()
