"""Baselines simples, curva de aprendizado com rótulos reais e teto com IC pareado.

1. Baselines treinados no sintético e testados no real (junho e julho): árvore de profundidade 1, 2 e 3,
   e árvore só com 2 variáveis (utilização máxima da GPU e duração do job que falhou), contra o RF.
2. Curva de aprendizado: RF treinado com n rótulos REAIS de junho (80% dos nós), testado nos 20% de
   nós restantes (mesma divisão do teto em extras.py), para ver quantos rótulos reais igualam o sintético.
3. Teto pareado: diferença de macro-F1 (real 100k - sintético) nos mesmos nós de teste, com IC de 95%
   por bootstrap de nós; e o modelo real de junho aplicado a julho.

Uso (na raiz do projeto):
    python src/models/baselines_lc.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(RAIZ, "src", "generator"))
from risk_index import compute_risk  # noqa: E402
from train_eval import CLASSES, FEATURES, modelos  # noqa: E402
from bootstrap_ci import de_confusao  # noqa: E402


def arvore(d, seed):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         DecisionTreeClassifier(max_depth=d, random_state=seed))


def cm_por_no(idx_no, n_nos, y, p):
    cm = np.zeros((n_nos, 3, 3), dtype=np.int64)
    np.add.at(cm, (idx_no, y, np.asarray(p).astype(int)), 1)
    return cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default=os.path.join(RAIZ, "data", "synthetic", "synthetic_v2.csv"))
    ap.add_argument("--june", default=os.path.join(RAIZ, "data", "interim", "m100_22-06_node_hour.csv"))
    ap.add_argument("--july", default=os.path.join(RAIZ, "data", "interim", "m100_22-07_node_hour.csv"))
    ap.add_argument("--config", default=os.path.join(RAIZ, "src", "generator", "config.yaml"))
    ap.add_argument("--out", default=os.path.join(RAIZ, "results", "tables", "revisao"))
    ap.add_argument("--sizes", type=int, nargs="*", default=[100, 300, 1000, 3000, 10000, 30000, 100000])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)
    cod = {c: i for i, c in enumerate(CLASSES)}
    s = pd.read_csv(a.synthetic)
    ys = s["risk_level"].map(cod).to_numpy()
    meses = {}
    for nome, cam in [("june", a.june), ("july", a.july)]:
        r = pd.read_csv(cam)
        meses[nome] = (r, compute_risk(r, cfg)[1].map(cod).to_numpy())
    f1 = lambda y, p: f1_score(y, p, average="macro")  # noqa: E731

    # 1. Baselines
    rf_syn = clone(modelos(a.seed)["RandomForest"]).fit(s[FEATURES], ys)
    base = {"Tree depth 1 (OneR)": (arvore(1, a.seed), FEATURES),
            "Tree depth 2": (arvore(2, a.seed), FEATURES),
            "Tree depth 3": (arvore(3, a.seed), FEATURES),
            "Tree on 2 variables (GPU util max, failed runtime)": (arvore(4, a.seed), ["gpu_util_max_pct", "failed_job_runtime_h"])}
    linhas = []
    for nome, (m, fs) in base.items():
        m.fit(s[fs], ys)
        linhas.append({"model": nome, **{f"macro_f1_{k}": f1(y, m.predict(r[fs])) for k, (r, y) in meses.items()}})
    linhas.append({"model": "Random Forest (all 20 attributes)",
                   **{f"macro_f1_{k}": f1(y, rf_syn.predict(r[FEATURES])) for k, (r, y) in meses.items()}})
    tb = pd.DataFrame(linhas).round(4)
    tb.to_csv(os.path.join(a.out, "baselines.csv"), index=False)
    print("== Baselines treinados no sintético ==\n" + tb.to_string(index=False))

    # 2. Curva de aprendizado com rótulos reais (junho)
    r, y = meses["june"]
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=a.seed).split(r, y, r["node"]))
    p_syn_te = rf_syn.predict(r[FEATURES].iloc[te])
    f1_syn = f1(y[te], p_syn_te)
    lc = []
    m_100k = None
    for n in a.sizes:
        vals = []
        for rep in range(a.reps):
            rng = np.random.default_rng(a.seed + rep)
            idx = rng.choice(tr, min(n, len(tr)), replace=False)
            m = clone(modelos(a.seed + rep)["RandomForest"]).fit(r[FEATURES].iloc[idx], y[idx])
            vals.append(f1(y[te], m.predict(r[FEATURES].iloc[te])))
            if n == max(a.sizes) and rep == 0:
                m_100k = m
        lc.append({"n_real_labels": n, "macro_f1_mean": np.mean(vals), "macro_f1_std": np.std(vals)})
        print(f"  real n={n:6d}: macro-F1 {np.mean(vals):.3f} ± {np.std(vals):.3f}")
    tlc = pd.DataFrame(lc).round(4)
    tlc["synthetic_10k_macro_f1"] = round(f1_syn, 4)
    tlc.to_csv(os.path.join(a.out, "learning_curve_real.csv"), index=False)
    print(f"Sintético (10k) nos mesmos nós de teste: {f1_syn:.3f}")

    # 3. Teto pareado com IC por bootstrap de nós
    nos, idx_no = np.unique(r["node"].iloc[te].to_numpy(), return_inverse=True)
    p_real_te = m_100k.predict(r[FEATURES].iloc[te])
    cm_r = cm_por_no(idx_no, len(nos), y[te], p_real_te)
    cm_s = cm_por_no(idx_no, len(nos), y[te], p_syn_te)
    rng = np.random.default_rng(a.seed)
    dif, razao = [], []
    for _ in range(a.n_boot):
        w = np.bincount(rng.integers(0, len(nos), len(nos)), minlength=len(nos))
        fr = de_confusao(np.tensordot(w, cm_r, axes=1))[0]
        fs = de_confusao(np.tensordot(w, cm_s, axes=1))[0]
        dif.append(fr - fs)
        razao.append(fs / fr)
    fr0, fs0 = de_confusao(cm_r.sum(0))[0], de_confusao(cm_s.sum(0))[0]
    r7, y7 = meses["july"]
    teto = pd.DataFrame([{
        "test_nodes": len(nos), "macro_f1_real_trained": fr0, "macro_f1_synthetic": fs0,
        "difference": fr0 - fs0, "difference_ci_low": np.percentile(dif, 2.5),
        "difference_ci_high": np.percentile(dif, 97.5), "ratio": fs0 / fr0,
        "ratio_ci_low": np.percentile(razao, 2.5), "ratio_ci_high": np.percentile(razao, 97.5),
        "real_june_model_on_july": f1(y7, m_100k.predict(r7[FEATURES])),
        "synthetic_model_on_july": f1(y7, rf_syn.predict(r7[FEATURES]))}]).round(4)
    teto.to_csv(os.path.join(a.out, "upper_bound_paired.csv"), index=False)
    print("\n== Teto pareado ==\n" + teto.T.to_string(header=False))


if __name__ == "__main__":
    main()
