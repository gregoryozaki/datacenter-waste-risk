"""Segunda rodada da revisão: cinco análises curtas pedidas pelos revisores.

1. Modelo operacional: RF treinado sem os atributos que só existem depois que o job termina
   (job_failed, failed_job_runtime_h). Avaliado contra o rótulo completo e contra o rótulo
   operacional (regras sem R3, que depende do fim do job).
2. Corte da classe high: score >= 3, 4 (padrão) e 5. Regera o sintético, rerrotula o real, retreina.
3. Calibração da probabilidade de high no real: PR-AUC, Brier e ECE (10 faixas), crua e corrigida
   pela diferença de prevalência entre sintético e real (fórmula de Saerens et al., 2002).
4. RF vs. XGBoost pareado: bootstrap por nó da diferença de macro-F1 (mesmos nós sorteados).
5. "E se" com sensibilidade: potência ociosa da V100 em 41, 50 e 60 W.

Uso (na raiz do projeto):
    python src/models/revisao2.py
    python src/models/revisao2.py --real data/interim/m100_22-07_node_hour.csv --out results/tables/22-07/revisao
"""
import argparse
import copy
import os
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(RAIZ, "src", "generator"))
from bootstrap_ci import de_confusao  # noqa: E402
from generate import generate  # noqa: E402
from risk_index import compute_risk, rule_points  # noqa: E402
from train_eval import CLASSES, FEATURES, modelos  # noqa: E402

POS_FALHA = ["job_failed", "failed_job_runtime_h"]


def ece(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.sum() * abs(y[m].mean() - p[m].mean())
    return tot / len(y)


def corrige_prior(P, pi_s, pi_r):
    w = P * (pi_r / pi_s)
    return w / w.sum(axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default=os.path.join(RAIZ, "data", "synthetic", "synthetic_v2.csv"))
    ap.add_argument("--real", default=os.path.join(RAIZ, "data", "interim", "m100_22-06_node_hour.csv"))
    ap.add_argument("--config", default=os.path.join(RAIZ, "src", "generator", "config.yaml"))
    ap.add_argument("--out", default=os.path.join(RAIZ, "results", "tables", "revisao"))
    ap.add_argument("--n-boot", type=int, default=1000)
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
    y = compute_risk(r, cfg)[1].map(cod).to_numpy()
    ms = modelos(a.seed)
    rf = clone(ms["RandomForest"]).fit(s[FEATURES], ys)
    p_rf = rf.predict(r[FEATURES])

    # 1. modelo operacional
    feats_op = [f for f in FEATURES if f not in POS_FALHA]
    r_sem = r.copy(); r_sem[POS_FALHA] = 0
    s_sem = s.copy(); s_sem[POS_FALHA] = 0
    pts_r = rule_points(r_sem, cfg).sum(axis=1)
    pts_s = rule_points(s_sem, cfg).sum(axis=1)
    rk = cfg["risk"]

    def nivel(sc):
        return np.select([sc >= rk["high_min"], sc >= rk["moderate_min"]], [2, 1], 0)

    y_op, ys_op = nivel(pts_r.to_numpy()), nivel(pts_s.to_numpy())
    rf_op = clone(ms["RandomForest"]).fit(s[feats_op], ys)
    rf_op2 = clone(ms["RandomForest"]).fit(s[feats_op], ys_op)
    op = pd.DataFrame([
        {"model": "RF, all 20 attributes", "label": "full rules", "macro_f1": f1_score(y, p_rf, average="macro")},
        {"model": "RF without post-failure attributes", "label": "full rules",
         "macro_f1": f1_score(y, rf_op.predict(r[feats_op]), average="macro")},
        {"model": "RF without post-failure attributes", "label": "rules without R3 (operational)",
         "macro_f1": f1_score(y_op, rf_op2.predict(r[feats_op]), average="macro")},
        {"model": "Rules without R3", "label": "full rules", "macro_f1": f1_score(y, y_op, average="macro")},
    ]).round(4)
    op.to_csv(os.path.join(a.out, "operational_model.csv"), index=False)
    print("== 1. Modelo operacional ==\n" + op.to_string(index=False))
    print(f"   real com R3 > 0: {100 * (rule_points(r, cfg)['R3_failed_job'] > 0).mean():.2f}% dos nó-horas"
          if "R3_failed_job" in rule_points(r.head(1), cfg).columns else "")

    # 2. corte da classe high
    lin = []
    for hm in [3, 4, 5]:
        c = copy.deepcopy(cfg); c["risk"]["high_min"] = hm
        sg = generate(c, c["n"], c["seed"])
        yr = compute_risk(r, c)[1].map(cod).to_numpy()
        m = clone(ms["RandomForest"]).fit(sg[FEATURES], sg["risk_level"].map(cod))
        p = m.predict(r[FEATURES])
        lin.append({"high_min": hm, "real_high_pct": 100 * (yr == 2).mean(),
                    "synthetic_high_pct": 100 * (sg["risk_level"] == "high").mean(),
                    "macro_f1": f1_score(yr, p, average="macro"),
                    "f1_high": f1_score(yr, p, labels=[2], average="macro", zero_division=0)})
    cut = pd.DataFrame(lin).round(4)
    cut.to_csv(os.path.join(a.out, "high_cutoff.csv"), index=False)
    print("\n== 2. Corte da classe high ==\n" + cut.to_string(index=False))

    # 3. calibração da classe high
    P = rf.predict_proba(r[FEATURES])
    pi_s = np.bincount(ys, minlength=3) / len(ys)
    pi_r = np.bincount(y, minlength=3) / len(y)  # na prática estimada; aqui é a prevalência rotulada
    Pc = corrige_prior(P, pi_s, pi_r)
    yh = (y == 2).astype(int)
    cal = pd.DataFrame([{"probabilities": nome, "pr_auc_high": average_precision_score(yh, q[:, 2]),
                         "brier_high": np.mean((q[:, 2] - yh) ** 2), "ece_high": ece(yh, q[:, 2]),
                         "mean_p_high": q[:, 2].mean(), "real_high_rate": yh.mean()}
                        for nome, q in [("raw", P), ("prior-corrected", Pc)]]).round(4)
    cal.to_csv(os.path.join(a.out, "calibration_high.csv"), index=False)
    print("\n== 3. Calibração (classe high) ==\n" + cal.to_string(index=False))

    # 4. RF vs XGBoost pareado
    if "XGBoost" in ms:
        xg = clone(ms["XGBoost"]).fit(s[FEATURES], ys)
        p_xg = np.asarray(xg.predict(r[FEATURES])).astype(int)
        nos, idx = np.unique(r["node"].to_numpy(), return_inverse=True)
        cms = []
        for p in (p_rf, p_xg):
            cm = np.zeros((len(nos), 3, 3), dtype=np.int64)
            np.add.at(cm, (idx, y, np.asarray(p).astype(int)), 1)
            cms.append(cm)
        dif = np.empty((a.n_boot, 2))
        for b in range(a.n_boot):
            w = np.bincount(rng.integers(0, len(nos), len(nos)), minlength=len(nos))
            m1, m2 = (de_confusao(np.tensordot(w, cm, axes=1)) for cm in cms)
            dif[b] = [m1[0] - m2[0], m1[2] - m2[2]]
        pt = [de_confusao(cms[0].sum(0))[k] - de_confusao(cms[1].sum(0))[k] for k in (0, 2)]
        lo, hi = np.percentile(dif, [2.5, 97.5], axis=0)
        par = pd.DataFrame([{"metric": "macro_f1", "rf_minus_xgb": pt[0], "ci_low": lo[0], "ci_high": hi[0],
                             "p_rf_not_better": (dif[:, 0] <= 0).mean()},
                            {"metric": "f1_high", "rf_minus_xgb": pt[1], "ci_low": lo[1], "ci_high": hi[1],
                             "p_rf_not_better": (dif[:, 1] <= 0).mean()}]).round(4)
        par.to_csv(os.path.join(a.out, "rf_vs_xgb_paired.csv"), index=False)
        print("\n== 4. RF - XGBoost (bootstrap pareado por nó) ==\n" + par.to_string(index=False))

    # 5. e se: sensibilidade à potência ociosa
    risco = p_rf >= 1
    gpu_ocioso = risco & (r["gpus_allocated"] > 0) & (r["gpu_util_max_pct"] < rk["gpu_idle_util_pct"])
    ws = []
    for idle in [41.0, 50.0, 60.0]:
        g = np.nan_to_num(np.where(gpu_ocioso, 4 * (r["gpu_power_w"] - idle).clip(lower=0), 0)) / 1000
        ws.append({"gpu_idle_w": idle, "node_hours": int(gpu_ocioso.sum()), "kwh": g.sum(),
                   "pct_node_energy": 100 * g.sum() / r["energy_kwh"].sum()})
    wi = pd.DataFrame(ws).round(3)
    wi.to_csv(os.path.join(a.out, "what_if_sensitivity.csv"), index=False)
    print("\n== 5. E se: liberar GPUs ociosas, por potência ociosa ==\n" + wi.to_string(index=False))
    print("   (a energia escala linearmente com a fração de GPUs que de fato podem ser liberadas)")


if __name__ == "__main__":
    main()
