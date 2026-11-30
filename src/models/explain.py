"""Explicabilidade do modelo treinado no sintético e aplicado ao M100 real.

Calcula, para o Random Forest:
1. MDI (importância por impureza), no modelo treinado no sintético.
2. Importância por permutação (queda de macro-F1), no sintético (20% separado) e no real.
3. Ablação por grupo de sensores: retreina sem cada grupo e mede o macro-F1 no sintético e no real.
4. SHAP (TreeExplainer) para a classe `high`, numa amostra do real.

Uso (na raiz do projeto):
    python src/models/explain.py
    python src/models/explain.py --real-sample 50000 --shap-sample 500

Saídas: results/tables/importance.csv, ablation_groups.csv e results/figures/*.png (300 dpi, para o artigo).
"""
import argparse
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(RAIZ, "src", "generator"))
from risk_index import compute_risk  # noqa: E402
from train_eval import CLASSES, FEATURES, modelos  # noqa: E402

GRUPOS = {
    "Node power (IPMI)": ["node_power_w", "node_power_max_w"],
    "GPU telemetry": ["gpu_power_w", "gpu_power_ratio", "gpu_util_pct", "gpu_util_max_pct",
                      "gpu_mem_used_pct", "gpu_power_limit_w", "gpu_temp_c"],
    "Cooling & environment": ["ambient_temp_c", "outside_temp_c", "crac_compressor_pct", "fan_speed"],
    "CPU": ["cpu_util_pct", "load_one"],
    "Scheduler (jobs)": ["node_allocated", "gpus_allocated", "n_jobs", "job_failed", "failed_job_runtime_h"],
}
AZUL, LARANJA = "#257de0", "#f47230"  # paleta categórica (slots 1 e 2)


def amostra_estratificada(y, n, seed):
    """Amostra do real mantendo todos os `high` (classe rara) e o resto proporcional."""
    rng = np.random.default_rng(seed)
    idx_high = np.flatnonzero(y == 2)
    resto = np.flatnonzero(y != 2)
    n_resto = max(n - len(idx_high), 0)
    return np.sort(np.concatenate([idx_high, rng.choice(resto, min(n_resto, len(resto)), replace=False)]))


def mdi(pipe):
    """MDI do RF dentro do pipeline, somando as colunas indicadoras de faltante ao atributo de origem."""
    nomes = pipe[:-1].get_feature_names_out(FEATURES)
    imp = pd.Series(pipe[-1].feature_importances_, index=nomes)
    base = imp.index.str.replace("missingindicator_", "", regex=False)
    return imp.groupby(base).sum().reindex(FEATURES).fillna(0)


def f1m(y, p):
    return f1_score(y, p, average="macro")


def grafico_importancia(tab, caminho):
    t = tab.sort_values("perm_real_mean")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(3.5, 4.2))  # largura de uma coluna IEEE
    ax.barh(y + 0.2, t["perm_synth_mean"], height=0.38, color=AZUL, label="Synthetic (held-out)")
    ax.barh(y - 0.2, t["perm_real_mean"], height=0.38, color=LARANJA, label="Real M100")
    ax.set_yticks(y, t.index, fontsize=6.5)
    ax.set_xlabel("Drop in macro-F1 when permuted", fontsize=7)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(caminho, dpi=300)
    plt.close(fig)


def grafico_ablacao(tab, caminho):
    t = tab[tab.group != "(none)"].sort_values("delta_real")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    ax.barh(y + 0.2, t["delta_synth"], height=0.38, color=AZUL, label="Synthetic (CV)")
    ax.barh(y - 0.2, t["delta_real"], height=0.38, color=LARANJA, label="Real M100")
    ax.set_yticks(y, t["group"], fontsize=6.5)
    ax.axvline(0, color="#9c9c9c", linewidth=0.6)
    ax.set_xlabel("Change in macro-F1 when the group is removed", fontsize=7)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(caminho, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default=os.path.join(RAIZ, "data", "synthetic", "synthetic_v2.csv"))
    ap.add_argument("--real", default=os.path.join(RAIZ, "data", "interim", "m100_22-06_node_hour.csv"))
    ap.add_argument("--config", default=os.path.join(RAIZ, "src", "generator", "config.yaml"))
    ap.add_argument("--tables", default=os.path.join(RAIZ, "results", "tables"))
    ap.add_argument("--figures", default=os.path.join(RAIZ, "results", "figures"))
    ap.add_argument("--real-sample", type=int, default=50000, help="nó-horas do real para permutação/SHAP")
    ap.add_argument("--shap-sample", type=int, default=500)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.tables, exist_ok=True)
    os.makedirs(a.figures, exist_ok=True)
    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)

    cod = {c: i for i, c in enumerate(CLASSES)}
    s = pd.read_csv(a.synthetic)
    r = pd.read_csv(a.real)
    r["risk_score"], r["risk_level"] = compute_risk(r, cfg)
    Xs, ys = s[FEATURES], s["risk_level"].map(cod).to_numpy()
    yr_all = r["risk_level"].map(cod).to_numpy()
    idx = amostra_estratificada(yr_all, a.real_sample, a.seed)
    Xr, yr = r[FEATURES].iloc[idx].reset_index(drop=True), yr_all[idx]
    print(f"Real: amostra de {len(idx)} nó-horas (todos os {int((yr == 2).sum())} high incluídos)")

    rf = modelos(a.seed)["RandomForest"]

    # 1 + 2: MDI e permutação
    t0 = time.time()
    Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=0.2, stratify=ys, random_state=a.seed)
    m_hold = clone(rf).fit(Xtr, ytr)
    m_full = clone(rf).fit(Xs, ys)
    ps = permutation_importance(m_hold, Xte, yte, scoring="f1_macro", n_repeats=a.repeats,
                                random_state=a.seed, n_jobs=1)
    pr = permutation_importance(m_full, Xr, yr, scoring="f1_macro", n_repeats=a.repeats,
                                random_state=a.seed, n_jobs=1)
    imp = pd.DataFrame({"mdi": mdi(m_full),
                        "perm_synth_mean": ps.importances_mean, "perm_synth_std": ps.importances_std,
                        "perm_real_mean": pr.importances_mean, "perm_real_std": pr.importances_std},
                       index=FEATURES)
    imp["rank_mdi"] = imp["mdi"].rank(ascending=False).astype(int)
    imp["rank_perm_synth"] = imp["perm_synth_mean"].rank(ascending=False).astype(int)
    imp["rank_perm_real"] = imp["perm_real_mean"].rank(ascending=False).astype(int)
    imp = imp.sort_values("perm_real_mean", ascending=False).round(4)
    imp.to_csv(os.path.join(a.tables, "importance.csv"), index_label="feature")
    rho = imp[["perm_synth_mean", "perm_real_mean"]].corr(method="spearman").iloc[0, 1]
    print(f"\n== Importância (RF) ==  ({time.time() - t0:.0f}s)")
    print(imp[["mdi", "perm_synth_mean", "perm_real_mean", "rank_mdi", "rank_perm_synth",
               "rank_perm_real"]].to_string())
    print(f"Spearman entre permutação no sintético e no real: {rho:.3f}")
    grafico_importancia(imp, os.path.join(a.figures, "permutation_importance.png"))

    # 3: ablação por grupo
    t0 = time.time()
    linhas = []
    for grupo, cols in [("(none)", [])] + list(GRUPOS.items()):
        feats = [f for f in FEATURES if f not in cols]
        m_h = clone(rf).fit(Xtr[feats], ytr)
        f_s = f1m(yte, m_h.predict(Xte[feats]))
        m_f = clone(rf).fit(Xs[feats], ys)
        f_r = f1m(yr_all, m_f.predict(r[feats]))
        linhas.append({"group": grupo, "n_removed": len(cols), "macro_f1_synth": f_s, "macro_f1_real": f_r})
        print(f"  sem {grupo:24s} sintético {f_s:.3f} | real {f_r:.3f}")
    ab = pd.DataFrame(linhas)
    ab["delta_synth"] = ab["macro_f1_synth"] - ab.loc[0, "macro_f1_synth"]
    ab["delta_real"] = ab["macro_f1_real"] - ab.loc[0, "macro_f1_real"]
    ab = ab.round(4)
    ab.to_csv(os.path.join(a.tables, "ablation_groups.csv"), index=False)
    print(f"\n== Ablação por grupo (real = todos os {len(r)} nó-horas) ==  ({time.time() - t0:.0f}s)")
    print(ab.to_string(index=False))
    grafico_ablacao(ab, os.path.join(a.figures, "ablation_groups.png"))

    # 4: SHAP para a classe high
    try:
        import shap
    except ImportError:
        print("\n(shap não instalado: pip install shap)")
        return
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    sub = rng.choice(len(Xr), min(a.shap_sample, len(Xr)), replace=False)
    Xi = pd.DataFrame(m_full[:-1].transform(Xr.iloc[sub]), columns=m_full[:-1].get_feature_names_out(FEATURES))
    sv = shap.TreeExplainer(m_full[-1]).shap_values(Xi, check_additivity=False)
    sv_high = sv[:, :, 2] if np.ndim(sv) == 3 else sv[2]
    keep = [i for i, c in enumerate(Xi.columns) if not c.startswith("missingindicator_")]
    Xp, svp = Xi.iloc[:, keep], sv_high[:, keep]
    shap_mean = pd.Series(np.abs(svp).mean(axis=0), index=Xp.columns).sort_values(ascending=False).round(4)
    shap_mean.to_csv(os.path.join(a.tables, "shap_high_mean_abs.csv"), header=["mean_abs_shap_high"])
    print(f"\n== SHAP (classe high, {len(sub)} nó-horas do real) ==  ({time.time() - t0:.0f}s)")
    print(shap_mean.head(10).to_string())
    plt.figure()
    shap.summary_plot(svp, Xp, max_display=12, show=False, plot_size=(3.5, 3.6))
    fig = plt.gcf()
    fig.axes[0].tick_params(labelsize=6.5)
    fig.axes[0].set_xlabel("SHAP value for class high (real M100)", fontsize=7)
    if len(fig.axes) > 1:  # barra de cores
        fig.axes[1].tick_params(labelsize=6.5)
        fig.axes[1].set_ylabel("Feature value", fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(a.figures, "shap_high_real.png"), dpi=300)
    plt.close()
    print(f"\nTabelas em {a.tables} | figuras em {a.figures}")


if __name__ == "__main__":
    main()
