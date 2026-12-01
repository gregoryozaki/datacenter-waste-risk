"""Extras do artigo: teto com treino no real, gêmeo digital (mapa nó × hora) e cenário "e se".

1. Teto: Random Forest treinado no próprio M100 (separando os nós em treino/teste), comparado com o
   mesmo RF treinado só no sintético, avaliados nos mesmos nós de teste.
2. Gêmeo digital: o RF treinado no sintético classifica todos os nó-horas do mês; gera um mapa de calor
   nó × hora e a fração da frota em risco por hora.
3. "E se": energia que seria economizada nos nó-horas que o modelo marca como moderate/high
   (power cap das GPUs ociosas no nível de repouso e nós sem job de volta à linha de base ociosa),
   em kWh, tCO2 e euros (fatores de emissão e preço são parâmetros, valores ilustrativos).

Uso (na raiz do projeto):
    python src/models/extras.py
    python src/models/extras.py --carbon-kg-kwh 0.30 --price-eur-kwh 0.20
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, f1_score  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(RAIZ, "src", "generator"))
from risk_index import compute_risk  # noqa: E402
from train_eval import CLASSES, FEATURES, modelos  # noqa: E402

CORES = ["#e9e9e9", "#f2a600", "#b3261e"]  # low, moderate, high


def estilo(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default=os.path.join(RAIZ, "data", "synthetic", "synthetic_v2.csv"))
    ap.add_argument("--real", default=os.path.join(RAIZ, "data", "interim", "m100_22-06_node_hour.csv"))
    ap.add_argument("--config", default=os.path.join(RAIZ, "src", "generator", "config.yaml"))
    ap.add_argument("--tables", default=os.path.join(RAIZ, "results", "tables"))
    ap.add_argument("--figures", default=os.path.join(RAIZ, "results", "figures"))
    ap.add_argument("--real-train-size", type=int, default=100000, help="nó-horas reais usados no treino do teto")
    ap.add_argument("--gpu-idle-w", type=float, default=41.0, help="potência de repouso de uma V100 no M100")
    ap.add_argument("--node-idle-w", type=float, default=421.0, help="mediana da potência de nó ocioso no M100")
    ap.add_argument("--carbon-kg-kwh", type=float, default=0.30, help="fator de emissão (ilustrativo)")
    ap.add_argument("--price-eur-kwh", type=float, default=0.20, help="preço da energia (ilustrativo)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.tables, exist_ok=True)
    os.makedirs(a.figures, exist_ok=True)
    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)

    cod = {c: i for i, c in enumerate(CLASSES)}
    s = pd.read_csv(a.synthetic)
    r = pd.read_csv(a.real, parse_dates=["hour"])
    r["risk_score"], r["risk_level"] = compute_risk(r, cfg)
    yr = r["risk_level"].map(cod).to_numpy()
    rf = modelos(a.seed)["RandomForest"]

    # 1. Teto: treino no real, separando por nó
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=a.seed).split(r, yr, r["node"]))
    rng = np.random.default_rng(a.seed)
    tr_s = rng.choice(tr, min(a.real_train_size, len(tr)), replace=False)
    m_real = clone(rf).fit(r[FEATURES].iloc[tr_s], yr[tr_s])
    m_syn = clone(rf).fit(s[FEATURES], s["risk_level"].map(cod))
    linhas = []
    for nome, m, n_tr in [("Trained on real M100 (upper bound)", m_real, len(tr_s)),
                          ("Trained on synthetic only", m_syn, len(s))]:
        p = m.predict(r[FEATURES].iloc[te])
        linhas.append({"model": nome, "n_train": n_tr, "n_test": len(te),
                       "test_nodes": r["node"].iloc[te].nunique(),
                       "macro_f1": f1_score(yr[te], p, average="macro"),
                       "balanced_acc": balanced_accuracy_score(yr[te], p),
                       "f1_high": f1_score(yr[te], p, labels=[2], average="macro", zero_division=0)})
    teto = pd.DataFrame(linhas).round(4)
    teto.to_csv(os.path.join(a.tables, "upper_bound_real.csv"), index=False)
    print("== Teto: treino no real vs. treino no sintético (mesmos nós de teste) ==")
    print(teto.to_string(index=False))

    # 2. Gêmeo digital: risco previsto pelo modelo sintético em todos os nó-horas
    r["pred"] = m_syn.predict(r[FEATURES])
    grade = r.pivot_table(index="node", columns="hour", values="pred", aggfunc="max")
    ordem = (grade >= 1).sum(axis=1).sort_values(ascending=False).index
    grade = grade.loc[ordem]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.imshow(grade.to_numpy(), aspect="auto", interpolation="nearest", cmap=ListedColormap(CORES),
              vmin=0, vmax=2)
    dias = pd.DatetimeIndex(grade.columns)
    marcas = [i for i, h in enumerate(dias) if h.hour == 0 and h.day in (1, 8, 15, 22, 29)]
    ax.set_xticks(marcas, [str(dias[i].day) for i in marcas])
    ys = list(range(0, len(grade), 200)) + [len(grade) - 1]
    ax.set_yticks(ys, [str(v + 1) for v in ys])
    ax.set_ylabel("Node (sorted by risky hours)", fontsize=8)
    ax.set_xlabel("Day (June 2022)", fontsize=8)
    estilo(ax)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in CORES], labels=CLASSES,
              fontsize=8, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(os.path.join(a.figures, "digital_twin_heatmap.png"), dpi=300)
    plt.close(fig)

    frota = r.groupby("hour")["pred"].agg(moderate=lambda x: (x == 1).mean(), high=lambda x: (x == 2).mean())
    frota.to_csv(os.path.join(a.tables, "fleet_risk_by_hour.csv"))
    print(f"\n== Gêmeo digital ==\nMapa: {grade.shape[0]} nós x {grade.shape[1]} horas")
    print(f"Fração da frota em risco por hora (moderate+high): mediana "
          f"{(frota.sum(axis=1)).median():.3f}, p95 {(frota.sum(axis=1)).quantile(0.95):.3f}")
    print(f"Nós com pelo menos 1 hora 'high' prevista: {(grade == 2).any(axis=1).sum()} de {len(grade)}")
    print(f"10% dos nós concentram {(grade >= 1).sum(axis=1).iloc[:len(grade) // 10].sum() / max((grade >= 1).sum().sum(), 1):.1%} "
          f"das horas em risco")

    # 3. "E se": economia nos nó-horas marcados pelo modelo
    risco = r["pred"] >= 1
    gpu_ocioso = risco & (r["gpus_allocated"] > 0) & (r["gpu_util_max_pct"] < cfg["risk"]["gpu_idle_util_pct"])
    ganho_gpu = np.where(gpu_ocioso, 4 * (r["gpu_power_w"] - a.gpu_idle_w).clip(lower=0), 0)
    ganho_gpu = np.nan_to_num(ganho_gpu) / 1000  # kWh por nó-hora
    no_ocioso = risco & (r["node_allocated"] == 0)
    ganho_no = np.where(no_ocioso, (r["node_power_w"] - a.node_idle_w).clip(lower=0), 0) / 1000
    total = r["energy_kwh"].sum()
    cen = pd.DataFrame([
        {"action": "Cap idle reserved GPUs to idle power", "node_hours": int(gpu_ocioso.sum()),
         "kwh": ganho_gpu.sum()},
        {"action": "Return unallocated nodes to idle baseline", "node_hours": int(no_ocioso.sum()),
         "kwh": ganho_no.sum()},
    ])
    cen.loc[len(cen)] = {"action": "Total", "node_hours": int((gpu_ocioso | no_ocioso).sum()),
                         "kwh": cen["kwh"].sum()}
    cen["share_of_month_pct"] = 100 * cen["kwh"] / total
    cen["tco2"] = cen["kwh"] * a.carbon_kg_kwh / 1000
    cen["eur"] = cen["kwh"] * a.price_eur_kwh
    cen = cen.round(2)
    cen.to_csv(os.path.join(a.tables, "what_if_savings.csv"), index=False)
    print(f"\n== E se (energia do mês: {total / 1000:.1f} MWh; {a.carbon_kg_kwh} kgCO2/kWh; "
          f"{a.price_eur_kwh} EUR/kWh) ==")
    print(cen.to_string(index=False))
    print(f"\nTabelas em {a.tables} | figuras em {a.figures}")


if __name__ == "__main__":
    main()
