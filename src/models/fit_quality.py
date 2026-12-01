"""Qualidade do ajuste das relações empíricas do gerador (seção physics do config.yaml).

Para cada relação: ajusta por mínimos quadrados em junho (mês de calibração) e reporta n, coeficientes,
R², MAE e RMSE em junho; depois aplica os MESMOS coeficientes em julho (fora da amostra).

Uso (na raiz do projeto):
    python src/models/fit_quality.py
"""
import argparse
import os

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REL = [  # nome, alvo, preditores, filtro opcional
    ("GPU power ~ GPU utilization", "gpu_power_w", ["gpu_util_pct"], None),
    ("Node power ~ GPU power + CPU utilization", "node_power_w", ["gpu_power_w", "cpu_util_pct"], None),
    ("GPU temperature ~ ambient + GPU power", "gpu_temp_c", ["ambient_temp_c", "gpu_power_w"], None),
    ("CRAC compressor ~ outside temperature", "crac_compressor_pct", ["outside_temp_c"], None),
    ("Load ~ CPU utilization", "load_one", ["cpu_util_pct"], None),
    ("Fan speed (node power < 1 kW) ~ constant", "fan_speed", [], ("node_power_w", 1000)),
]


def prep(df, alvo, xs, filtro):
    d = df[[alvo] + xs + ([filtro[0]] if filtro and filtro[0] not in xs + [alvo] else [])].dropna()
    if filtro:
        d = d[d[filtro[0]] < filtro[1]]
    X = np.column_stack([np.ones(len(d))] + [d[x].to_numpy() for x in xs])
    return X, d[alvo].to_numpy()


def metr(y, p):
    res = y - p
    return {"r2": 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum() if len(xs_global) else np.nan,
            "mae": np.abs(res).mean(), "rmse": np.sqrt((res ** 2).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default=os.path.join(RAIZ, "data", "interim", "m100_22-06_node_hour.csv"))
    ap.add_argument("--test", default=os.path.join(RAIZ, "data", "interim", "m100_22-07_node_hour.csv"))
    ap.add_argument("--out", default=os.path.join(RAIZ, "results", "tables", "revisao"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cal, tes = pd.read_csv(a.calib), pd.read_csv(a.test)
    linhas = []
    global xs_global
    for nome, alvo, xs, filtro in REL:
        xs_global = xs
        Xc, yc = prep(cal, alvo, xs, filtro)
        beta, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
        Xt, yt = prep(tes, alvo, xs, filtro)
        mc, mt = metr(yc, Xc @ beta), metr(yt, Xt @ beta)
        linhas.append({"relation": nome, "n_june": len(yc), "coefficients": " ".join(f"{b:.3f}" for b in beta),
                       "r2_june": mc["r2"], "mae_june": mc["mae"], "rmse_june": mc["rmse"],
                       "n_july": len(yt), "r2_july": mt["r2"], "mae_july": mt["mae"], "rmse_july": mt["rmse"],
                       "sd_target_june": yc.std()})
    t = pd.DataFrame(linhas)
    num = t.select_dtypes("float").columns
    t[num] = t[num].round(3)
    t.to_csv(os.path.join(a.out, "fit_quality.csv"), index=False)
    pd.set_option("display.width", 200)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
