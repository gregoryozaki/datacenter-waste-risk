"""Gerador sintético de nó-hora para o risco de desperdício energético (M100, 4x V100).

Método: sorteia um cenário operacional latente por linha, gera os atributos com relações
físicas simples, calcula o rótulo nos valores "verdadeiros" (risk_index.compute_risk) e só
depois aplica ruído de sensor, faltantes e outliers.

Uso (na raiz do projeto):
    python src/generator/generate.py --n 10000 --seed 42 --out data/synthetic/synthetic_v1.csv
"""
import argparse
import hashlib
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from risk_index import compute_risk  # noqa: E402

COLUMNS = [
    "node_power_w", "node_power_max_w", "energy_kwh", "gpu_power_w", "gpu_power_ratio",
    "gpu_util_pct", "gpu_util_max_pct", "gpu_mem_used_pct", "gpu_power_limit_w", "gpu_temp_c",
    "ambient_temp_c", "outside_temp_c", "crac_compressor_pct", "fan_speed", "cpu_util_pct",
    "load_one", "node_allocated", "gpus_allocated", "n_jobs", "job_failed",
    "failed_job_runtime_h", "carbon_intensity_gco2_kwh",
    "ctrl_rack_zone", "ctrl_label_color", "ctrl_sku",
    "scenario", "risk_score", "risk_level",
]


def u(rng, lo, hi, n):
    return rng.uniform(lo, hi, n)


def scenario_load(rng, sc, n):
    """Carga 'verdadeira' de cada cenário: GPUs alocadas, utilização das GPUs alocadas, CPU, memória, alocação."""
    g = np.zeros(n, int)
    util = np.zeros(n)
    cpu = np.zeros(n)
    mem = np.zeros(n)
    alloc = np.ones(n, int)
    stuck_power = np.zeros(n)  # potência extra de GPU sem trabalho (fração do TDP)

    if sc == "training_efficient":
        g[:] = rng.choice([4, 2], n, p=[0.85, 0.15]); util = u(rng, 65, 100, n)
        cpu = u(rng, 1, 20, n); mem = u(rng, 30, 95, n)
    elif sc == "inference_light":
        g[:] = rng.choice([4, 2, 1], n, p=[0.6, 0.2, 0.2]); util = u(rng, 15, 60, n)
        cpu = u(rng, 1, 12, n); mem = u(rng, 5, 60, n)
    elif sc == "cpu_only":
        g[:] = 0; util = np.zeros(n); cpu = u(rng, 30, 100, n); mem = u(rng, 0, 2, n)
    elif sc == "idle_unallocated":
        g[:] = 0; alloc[:] = 0; cpu = u(rng, 0, 3, n); mem = u(rng, 0, 2, n)
    elif sc == "idle_powered":
        g[:] = 0; alloc[:] = 0; cpu = u(rng, 0, 6, n); mem = u(rng, 0, 5, n)
        stuck_power = u(rng, 0.10, 0.35, n)          # GPUs presas em P-state alto
    elif sc == "allocated_but_idle":
        g[:] = rng.choice([1, 2, 4], n, p=[0.1, 0.1, 0.8]); util = u(rng, 0, 14, n)
        cpu = u(rng, 0, 12, n); mem = u(rng, 2, 60, n)  # memória presa por job parado
        stuck_power = np.where(rng.random(n) < 0.5, u(rng, 0.10, 0.35, n), 0.0)
    elif sc == "failed_job":
        base = rng.choice(["training_efficient", "inference_light", "allocated_but_idle"], n, p=[0.4, 0.25, 0.35])
        out = [scenario_load(rng, b, 1) for b in base]
        g, util, cpu, mem, alloc, stuck_power = (np.array([o[i][0] for o in out]) for i in range(6))
    elif sc == "thermal_anomaly":
        g[:] = rng.choice([1, 2, 4], n, p=[0.2, 0.2, 0.6]); util = u(rng, 5, 35, n)
        cpu = u(rng, 1, 20, n); mem = u(rng, 10, 70, n)
    return g, util, cpu, mem, alloc, stuck_power


def generate(cfg, n, seed):
    rng = np.random.default_rng(seed)
    hw, env = cfg["hardware"], cfg["environment"]
    names = list(cfg["scenarios"])
    probs = np.array([cfg["scenarios"][s] for s in names], float)
    sc = rng.choice(names, n, p=probs / probs.sum())

    g = np.zeros(n, int); util_alloc = np.zeros(n); cpu = np.zeros(n); mem = np.zeros(n)
    alloc = np.zeros(n, int); stuck = np.zeros(n)
    for s in names:
        idx = np.where(sc == s)[0]
        if len(idx):
            r = scenario_load(rng, s, len(idx))
            g[idx], util_alloc[idx], cpu[idx], mem[idx], alloc[idx], stuck[idx] = r

    ngpu, tdp = hw["n_gpus"], hw["gpu_tdp_w"]
    hour = rng.integers(0, 24, n)
    day_cycle = np.sin((hour - 9) / 24 * 2 * np.pi)          # pico ~15h

    # Utilização: média sobre as 4 GPUs e máximo (as não alocadas ficam em ~0).
    util_alloc = np.where(g > 0, util_alloc, 0.0)
    util_mean = util_alloc * g / ngpu
    util_max = util_alloc

    # Potência de GPU por placa (média das 4).
    cap = rng.choice(hw["gpu_power_caps_w"], n, p=hw["gpu_power_cap_probs"])
    idle_w = u(rng, *hw["gpu_idle_w"], n)
    ph = cfg["physics"]
    active_w = idle_w + u(rng, *ph["gpu_w_per_util"], n) * util_alloc
    per_gpu_alloc = np.minimum(active_w + stuck * tdp, cap)
    per_gpu_free = idle_w + np.where(sc == "idle_powered", stuck * tdp, 0)
    gpu_power = (per_gpu_alloc * g + per_gpu_free * (ngpu - g)) / ngpu

    # Nó.
    cpu_w = ph["node_w_per_cpu_util"] * cpu
    node_power = u(rng, *hw["node_base_w"], n) + ngpu * gpu_power + cpu_w + rng.normal(0, ph["node_w_sd"], n)
    node_power_max = node_power * u(rng, 1.02, 1.25, n)
    energy = node_power / 1000.0

    # Ambiente e térmica.
    outside = (env["outside_c"][0] + env["outside_c"][1]) / 2 + \
        (env["outside_c"][1] - env["outside_c"][0]) / 2 * day_cycle + rng.normal(0, 1.5, n)
    ambient = np.clip(22.5 + 0.25 * (outside - 24.5) + rng.normal(0, 2.0, n), *env["ambient_c"])
    crac = np.clip(ph["crac_b0"] + ph["crac_per_outside"] * outside + rng.normal(0, ph["crac_sd"], n), 0, 100)
    hot = np.where(sc == "thermal_anomaly", u(rng, 12, 25, n), 0.0)
    # Ventilação mal ajustada: ventoinha alta sem carga (perfil travado no máximo).
    fan_extra = np.where(np.isin(sc, ["idle_powered", "thermal_anomaly"]) & (rng.random(n) < 0.6),
                         u(rng, 600, 2200, n), 0.0)
    gpu_temp = (ph["temp_b0"] + ph["temp_per_ambient"] * ambient + ph["temp_per_gpu_w"] * gpu_power + hot
                + rng.normal(0, ph["temp_sd"], n))
    # Ventoinha do M100: plana (~4340 rpm) até ~1000 W de nó, depois sobe.
    fan = (ph["fan_base"] + ph["fan_per_w_above_knee"] * np.maximum(node_power - ph["fan_knee_w"], 0)
           + 20 * hot + fan_extra + rng.normal(0, ph["fan_sd"], n))

    # Jobs.
    n_jobs = np.where(alloc == 1, 1 + rng.poisson(0.6, n), 0)
    job_failed = np.where(sc == "failed_job", 1, (rng.random(n) < 0.03) & (alloc == 1)).astype(int)
    runtime = np.where(sc == "failed_job", np.clip(rng.lognormal(0.9, 1.2, n), 0.05, 24),
                       np.where(job_failed == 1, u(rng, 0.05, 1.5, n), 0.0))

    carbon = np.clip(np.mean(env["carbon_gco2_kwh"]) - 60 * np.sin((hour - 7) / 24 * 2 * np.pi)
                     + rng.normal(0, 20, n), *env["carbon_gco2_kwh"])
    load_one = np.clip(ph["load_b0"] + ph["load_per_cpu"] * cpu + rng.normal(0, 3, n), 0, None)

    df = pd.DataFrame({
        "node_power_w": node_power, "node_power_max_w": node_power_max, "energy_kwh": energy,
        "gpu_power_w": gpu_power, "gpu_power_ratio": gpu_power / tdp,
        "gpu_util_pct": util_mean, "gpu_util_max_pct": util_max, "gpu_mem_used_pct": mem,
        "gpu_power_limit_w": cap.astype(float), "gpu_temp_c": gpu_temp,
        "ambient_temp_c": ambient, "outside_temp_c": outside, "crac_compressor_pct": crac,
        "fan_speed": fan, "cpu_util_pct": cpu, "load_one": load_one,
        "node_allocated": alloc, "gpus_allocated": g, "n_jobs": n_jobs, "job_failed": job_failed,
        "failed_job_runtime_h": runtime, "carbon_intensity_gco2_kwh": carbon,
    })

    # Rótulo nos valores verdadeiros.
    df["risk_score"], df["risk_level"] = compute_risk(df, cfg)

    # Ruído de sensor nos atributos medidos (não nos de job, que vêm do escalonador).
    nz = cfg["noise"]
    sensors = ["node_power_w", "gpu_power_w", "gpu_util_pct", "gpu_util_max_pct", "gpu_mem_used_pct",
               "gpu_temp_c", "ambient_temp_c", "outside_temp_c", "crac_compressor_pct", "fan_speed",
               "cpu_util_pct", "load_one", "carbon_intensity_gco2_kwh"]
    for c in sensors:
        a = rng.normal(0, nz["sensor_rel_sigma"], n)
        b = rng.normal(0, 0.5, n)
        if c in nz.get("exempt", []):  # sensor sem ruído relativo (opcional; v2 não usa)
            continue
        df[c] = df[c] * (1 + a) + b
    for c in ["gpu_util_pct", "gpu_util_max_pct", "gpu_mem_used_pct", "cpu_util_pct", "crac_compressor_pct"]:
        df[c] = df[c].clip(0, 100)
    df["gpu_util_max_pct"] = np.maximum(df["gpu_util_max_pct"], df["gpu_util_pct"])
    df["load_one"] = df["load_one"].clip(lower=0)
    df["energy_kwh"] = df["node_power_w"] / 1000.0
    df["gpu_power_ratio"] = (df["gpu_power_w"] / tdp).clip(0, 1)
    df["node_power_max_w"] = np.maximum(df["node_power_max_w"], df["node_power_w"])

    # Outliers interpretáveis.
    out = rng.random(n) < nz["outlier_rate"]
    kind = rng.integers(0, 2, n)
    spike = out & (kind == 0)
    df.loc[spike, "node_power_max_w"] *= u(rng, 1.4, 1.9, spike.sum())
    heat = out & (kind == 1)
    df.loc[heat, "gpu_temp_c"] += u(rng, 8, 15, heat.sum())
    df.loc[heat, "fan_speed"] += u(rng, 500, 1500, heat.sum())

    # Faltantes.
    for c in nz["missing_columns"]:
        df.loc[rng.random(n) < nz["missing_rate"], c] = np.nan

    # Atributos de controle (aleatórios, sem relação com a classe).
    df["ctrl_rack_zone"] = rng.choice(["zone_a", "zone_b", "zone_c", "zone_d"], n)
    df["ctrl_label_color"] = rng.choice(["blue", "green", "yellow", "red", "white"], n)
    df["ctrl_sku"] = rng.choice(["sku_a", "sku_b", "sku_c", "sku_d", "sku_e"], n)
    df["scenario"] = sc

    num = df.select_dtypes("float").columns
    df[num] = df[num].round(3)
    return df[COLUMNS]


def summary(df):
    print("\nClasses:")
    print(df["risk_level"].value_counts(normalize=True).round(3).to_string())
    print("\nCenário x classe:")
    print(pd.crosstab(df["scenario"], df["risk_level"]).to_string())
    print("\nFaltantes (%):")
    miss = (df.isna().mean() * 100).round(1)
    print(miss[miss > 0].to_string())
    print("\nMédia por classe:")
    print(df.groupby("risk_level").mean(numeric_only=True).T.round(2).to_string())


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(here, "config.yaml"))
    ap.add_argument("--n", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", default="data/synthetic/synthetic_v1.csv")
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    n = a.n or cfg["n"]
    seed = a.seed if a.seed is not None else cfg["seed"]
    df = generate(cfg, n, seed)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    h = hashlib.sha256(open(a.out, "rb").read()).hexdigest()[:12]
    print(f"Gerado {a.out}: {len(df)} linhas, semente {seed}, sha256 {h}")
    summary(df)


if __name__ == "__main__":
    main()
