"""Índice de risco de desperdício energético por nó-hora.

Usado tanto no dataset sintético quanto nos dados reais do M100: recebe um DataFrame
com as colunas do contrato (docs/GERADOR_SINTETICO.md, seção 3) e devolve a pontuação
e a classe. Valores faltantes (NaN) fazem a regra correspondente não pontuar.
"""
import numpy as np
import pandas as pd

RULES = ["R1_idle_powered", "R2_gpu_reserved_idle", "R3_failed_job", "R4_power_no_work",
         "R4b_hot_no_work", "R5_fan_no_load", "R6_dirty_energy", "R7_allocated_stalled"]


def rule_points(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Pontos de cada regra, uma coluna por regra (útil para explicar o rótulo)."""
    r = cfg["risk"]
    tdp = cfg["hardware"]["gpu_tdp_w"]
    ratio = df["gpu_power_w"] / tdp
    umax = df["gpu_util_max_pct"]
    pts = pd.DataFrame(index=df.index)
    pts["R1_idle_powered"] = np.where((df["node_allocated"] == 0) & (df["node_power_w"] > r["p_idle_high_w"]), 2, 0)
    pts["R2_gpu_reserved_idle"] = np.where((df["gpus_allocated"] > 0) & (umax < r["gpu_idle_util_pct"]), 2, 0)
    failed = (df["job_failed"] == 1) & (df["failed_job_runtime_h"] >= r["failed_min_h"])
    pts["R3_failed_job"] = np.where(failed & (df["failed_job_runtime_h"] >= r["failed_long_h"]), 3,
                                    np.where(failed, 2, 0))
    pts["R4_power_no_work"] = np.where((ratio > r["power_no_work_ratio"]) & (umax < r["power_no_work_util"]), 1, 0)
    pts["R4b_hot_no_work"] = np.where((df["gpu_temp_c"] > r["hot_no_work_temp_c"]) & (umax < r["hot_no_work_util"]), 1, 0)
    pts["R5_fan_no_load"] = np.where((df["fan_speed"] > r["fan_high"]) & (df["cpu_util_pct"] < r["fan_low_cpu"])
                                     & (umax < r["fan_low_gpu"]), 1, 0)
    pts["R6_dirty_energy"] = np.where((df["carbon_intensity_gco2_kwh"] > r["carbon_high"])
                                      & (df["energy_kwh"] > r["energy_high_kwh"]), 1, 0)
    pts["R7_allocated_stalled"] = np.where((df["node_allocated"] == 1) & (df["cpu_util_pct"] < r["stalled_cpu"])
                                           & (umax < r["stalled_gpu"]), 1, 0)
    return pts


def compute_risk(df: pd.DataFrame, cfg: dict):
    """Devolve (risk_score, risk_level) como Series alinhadas a df."""
    score = rule_points(df, cfg).sum(axis=1).astype(int)
    r = cfg["risk"]
    level = pd.Series(np.select([score >= r["high_min"], score >= r["moderate_min"]],
                                ["high", "moderate"], default="low"), index=df.index)
    return score, level
