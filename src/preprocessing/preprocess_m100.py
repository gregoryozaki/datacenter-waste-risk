"""Pré-processa um mês do M100 (ExaData) em nó × hora, no mesmo formato do dataset sintético.

Lê os parquets baixados com tar_remoto.py, agrega cada métrica por (nó, hora), junta tudo,
deriva as colunas do contrato (docs/GERADOR_SINTETICO.md, seção 3) e aplica o mesmo índice
de risco do gerador (src/generator/risk_index.py).

Uso (na raiz do projeto):
    python src/preprocessing/preprocess_m100.py --mes 22-06
Saída: data/interim/m100_22-06_node_hour.csv

As métricas que não estiverem baixadas viram NaN (a regra correspondente não pontua).
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(RAIZ, "src", "generator"))
from risk_index import compute_risk  # noqa: E402

FAILED_STATES = {"FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"}


def arquivo(base, plugin, metrica):
    p = os.path.join(base, f"plugin={plugin}", f"metric={metrica}")
    return p if os.path.isdir(p) else None


def agregar(pasta, chave="node", nome="v"):
    """Média, máximo e contagem por (chave, hora), lendo o parquet em blocos para caber na memória."""
    parciais = []
    cols = ["timestamp", "value"] + ([chave] if chave else [])
    for f in sorted(glob.glob(os.path.join(pasta, "*.parquet"))):
        for lote in pq.ParquetFile(f).iter_batches(batch_size=5_000_000, columns=cols):
            d = lote.to_pandas()
            d["value"] = pd.to_numeric(d["value"], errors="coerce")
            d["hour"] = d["timestamp"].dt.floor("h")
            keys = [chave, "hour"] if chave else ["hour"]
            if chave:
                d[chave] = d[chave].astype(str)
            g = d.groupby(keys, observed=True)["value"].agg(["sum", "count", "max"])
            parciais.append(g)
    if not parciais:
        return None
    g = pd.concat(parciais).groupby(level=list(range(parciais[0].index.nlevels))).agg(
        {"sum": "sum", "count": "sum", "max": "max"})
    out = pd.DataFrame({f"{nome}": g["sum"] / g["count"].replace(0, np.nan), f"{nome}_max": g["max"]})
    return out


def metricas_gpu(base, sufixo):
    """Média por nó-hora de cada GPU (Gpu0..Gpu3) para uma métrica do ganglia."""
    por_gpu = []
    for i in range(4):
        p = arquivo(base, "ganglia_pub", f"Gpu{i}_{sufixo}")
        if p:
            a = agregar(p, nome=f"g{i}")
            por_gpu.append(a[[f"g{i}"]])
            print(f"  ganglia Gpu{i}_{sufixo}: {len(a)} nó-horas")
    if not por_gpu:
        print(f"  (faltando: Gpu*_{sufixo})")
        return None
    return pd.concat(por_gpu, axis=1)


def jobs_por_no_hora(base):
    p = arquivo(base, "job_table", "job_info_marconi100")
    if not p:
        print("  (faltando: job_table)")
        return None
    j = pd.concat(pd.read_parquet(f, columns=["job_id", "job_state", "start_time", "end_time", "nodes",
                                              "tres_per_node", "tres_alloc_str"])
                  for f in glob.glob(os.path.join(p, "*.parquet")))
    j = j.drop_duplicates("job_id").dropna(subset=["start_time", "end_time"])

    def lista_nos(x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return []
        return [str(n) for n in re.findall(r"\d+", str(list(x) if not isinstance(x, str) else x))]

    def gpus_por_no(row):
        for campo in ("tres_per_node", "tres_alloc_str"):
            m = re.search(r"gpu[:=](\d+)", str(row[campo]))
            if m:
                return int(m.group(1))
        return 0

    j["node_list"] = j["nodes"].map(lista_nos)
    j["gpus"] = [gpus_por_no({"tres_per_node": a, "tres_alloc_str": b})
                 for a, b in zip(j["tres_per_node"], j["tres_alloc_str"])]
    j["runtime_h"] = (j["end_time"] - j["start_time"]).dt.total_seconds() / 3600
    j["failed"] = j["job_state"].isin(FAILED_STATES).astype(int)
    j = (j[["job_id", "node_list", "start_time", "end_time", "gpus", "runtime_h", "failed"]]
         .explode("node_list").dropna(subset=["node_list"]).rename(columns={"node_list": "node"})
         .reset_index(drop=True))

    # Horas em que cada job ocupou o nó (uma linha por job × nó × hora).
    ini = j["start_time"].dt.floor("h")
    n_h = (((j["end_time"].dt.floor("h") - ini) / pd.Timedelta(hours=1)).astype(int) + 1).clip(lower=1).to_numpy()
    pos = np.repeat(np.arange(len(j)), n_h)
    passo = np.arange(len(pos)) - np.repeat(np.cumsum(n_h) - n_h, n_h)
    rep = pd.DataFrame({"node": j["node"].to_numpy()[pos],
                        "hour": ini.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")[pos]
                        + passo.astype("timedelta64[h]"),
                        "job_id": j["job_id"].to_numpy()[pos],
                        "gpus": j["gpus"].to_numpy()[pos]})
    rep["hour"] = pd.to_datetime(rep["hour"], utc=True)
    occ = rep.groupby(["node", "hour"]).agg(n_jobs=("job_id", "nunique"), gpus_allocated=("gpus", "sum"))
    occ["gpus_allocated"] = occ["gpus_allocated"].clip(upper=4)
    occ["node_allocated"] = 1

    # Job que falhou: conta na hora em que terminou.
    f = j[j["failed"] == 1].copy()
    f["hour"] = f["end_time"].dt.floor("h")
    fail = f.groupby(["node", "hour"]).agg(job_failed=("failed", "max"), failed_job_runtime_h=("runtime_h", "max"))
    print(f"  job_table: {j['job_id'].nunique()} jobs, {len(occ)} nó-horas ocupadas, {len(fail)} com falha")
    return occ.join(fail, how="outer")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mes", default="22-06")
    ap.add_argument("--raw", default=os.path.join(RAIZ, "data", "raw"))
    ap.add_argument("--config", default=os.path.join(RAIZ, "src", "generator", "config.yaml"))
    ap.add_argument("--out")
    a = ap.parse_args()
    base = os.path.join(a.raw, f"year_month={a.mes}")
    out = a.out or os.path.join(RAIZ, "data", "interim", f"m100_{a.mes}_node_hour.csv")
    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)
    tdp = cfg["hardware"]["gpu_tdp_w"]

    print("Lendo IPMI...")
    p = arquivo(base, "ipmi_pub", "total_power")
    if not p:
        sys.exit("total_power não encontrado: é a métrica base (define os nós e horas).")
    df = agregar(p, nome="node_power_w").rename(columns={"node_power_w_max": "node_power_max_w"})
    print(f"  total_power: {len(df)} nó-horas")
    for met, col in [("ambient", "ambient_temp_c"), ("fan0_0", "fan_speed")]:
        q = arquivo(base, "ipmi_pub", met)
        df = df.join(agregar(q, nome=col)[[col]], how="left") if q else df.assign(**{col: np.nan})

    print("Lendo ganglia (CPU e GPU)...")
    q = arquivo(base, "ganglia_pub", "cpu_idle")
    df = df.join(100 - agregar(q, nome="cpu_util_pct")[["cpu_util_pct"]], how="left") if q \
        else df.assign(cpu_util_pct=np.nan)
    q = arquivo(base, "ganglia_pub", "load_one")
    df = df.join(agregar(q, nome="load_one")[["load_one"]], how="left") if q else df.assign(load_one=np.nan)

    util = metricas_gpu(base, "gpu_utilization")
    df["gpu_util_pct"] = util.mean(axis=1) if util is not None else np.nan
    df["gpu_util_max_pct"] = util.max(axis=1) if util is not None else np.nan
    for suf, col in [("power_usage", "gpu_power_w"), ("power_management_limit", "gpu_power_limit_w"),
                     ("gpu_temp", "gpu_temp_c")]:
        m = metricas_gpu(base, suf)
        df[col] = m.mean(axis=1) if m is not None else np.nan
    used, total = metricas_gpu(base, "fb_used"), metricas_gpu(base, "fb_total")
    df["gpu_mem_used_pct"] = (used.mean(axis=1) / total.mean(axis=1) * 100) \
        if used is not None and total is not None else np.nan
    df["gpu_power_ratio"] = (df["gpu_power_w"] / tdp).clip(0, 1)
    df["energy_kwh"] = df["node_power_w"] / 1000.0

    print("Lendo sala e clima...")
    q = arquivo(base, "vertiv_pub", "Compressor_Utilization")
    if q:
        sala = agregar(q, chave=None, nome="crac_compressor_pct")[["crac_compressor_pct"]]
        df = df.join(sala, on="hour", how="left")
    else:
        df["crac_compressor_pct"] = np.nan
    q = arquivo(base, "weather_pub", "temp")
    if q:
        clima = agregar(q, chave=None, nome="outside_temp_c")[["outside_temp_c"]]
        df = df.join(clima, on="hour", how="left")
    else:
        df["outside_temp_c"] = np.nan
    df["carbon_intensity_gco2_kwh"] = np.nan  # fonte externa, ainda não integrada

    print("Lendo jobs...")
    jobs = jobs_por_no_hora(base)
    if jobs is not None:
        df = df.join(jobs, how="left")
    for c in ["n_jobs", "gpus_allocated", "node_allocated", "job_failed"]:
        df[c] = df.get(c, pd.Series(0, index=df.index)).fillna(0).astype(int)
    df["failed_job_runtime_h"] = df.get("failed_job_runtime_h", pd.Series(0.0, index=df.index)).fillna(0.0)

    df["risk_score"], df["risk_level"] = compute_risk(df, cfg)
    df = df.reset_index()
    cols = ["node", "hour", "node_power_w", "node_power_max_w", "energy_kwh", "gpu_power_w", "gpu_power_ratio",
            "gpu_util_pct", "gpu_util_max_pct", "gpu_mem_used_pct", "gpu_power_limit_w", "gpu_temp_c",
            "ambient_temp_c", "outside_temp_c", "crac_compressor_pct", "fan_speed", "cpu_util_pct", "load_one",
            "node_allocated", "gpus_allocated", "n_jobs", "job_failed", "failed_job_runtime_h",
            "carbon_intensity_gco2_kwh", "risk_score", "risk_level"]
    df = df[cols]
    num = df.select_dtypes("float").columns
    df[num] = df[num].round(3)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)

    print(f"\nSalvo {out}: {len(df)} nó-horas, {df['node'].nunique()} nós")
    print("\nClasses (índice de risco no real):")
    print(df["risk_level"].value_counts(normalize=True).round(3).to_string())
    print("\nFaltantes (%):")
    miss = (df.isna().mean() * 100).round(1)
    print(miss[miss > 0].to_string())
    print("\nPercentis (para recalibrar o config.yaml):")
    print(df[cols[2:-2]].quantile([0.01, 0.25, 0.5, 0.75, 0.9, 0.99]).T.round(2).to_string())


if __name__ == "__main__":
    main()
