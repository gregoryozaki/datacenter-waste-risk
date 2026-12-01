# Especificação do Gerador Sintético

Projeto: classificação do risco de desperdício energético em nós de datacenter de IA (ICIT 2027, SS7).
Responsável pelo gerador: Severino. Uma primeira versão já está em `src/generator/`, para ele revisar e ajustar. Responsável pelos dados reais (M100): Gregory.

## 1. Contexto em 1 minuto

- Queremos treinar um classificador **só com dados sintéticos** e testá-lo em **telemetria real** do supercomputador Marconi100 (M100, CINECA, ExaData, **mês 22-06**, Zenodo 7590555).
- Por isso o sintético **só pode usar atributos que existem no M100**. Nada de WUE, batch_size, epochs etc.
- Cada linha = **um nó de computação durante uma hora**. Um nó do M100 tem 2 CPUs IBM POWER9 e **4 GPUs NVIDIA V100** (TDP 300 W cada).
- O rótulo (`risk_level`: `low`, `moderate`, `high`) é calculado por uma **fórmula de pontos** (seção 4), a mesma que será aplicada aos dados reais.
- Diferente do SACI, **nada é gerado por LLM**: tudo sai de um script Python com semente fixa, reprodutível.

## 2. O que entregar

1. `src/generator/generate.py` — gera o dataset. Uso:
   `python src/generator/generate.py --n 10000 --seed 42 --out data/synthetic/synthetic_v1.csv`
2. `src/generator/risk_index.py` — função `compute_risk(df, cfg) -> (score, risk_level)`. **Esta função será importada também pelo pipeline dos dados reais**, então ela deve receber um DataFrame com as colunas da seção 3 e não depender de nada do gerador.
3. `src/generator/config.yaml` — todas as faixas, probabilidades e limiares (nada fixo no código).
4. `data/synthetic/synthetic_v1.csv` + um resumo impresso: contagem por classe, média/desvio por classe de cada atributo, % de faltantes.

## 3. Colunas (contrato com os dados reais — NÃO mudar nomes)

| Coluna | Tipo | Unidade / faixa inicial | De onde vem no M100 |
|---|---|---|---|
| `node_power_w` | float | 300–2500 W (média da hora) | `ipmi_pub/total_power` |
| `node_power_max_w` | float | ≥ node_power_w | `total_power` (máx. da hora) |
| `energy_kwh` | float | node_power_w / 1000 (janela de 1 h) | derivado |
| `gpu_power_w` | float | 25–300 W (média das 4 GPUs) | `ganglia_pub/Gpu{0-3}_power_usage` (*) |
| `gpu_util_pct` | float | 0–100 (média das 4 GPUs) | `ganglia_pub/Gpu{0-3}_gpu_utilization` |
| `gpu_util_max_pct` | float | 0–100 (máximo entre as 4 GPUs; usado nas regras, porque um job de 1 GPU a 60% tem média de só 15%) | idem |
| `gpu_mem_used_pct` | float | 0–100 | `Gpu*_fb_used / Gpu*_fb_total` |
| `gpu_power_limit_w` | float | 100–300 W (power cap) | `ganglia_pub/Gpu*_power_management_limit` |
| `gpu_power_ratio` | float | gpu_power_w / 300, 0–1 | derivado |
| `gpu_temp_c` | float | 25–90 °C | `ganglia_pub/Gpu*_gpu_temp` |
| `ambient_temp_c` | float | 15–35 °C | `ipmi_pub/ambient` |
| `outside_temp_c` | float | 10–40 °C | `weather_pub/temp` (clima externo, Bolonha) |
| `crac_compressor_pct` | float | 0–100 | `vertiv_pub/Compressor_Utilization` (esforço da refrigeração da sala) |
| `fan_speed` | float | 3000–15000 (*) | `ipmi_pub/fan0_0` |
| `cpu_util_pct` | float | 0–100 | `ganglia_pub/cpu_idle` → 100 − idle |
| `load_one` | float | 0–200 | `ganglia_pub/load_one` |
| `node_allocated` | int 0/1 | havia job no nó nessa hora? | `job_table` |
| `gpus_allocated` | int | 0, 1, 2, 4 | `job_table` (`tres_alloc_str`, gres/gpu) |
| `n_jobs` | int | 0–10 | `job_table` |
| `job_failed` | int 0/1 | algum job terminou FAILED/TIMEOUT/OUT_OF_MEMORY/NODE_FAIL nessa hora | `job_table.job_state` |
| `failed_job_runtime_h` | float | 0–24 (duração do job que falhou) | `job_table.run_time` |
| `carbon_intensity_gco2_kwh` | float | 150–450 (rede da Itália, por hora) | fonte externa (opcional) |
| `ctrl_rack_zone`, `ctrl_label_color`, `ctrl_sku` | categórico | aleatórios | **atributos de controle**, sem relação com a classe (só no sintético) |
| `scenario` | categórico | ver seção 5 | **só para auditoria — NÃO usar como atributo** |
| `risk_score` | int | 0–11 | fórmula |
| `risk_level` | categórico | low / moderate / high | fórmula |

(*) Unidades a confirmar com os dados reais. Por isso **toda faixa fica no `config.yaml`**: assim que o Gregory medir as faixas do M100 (percentis 1–99), basta atualizar o YAML e regerar.

## 4. Fórmula do rótulo (índice de risco)

Soma de pontos; cada regra usa limiares do `config.yaml`:

| Regra | Condição | Pontos |
|---|---|---|
| R1 Ocioso ligado | `node_allocated == 0` **e** `node_power_w > P_idle_alto` (ex.: 600 W) | +2 |
| R2 GPU reservada e ociosa | `gpus_allocated > 0` **e** `gpu_util_max_pct < 15` | +2 |
| R3 Job que falhou | `job_failed == 1` e `failed_job_runtime_h ≥ 1` | +2 (≥ 4 h: +3) |
| R4 Potência sem trabalho | `gpu_power_ratio > 0.35` **e** `gpu_util_max_pct < 20` (GPU gastando energia sem processar) | +1 |
| R4b Calor sem trabalho | `gpu_temp_c > 75` **e** `gpu_util_max_pct < 30` | +1 |
| R5 Ventoinha sem carga | `fan_speed > 8500` **e** `cpu_util_pct < 20` **e** `gpu_util_max_pct < 30` | +1 |
| R6 Energia suja | `carbon_intensity_gco2_kwh > 320` **e** `energy_kwh > 1.3` | +1 |
| R7 Nó alocado e parado | `node_allocated == 1` **e** `cpu_util_pct < 10` **e** `gpu_util_max_pct < 10` | +1 |

Pontuação máxima: 13. Classe: `score ≤ 1 → low`, `2–3 → moderate`, `≥ 4 → high`.

Regras importantes:
- Nenhuma regra sozinha leva a `high` (máximo de uma regra é 3). A classe sempre depende de combinação — mesma filosofia do artigo do SACI.
- Os limiares são **parâmetros**; depois faremos análise de sensibilidade variando-os ±20%.

## 5. Como gerar (método recomendado)

**Gerar por cenários latentes, depois calcular o rótulo pela fórmula.** Não sortear a classe primeiro.

1. Sortear um cenário operacional por linha (probabilidades no YAML, valores iniciais):
   | Cenário | Prob. | Ideia |
   |---|---|---|
   | `training_efficient` | 0.30 | 4 GPUs alocadas, gpu_util 70–100%, gpu_power_ratio 0.6–0.95, CPU 30–90%, temperatura proporcional |
   | `inference_light` | 0.15 | 1–2 GPUs, ratio 0.25–0.55, CPU 10–40% |
   | `cpu_only` | 0.10 | 0 GPUs alocadas, ratio < 0.15, CPU 50–100% |
   | `idle_unallocated` | 0.12 | sem job, potência baixa (300–550 W) |
   | `idle_powered` | 0.08 | sem job, potência anormalmente alta (600–1200 W) |
   | `allocated_but_idle` | 0.10 | GPUs reservadas mas gpu_util < 15%, potência de GPU em repouso ou acima, CPU < 15% |
   | `failed_job` | 0.10 | qualquer carga, mas `job_failed=1` com 0.5–20 h de runtime |
   | `thermal_anomaly` | 0.05 | temperatura e ventoinha altas para a carga |
2. Gerar os atributos a partir do cenário **com relações físicas**:
   - `node_power_w ≈ P_base(~300 W) + 4 × gpu_power_w + P_cpu(cpu_util)` + ruído (σ ≈ 5%);
   - `energy_kwh = node_power_w / 1000`;
   - `gpu_power_w ≈ P_idle_gpu(~40 W) + (P_limit − P_idle_gpu) × gpu_util/100` na operação normal (nos cenários de desperdício essa relação quebra);
   - `gpu_temp_c ≈ ambient_temp_c + k × gpu_power_w` (+ ruído); `fan_speed` cresce com temperatura/potência;
   - `load_one` correlacionado com `cpu_util_pct`;
   - `carbon_intensity` com ciclo diário (mais baixa de dia por causa de solar).
3. **Calcular o rótulo nos valores "verdadeiros"** (antes do ruído de sensor).
4. **Aplicar ruído de sensor** nos atributos observados (σ 3–8%). Isso cria sobreposição realista entre classes e evita que a fórmula seja reaprendida perfeitamente.
5. Imperfeições: 3–7% de faltantes (`NaN`) em `gpu_temp_c`, `fan_speed`, `carbon_intensity`, `cpu_util_pct`; 3–5% de outliers interpretáveis (picos de potência, temperatura alta com ventoinha alta).
6. Atributos de controle totalmente aleatórios.
7. Meta de distribuição: aproximadamente 40% low / 35% moderate / 25% high. Ajustar as probabilidades dos cenários até chegar perto.

## 6. Checagens antes de entregar

- [ ] `energy_kwh ≈ node_power_w/1000`; `node_power_max_w ≥ node_power_w`; `0 ≤ gpu_power_ratio ≤ 1`.
- [ ] Mesmas sementes → mesmo CSV (rodar duas vezes e comparar hash).
- [ ] Um Random Forest rápido não deve passar de ~97% de acurácia (se passar, o ruído está baixo demais) nem ficar abaixo de ~80%.
- [ ] Atributos de controle com importância ~0.
- [ ] `scenario` **não** entra no treino.
- [ ] Nenhuma classe depende de um único atributo (OneR bem abaixo do RF).

## 7. Stack

Python 3.11+, `numpy`, `pandas`, `pyyaml`. Saída em CSV (sem ARFF, sem Weka).

## 8. Primeira versão implementada (30/11)

- `src/generator/generate.py`, `risk_index.py`, `config.yaml` seguem esta especificação.
- Resultado com `--n 10000 --seed 42`: 48,7% low / 32,8% moderate / 18,5% high; ~5% de faltantes nas colunas previstas.
- Checagens: CSV idêntico em duas execuções (sha256 `eefc76e8857b`); Random Forest (5-fold) com acurácia 0,959 e Macro-F1 0,944; melhor atributo isolado (árvore de 1 nível) com 0,61; atributos de controle somam 0,012 de importância.
- Limiares absolutos (8500 de ventoinha, 1,3 kWh, 320 gCO2/kWh) foram calibrados no próprio sintético e **precisam ser revistos com o M100 real**.

## 9. Versão 2: calibrada no M100 22-06 (30/11)

- Física (`physics` no `config.yaml`) ajustada por regressão nos 678.752 nó-horas reais: `gpu_power ≈ 47 + 1,49·util`; `node_power ≈ 269 + 4,0·gpu_power + 3,3·cpu`; `gpu_temp ≈ 13,3 + 0,81·ambient + 0,158·gpu_power`; ventoinha plana (~4340) até ~1000 W de nó; `crac ≈ 13,3 + 0,22·outside`; `load_one ≈ 0,6 + 1,33·cpu`.
- Power cap 300 W (96,5%) ou 150 W; CPU baixa nos cenários de GPU (mediana real 3%).
- Limiares revistos com os percentis reais: R1 550 W, R4 razão 0,25 e util 15, R4b 60 °C, R5 ventoinha 5000, R6 0,8 kWh (carbono ainda sem dado real).
- Resultado (`--n 10000 --seed 42`): 59,8% low / 26,0% moderate / 14,2% high; sha256 `bc630d105e16` (idêntico em duas execuções).
- Checagens: RF 5-fold acurácia 0,952, Macro-F1 0,926; OneR 0,667; controles 0,017.
- No real (mesmos limiares): 79,5% low / 19,6% moderate / 0,9% high. A diferença de prevalência é proposital (o sintético precisa de exemplos de `high`) e entra no artigo como mudança de distribuição.
