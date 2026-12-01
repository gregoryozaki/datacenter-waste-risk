# Classificação Sim-to-Real do Risco de Desperdício Energético em Datacenters com GPU

[English](README.md)

Código, dados sintéticos e resultados do artigo *"Sim-to-Real Classification of Energy-Waste Risk in GPU Datacenters: From Calibrated Synthetic Telemetry to Marconi100"*, submetido ao IEEE ICIT 2027, sessão especial SS7 (AI-Enabled Applications and Digital Twins in Industry 4.0 and Beyond).

Autores: Gregory Gabriel Ozaki Coelho, Severino Alexandrino de Souza Neto, Wamberson Pacheco Araújo, Brayner Santana Brito, Ana Paula Guimarães Xavier, Gabriel Batista dos Santos, Kaio Sobral Moreira, Gustavo Pinheiro de Souza. ICET, Universidade Federal do Amazonas (UFAM), Itacoatiara, AM.

A versão submetida está marcada com a tag `icit2027-submissao`.

## O que é

Datacenters com GPU desperdiçam energia com GPUs reservadas mas ociosas, nós ligados sem jobs e jobs que falham depois de horas de trabalho. Especialistas descrevem isso em regras, mas as regras quebram quando a telemetria falta ou tem ruído, e não existem dados rotulados para aprender um substituto.

Este repositório:

1. **Gera telemetria sintética por nó-hora** para um nó com 4 GPUs NVIDIA V100. Sorteia oito cenários operacionais latentes e deriva as leituras dos sensores de relações físicas empíricas ajustadas em dados reais do Marconi100 (M100).
2. **Rotula cada nó-hora** como risco baixo, moderado ou alto com um índice transparente de regras por pontos (R1–R7). O mesmo código rotula o sintético e o real.
3. **Treina classificadores só com dados sintéticos** e os aplica, sem retreino, a 1,36 milhão de nó-horas reais do M100 (junho de 2022 para calibração, julho de 2022 separado para teste).
4. **Compara regras, regras com fallback pela mediana ou físico, e o classificador** com grupos de sensores perdidos e ruído de sensor.
5. Traz explicabilidade, um mapa de risco da frota nó × hora e um limite "e se" para a energia recuperável liberando GPUs reservadas ociosas.

### Principais resultados

| | Junho (calibração) | Julho (separado) |
|---|---|---|
| Macro-F1 do Random Forest, treinado com 10 mil instâncias sintéticas [IC 95%] | 0,938 [0,929; 0,945] | 0,954 [0,950; 0,958] |
| Recall da classe alto | 0,91 | 0,91 |

- O conjunto sintético tem desempenho comparável a 1.000–3.000 rótulos reais.
- A calibração e as probabilidades dos cenários sustentam a transferência: o gerador não calibrado chega a 0,473.
- Quando um grupo de sensores se perde, as regras com fallback físico são a melhor opção. Com ruído de sensor de 10% ou mais, o classificador é melhor.
- Liberar GPUs reservadas ociosas recuperaria no máximo 0,7–5 MWh por mês (≤ 1,1% da energia dos nós), conforme a potência ociosa suposta.

## Estrutura

```
src/generator/      gerador sintético (v2 calibrado, v1 não calibrado), config.yaml, índice de risco
src/preprocessing/  download do M100 ExaData no Zenodo e agregação por nó-hora
src/models/         treino, avaliação e todas as análises do artigo
data/synthetic/     datasets sintéticos (v1 e v2) com resumos
results/tables/     tabelas de resultados (junho na raiz, julho em 22-07/)
results/figures/    figuras
paper/              fonte LaTeX (IEEEtran): main.tex (inglês, submetido), main_pt.tex (português, para revisão)
docs/               especificação do gerador
```

`data/raw/` e `data/interim/` não são versionados. Os dados do M100 são baixados do Zenodo.

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Como reproduzir o artigo

Todos os comandos rodam na raiz do repositório.

**1. Dados sintéticos** (já estão no repositório; o comando gera de novo, idêntico bit a bit, sha256 `bc630d105e16…`):

```bash
python src/generator/generate.py --out data/synthetic/synthetic_v2.csv
```

**2. Dados reais (M100 ExaData, Zenodo).** O script baixa só os arquivos necessários de dentro do `.tar` remoto (cerca de 4,5 GB por mês):

```bash
FILTROS="cpu_idle load_one _power_usage _gpu_utilization _gpu_temp _fb_used _fb_total power_management_limit metric=ambient metric=fan0_0 metric=total_power job_info_marconi100 Compressor_Utilization weather_pub/metric=temp"
for MES in 22-06 22-07; do
  python src/preprocessing/tar_remoto.py baixar $MES data/raw $FILTROS
  python src/preprocessing/preprocess_m100.py --mes $MES
done
```

**3. Análises.** Para julho, acrescente `--real data/interim/m100_22-07_node_hour.csv --out results/tables/22-07` (ou `.../22-07/revisao` no `revisao2.py`).

| Script | No artigo |
|---|---|
| `src/models/train_eval.py` | Tabela II (transferência, validação cruzada no sintético) |
| `src/models/bootstrap_ci.py` | IC 95% por bootstrap de nós |
| `src/models/baselines_lc.py` | baselines rasos, curva de aprendizado (Fig. 1), limite superior pareado |
| `src/models/errors_by_rule.py` | métricas por classe, erros por regra |
| `src/models/generator_ablation.py` | Tabela III (ablação do gerador) |
| `src/models/fit_quality.py` | R² e RMSE das relações do gerador |
| `src/models/rules_vs_ml.py` | Tabela IV (regras, fallbacks e classificador com telemetria degradada) |
| `src/models/sensitivity_thresholds.py` | sensibilidade dos limiares (±20%) |
| `src/models/revisao2.py` | modelo operacional, corte da classe alto, calibração, RF vs. XGBoost pareado, sensibilidade do "e se" |
| `src/models/explain.py` | importância por permutação, SHAP, ablação por grupo de sensores |
| `src/models/extras.py` | mapa de risco da frota (Fig. 2), economia "e se", limite superior |

Os limiares e os coeficientes físicos ficam em `src/generator/config.yaml`. Para usar o pipeline em outra instalação, reajuste-os com a telemetria dela.

## Dados

- **M100 ExaData**: A. Borghesi et al., "M100 ExaData: a data collection campaign on the CINECA's Marconi100 Tier-0 supercomputer", *Scientific Data* 10, 288 (2023). Arquivos mensais no Zenodo (junho de 2022: registro 7590555; julho de 2022: registro 7590565), sob licença própria.
- **Dados sintéticos** em `data/synthetic/` são gerados por este repositório.

## Como citar

Se usar este código, cite o artigo (a referência será atualizada após a revisão):

```
G. G. O. Coelho et al., "Sim-to-Real Classification of Energy-Waste Risk in GPU Datacenters:
From Calibrated Synthetic Telemetry to Marconi100," submitted to IEEE ICIT 2027.
```
