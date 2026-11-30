# ICIT 2027 – Classificação de Risco de Desperdício em Datacenters de IA

Sessão-alvo: SS7 – AI-Enabled Applications and Digital Twins in Industry 4.0 and Beyond.

## Estrutura
- `data/raw/` – bases reais sem alteração (M100/Zenodo 7588815, Alibaba cluster-trace-gpu-v2020)
- `data/interim/` – dados reais extraídos e agregados por hora
- `data/synthetic/` – dataset sintético gerado por script
- `src/generator/` – gerador sintético e índice de risco (rótulo)
- `src/preprocessing/` – leitura e agregação das bases reais
- `src/models/` – treino, validação repetida, MDI, permutação, ablação, SHAP
- `src/evaluation/` – teste sintético→real e mudança de distribuição
- `notebooks/` – exploração
- `results/figures`, `results/tables` – saídas para o artigo
- `paper/` – LaTeX (template IEEE)
- `docs/` – metodologia, prompts antigos, decisões

## Instalação
    python -m venv .venv
    source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
# datacenter-waste-risk
