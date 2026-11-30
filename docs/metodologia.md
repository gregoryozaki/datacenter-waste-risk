# Metodologia (rascunho)
1. Base real-alvo: M100 (Zenodo 7588815). Alibaba GPU 2020 opcional.
2. Atributos: somente os observáveis no M100 (+ contexto ambiental externo).
3. Rótulo: índice de risco explícito em fórmula, aplicável ao sintético e ao real.
4. Gerador sintético por script (~10k), calibrado com estatísticas do M100.
5. Treino no sintético: classificadores, validação repetida, MDI, permutação, ablação, SHAP.
6. Teste no M100 real rotulado pelo índice; comparação com modelo treinado no real.
7. Extras: mudança de distribuição, explicação por instância, monitoramento horário (gêmeo digital).
