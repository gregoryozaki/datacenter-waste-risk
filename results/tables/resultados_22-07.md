# Validação em julho (22-07), gerador v2 sem alteração

- Nó-horas 683.651, 980 nós, 396.393 jobs; sem métricas de GPU 15,8% (junho: 26,6%)
- Rótulos reais: low 78,1 / moderate 20,9 / high 0,9 (junho: 79,5 / 19,6 / 0,9)

| Modelo | CV sint. | Real jun (22-06) | Real jul (22-07) |
|---|---|---|---|
| DecisionTree | 0.916 | 0.876 | 0.902 |
| LogisticRegression | 0.823 | 0.470 | 0.593 |
| RandomForest | 0.924 | 0.938 | 0.954 |
| HistGB | 0.927 | 0.909 | 0.926 |
| XGBoost | 0.927 | 0.930 | 0.945 |

RF jul: recall high 0.910, F1 high 0.933, acc 0.977, bal. acc 0.940.
Confusão RF jul: [[530639,3596,0],[11581,131365,249],[4,555,5662]]

# Regras vs. ML com telemetria degradada (rules_vs_ml.py), macro-F1 vs. rótulo da telemetria completa
Base: nó-horas com GPU completa (jun 497.925; jul 575.717)

| Cenário | Regras jun | RF jun | RF sem grupo jun | Regras jul | RF jul | RF sem grupo jul |
|---|---|---|---|---|---|---|
| Completa | 1.000 | 0.941 | | 1.000 | 0.954 | |
| Sem GPU | 0.365 | 0.337 | 0.708 | 0.361 | 0.344 | 0.741 |
| Sem escalonador | 0.284 | 0.570 | 0.538 | 0.285 | 0.568 | 0.501 |
| Sem IPMI | 0.971 | 0.927 | 0.944 | 0.978 | 0.944 | 0.954 |
| Ruído 5% | 0.966 | 0.932 | | 0.964 | 0.944 | |
| Ruído 10% | 0.858 | 0.910 | | 0.842 | 0.916 | |
| Ruído 20% | 0.703 | 0.843 | | 0.694 | 0.828 | |
