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

# IC 95% no real, bootstrap por nó (1000 reamostras, bootstrap_ci.py)

| Modelo | macro-F1 jun | F1 high jun | macro-F1 jul | F1 high jul |
|---|---|---|---|---|
| DecisionTree | 0.876 [0.866, 0.885] | 0.761 [0.736, 0.784] | 0.902 [0.896, 0.908] | 0.770 [0.752, 0.786] |
| LogisticRegression | 0.470 [0.457, 0.483] | 0.309 [0.295, 0.322] | 0.593 [0.587, 0.599] | 0.388 [0.376, 0.401] |
| RandomForest | 0.938 [0.929, 0.945] | 0.928 [0.903, 0.945] | 0.954 [0.950, 0.958] | 0.933 [0.922, 0.944] |
| HistGB | 0.909 [0.900, 0.915] | 0.841 [0.819, 0.859] | 0.926 [0.922, 0.930] | 0.858 [0.848, 0.868] |
| XGBoost | 0.930 [0.921, 0.937] | 0.881 [0.857, 0.897] | 0.945 [0.941, 0.949] | 0.884 [0.873, 0.893] |
