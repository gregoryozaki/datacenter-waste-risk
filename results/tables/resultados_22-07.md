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
