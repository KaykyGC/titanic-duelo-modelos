# Projeto Duelo de Modelos — Previsão de Sobrevivência no Titanic

Projeto final de parceria, aplicando as técnicas estudadas ao longo do curso (combinação de modelos, otimização de hiperparâmetros, validação cruzada, padronização de dados) para prever a sobrevivência de passageiros do Titanic.

## 1. Coleta de Dados

Os dados utilizados são o conjunto público da competição [Titanic - Machine Learning from Disaster](https://www.kaggle.com/c/titanic), composto por:

- **train.csv**: 891 passageiros, com a variável alvo `Survived` (0 = não sobreviveu, 1 = sobreviveu).
- **test.csv**: 418 passageiros, sem a variável alvo (usado para submissão no Kaggle).

**Variáveis disponíveis**: `Pclass` (classe), `Sex`, `Age`, `SibSp` (irmãos/cônjuge a bordo), `Parch` (pais/filhos a bordo), `Fare` (tarifa), `Embarked` (porto de embarque), `Name`, `Ticket`, `Cabin`.

**Qualidade dos dados**: identificados valores nulos em `Age` (177 registros), `Cabin` (687 registros, descartada por excesso de ausência) e `Embarked` (2 registros).

Abaixo, a taxa de sobrevivência observada por classe e sexo, que já indica os dois fatores mais determinantes do desfecho:

![Sobrevivência por classe e sexo](images/sobrevivencia_classe_sexo.png)

## 2. Modelagem

### Engenharia de atributos
- Extração do título (`Title`) a partir do nome (Mr, Mrs, Miss, Master, Rare), que captura sinais de idade, sexo e status social não presentes diretamente nas colunas originais.
- Criação de `FamilySize` (SibSp + Parch + 1) e `IsAlone`, para capturar o efeito do tamanho do grupo familiar na sobrevivência.
- Imputação de `Age` pela mediana por título, `Embarked` pela moda e `Fare` pela mediana.
- Discretização (`binning`) de `Age` e `Fare` em faixas, reduzindo ruído e outliers.

### Pré-processamento
- Codificação de variáveis categóricas (`Sex`, `Embarked`, `Title`) com `LabelEncoder`.
- Padronização de todas as variáveis com `StandardScaler`.

### Modelo escolhido
**Random Forest**, otimizado via `GridSearchCV` sobre `n_estimators`, `max_depth`, `min_samples_split` e `min_samples_leaf`, com validação cruzada estratificada de 5 folds (`StratifiedKFold`) — tanto na busca de hiperparâmetros quanto na validação final.

**Melhores hiperparâmetros encontrados**: `max_depth=None`, `min_samples_leaf=2`, `min_samples_split=2`, `n_estimators=400`.

Resultado da validação cruzada por fold:

![Cross-validation](images/cross_validation_scores.png)

Avaliação final em conjunto de hold-out (20% dos dados de treino, nunca usados na otimização):

![Matriz de confusão](images/matriz_confusao.png)

Importância de cada variável no modelo final:

![Feature importance](images/feature_importance.png)

## 3. Conclusões

- **Acurácia média em validação cruzada (5-fold)**: 82,7% (±1,3 p.p.)
- **Acurácia em hold-out**: 81,0%
- **Precisão/Recall**: o modelo tem melhor recall para não sobreviventes (0,90) do que para sobreviventes (0,67), refletindo o desbalanceamento moderado da base (~62% não sobreviveram) e a dificuldade maior em identificar todos os casos positivos.
- **Variáveis mais relevantes**: `Sex` (31%), `Title` (17%) e `Pclass` (15%) concentram mais da metade da importância do modelo — confirmando o padrão histórico "mulheres, crianças e passageiros de 1ª classe primeiro" como o principal determinante de sobrevivência.
- **Próximos passos possíveis**: testar ensembles combinando Random Forest com XGBoost e SVM (stacking), explorar features de `Ticket`/`Cabin` (grupo de cabine), e aplicar SMOTE para melhorar o recall da classe minoritária (sobreviventes).

## Estrutura do repositório

```
.
├── README.md
├── notebook_titanic.ipynb
├── submission.csv
└── images/
    ├── sobrevivencia_classe_sexo.png
    ├── cross_validation_scores.png
    ├── matriz_confusao.png
    └── feature_importance.png
```
