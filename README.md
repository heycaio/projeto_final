# Churn - Sprint 2 (Model + MVP Streamlit)

Este projeto contém:
- Treinamento e validação de um modelo preditivo de churn com pipeline completo (pré-processamento + modelo).
- MVP em Streamlit para upload de CSV e geração de previsões (score e classificação de risco).

## Estrutura
- `data/` dataset de exemplo (churn_clean_dataset.csv)
- `src/train.py` treino + avaliação + salvamento do pipeline
- `src/predict.py` predição em lote via CLI
- `models/` artefatos gerados (pipeline.joblib)
- `reports/` métricas e relatórios
- `app/streamlit_app.py` MVP

## Requisitos
Python 3.10+ (recomendado)

## Como rodar

### 1) Instalar dependências
```bash
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
# .venv\Scripts\activate  # Windows

pip install -r requirements.txt
```

### 2) Treinar o modelo
```bash
python src/train.py --data data/churn_clean_dataset.csv --target churn
```

Isso vai gerar:
- `models/churn_pipeline.joblib`
- `reports/metrics.json`
- `reports/metrics_table.csv`

### 3) Rodar o MVP (Streamlit)
```bash
streamlit run app/streamlit_app.py
```

### 4) Predição em lote (CLI)
```bash
python src/predict.py --model models/churn_pipeline.joblib --input data/churn_clean_dataset.csv --output reports/predictions.csv
```

## Formato esperado do CSV de entrada
O CSV deve conter as **mesmas colunas de features** usadas no treino.  
A coluna alvo (`churn`) pode estar presente ou não (no MVP ela é ignorada se existir).