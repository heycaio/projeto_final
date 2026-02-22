from pathlib import Path

import pandas as pd
import streamlit as st
from joblib import load


DEFAULT_MODEL_PATH = Path("models/churn_pipeline.joblib")
DEFAULT_TARGET_COL = "churn"


def risk_band(p: float) -> str:
    # Faixas simples e explicáveis
    if p >= 0.70:
        return "Alto"
    if p >= 0.40:
        return "Médio"
    return "Baixo"


st.set_page_config(page_title="Churn Predictor (MVP)", layout="wide")

st.title("🔮 MVP — Predição de Churn")
st.write(
    "Faça upload de um CSV com as colunas de clientes e gere **probabilidade** e **classificação de risco** de churn."
)

with st.sidebar:
    st.header("Configuração")
    model_path = st.text_input("Caminho do modelo (.joblib)", value=str(DEFAULT_MODEL_PATH))
    threshold = st.slider("Threshold de classificação (churn=1)", min_value=0.05, max_value=0.95, value=0.50, step=0.05)
    target_col = st.text_input("Coluna alvo (se existir no CSV, será ignorada)", value=DEFAULT_TARGET_COL)

model_file = Path(model_path)
if not model_file.exists():
    st.warning("Modelo não encontrado. Rode primeiro: `python src/train.py --data data/churn_clean_dataset.csv --target churn`")
    st.stop()

pipe = load(model_file)

st.subheader("1) Upload do CSV")
uploaded = st.file_uploader("Selecione um arquivo CSV", type=["csv"])

if uploaded is None:
    st.info("Envie um CSV para começar.")
    st.stop()

df = pd.read_csv(uploaded)

st.subheader("2) Prévia dos dados")
st.dataframe(df.head(20), use_container_width=True)

X = df.drop(columns=[target_col]) if target_col in df.columns else df

if st.button("🚀 Gerar previsões", type="primary"):
    with st.spinner("Gerando previsões..."):
        if hasattr(pipe.named_steps["model"], "predict_proba"):
            proba = pipe.predict_proba(X)[:, 1]
        else:
            scores = pipe.decision_function(X)
            proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)

        pred = (proba >= threshold).astype(int)
        band = [risk_band(p) for p in proba]

        out = df.copy()
        out["churn_probability"] = proba
        out["churn_prediction"] = pred
        out["risk_band"] = band

    st.subheader("3) Resultados")
    c1, c2, c3 = st.columns(3)
    c1.metric("Linhas processadas", len(out))
    c2.metric("Preditos como churn (1)", int(out["churn_prediction"].sum()))
    c3.metric("Taxa prevista de churn", f"{(out['churn_prediction'].mean()*100):.1f}%")

    st.dataframe(out.head(50), use_container_width=True)

    st.subheader("4) Download")
    csv_bytes = out.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Baixar CSV com previsões",
        data=csv_bytes,
        file_name="churn_predictions.csv",
        mime="text/csv",
    )