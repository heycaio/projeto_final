import os
from pathlib import Path
import json
from typing import Optional

import pandas as pd
import streamlit as st
from joblib import load
from PIL import Image


DEFAULT_MODEL_PATH = Path("models/churn_pipeline.joblib")
DEFAULT_META_PATH = Path("models/metadata.json")
DEFAULT_REPORT_PATH = Path("reports/metrics.json")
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
st.write("Upload de CSV → previsão automatizada de risco de churn + página de métricas do modelo.")

with st.sidebar:
    st.header("Configuração")
    page = st.radio("Navegação", ["Predição", "Métricas do Modelo"], index=0)
    model_path = st.text_input("Caminho do modelo (.joblib)", value=str(DEFAULT_MODEL_PATH))
    meta_path = st.text_input("Caminho do metadata (JSON)", value=str(DEFAULT_META_PATH))
    report_path = st.text_input("Caminho do relatório de treino (JSON)", value=str(DEFAULT_REPORT_PATH))
    threshold = st.slider("Threshold de classificação (churn=1)", min_value=0.05, max_value=0.95, value=0.50, step=0.05)
    target_col = st.text_input("Coluna alvo (se existir no CSV, será ignorada)", value=DEFAULT_TARGET_COL)

model_file = Path(model_path)
if not model_file.exists():
    st.warning("Modelo não encontrado. Rode primeiro: `python src/train.py --data data/churn_clean_dataset.csv --target churn`")
    st.stop()

pipe = load(model_file)

meta_file = Path(meta_path)
metadata = None
if meta_file.exists():
    try:
        metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    except Exception:
        metadata = None


def _required_cols():
    if isinstance(metadata, dict) and "required_columns" in metadata:
        return list(metadata["required_columns"])
    return None


def _recommended_threshold() -> Optional[float]:
    if isinstance(metadata, dict) and "recommended_threshold" in metadata:
        try:
            return float(metadata["recommended_threshold"])
        except Exception:
            return None
    return None


if page == "Métricas do Modelo":
    st.subheader("📊 Métricas do Modelo")

    rpt_file = Path(report_path)
    if not rpt_file.exists():
        st.warning("Relatório não encontrado. Rode o treino novamente para gerar os artefatos em `reports/`.")
        st.stop()

    report = json.loads(rpt_file.read_text(encoding="utf-8"))
    c1, c2, c3 = st.columns(3)
    c1.metric("Melhor modelo", report.get("best_model", "-"))
    c2.metric("Target", report.get("target", "-"))
    rec_thr = _recommended_threshold()
    c3.metric("Threshold recomendado", f"{rec_thr:.2f}" if rec_thr is not None else "-")

    st.markdown("### Tabela de modelos (comparação)")
    metrics_table = pd.DataFrame(report.get("metrics", []))
    if not metrics_table.empty:
        st.dataframe(metrics_table.sort_values(["recall", "f1", "roc_auc"], ascending=False), use_container_width=True)
    else:
        st.info("Sem tabela de métricas no relatório.")

    st.markdown("### Avaliação do melhor modelo")
    eval_block = report.get("best_model_eval", {})
    colA, colB = st.columns(2)
    with colA:
        st.markdown("**Threshold 0.50**")
        st.json(eval_block.get("threshold_0_5", {}))
    with colB:
        st.markdown("**Melhor threshold (sweep)**")
        st.json(eval_block.get("best_threshold", {}))

    st.markdown("### Artefatos (imagens)")
    img_paths = [
        ("Matriz de confusão (0.50)", Path("reports/confusion_matrix_threshold_0_5.png")),
        ("Matriz de confusão (melhor threshold)", Path("reports/confusion_matrix_best_threshold.png")),
        ("Curva ROC", Path("reports/roc_curve.png")),
        ("Importância de features", Path("reports/feature_importance.png")),
    ]
    for title, p in img_paths:
        if p.exists():
            st.markdown(f"**{title}**")
            st.image(str(p), use_container_width=True)

    st.markdown("### Downloads")
    if Path("reports/metrics_table.csv").exists():
        st.download_button(
            "⬇️ Baixar metrics_table.csv",
            data=Path("reports/metrics_table.csv").read_bytes(),
            file_name="metrics_table.csv",
            mime="text/csv",
        )
    st.download_button(
        "⬇️ Baixar metrics.json",
        data=rpt_file.read_bytes(),
        file_name="metrics.json",
        mime="application/json",
    )

    st.stop()

st.subheader("1) Upload do CSV")
uploaded = st.file_uploader("Selecione um arquivo CSV", type=["csv"])

if uploaded is None:
    st.info("Envie um CSV para começar.")
    st.stop()

df = pd.read_csv(uploaded)

st.subheader("2) Prévia dos dados")
st.dataframe(df.head(20), use_container_width=True)

required = _required_cols()
if required:
    # Validação de colunas (Sprint 3)
    incoming_cols = set(df.columns)
    missing = [c for c in required if c not in incoming_cols]
    if missing:
        st.error("O CSV enviado não contém todas as colunas necessárias para inferência.")
        st.write("**Colunas ausentes:**", missing)
        st.write("**Colunas esperadas:**", required)
        st.stop()

    # se a coluna alvo existir, ignorar
    if target_col in df.columns and target_col in required:
        pass
    # manter apenas colunas necessárias, na ordem do treino
    X = df[required].copy()
else:
    # fallback: comportamento antigo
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

    st.subheader("📊 Visualizações do Relatório")

    reports_dir = "reports"

    # nomes padrão gerados no Sprint 3
    report_images = [
        "confusion_matrix_threshold_0_5.png",
        "confusion_matrix_best_threshold.png",
        "roc_curve.png",
        "feature_importance.png",
    ]

    # Exibe em ordem (se existir)
    for img_name in report_images:
        img_path = os.path.join(reports_dir, img_name)
        if os.path.exists(img_path):
            st.image(Image.open(img_path), caption=img_name, use_container_width=True)
        else:
            st.info(f"Imagem ainda não gerada: {img_name}")

    st.subheader("4) Download")
    csv_bytes = out.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Baixar CSV com previsões",
        data=csv_bytes,
        file_name="churn_predictions.csv",
        mime="text/csv",
    )