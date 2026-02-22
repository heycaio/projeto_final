import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump

from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


RANDOM_STATE = 42


def infer_feature_types(df: pd.DataFrame):
    cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = [c for c in df.columns if c not in cat_cols]
    return num_cols, cat_cols


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols, cat_cols = infer_feature_types(X)

    numeric = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )

    categorical = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric, num_cols),
            ("cat", categorical, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def evaluate_binary(y_true, y_proba, threshold: float = 0.5):
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Treino e validação do modelo de churn (Sprint 2).")
    parser.add_argument("--data", type=str, required=True, help="Caminho do CSV de treino.")
    parser.add_argument("--target", type=str, default="churn", help="Nome da coluna alvo (0/1).")
    parser.add_argument("--test_size", type=float, default=0.2, help="Proporção para teste.")
    parser.add_argument("--out_model", type=str, default="models/churn_pipeline.joblib", help="Caminho do modelo salvo.")
    parser.add_argument("--out_report", type=str, default="reports/metrics.json", help="Caminho do relatório JSON.")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {data_path}")

    df = pd.read_csv(data_path)

    if args.target not in df.columns:
        raise ValueError(f"Coluna alvo '{args.target}' não encontrada. Colunas: {df.columns.tolist()}")

    # Features / Target
    X = df.drop(columns=[args.target])
    y = df[args.target].astype(int)

    # Split estratificado
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=RANDOM_STATE,
        stratify=y
    )

    preprocessor = build_preprocessor(X_train)

    # Modelos candidatos (mantidos simples e reproduzíveis)
    candidates = {
        "logreg_balanced": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "random_forest_balanced": RandomForestClassifier(
            n_estimators=400,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "grad_boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }

    results = []
    best_name = None
    best_score = -np.inf
    best_pipeline = None

    # Critério de seleção:
    # - Prioriza Recall (churn=1)
    # - Em empate, escolhe maior F1
    # - Em empate, escolhe maior ROC-AUC
    for name, model in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", model),
            ]
        )

        pipe.fit(X_train, y_train)

        # Probabilidade (classe 1)
        if hasattr(pipe.named_steps["model"], "predict_proba"):
            y_proba = pipe.predict_proba(X_test)[:, 1]
        else:
            # fallback: decision_function -> sigmoid approx not applied; use min-max scaling for ROC-AUC
            scores = pipe.decision_function(X_test)
            y_proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)

        m = evaluate_binary(y_test.to_numpy(), y_proba, threshold=0.5)
        m["model"] = name

        # scoring composto para seleção
        composite = (m["recall"], m["f1"], m["roc_auc"])
        results.append(m)

        # comparar lexicograficamente
        if composite > (best_score if isinstance(best_score, tuple) else (-1, -1, -1)):
            best_score = composite
            best_name = name
            best_pipeline = pipe

    # Salvar pipeline do melhor modelo
    out_model = Path(args.out_model)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    dump(best_pipeline, out_model)

    # Salvar relatório
    out_report = Path(args.out_report)
    out_report.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "created_at": pd.Timestamp.utcnow().isoformat(),
        "data": str(data_path),
        "target": args.target,
        "test_size": args.test_size,
        "best_model": best_name,
        "metrics": results,
        "selection_rule": "max(recall) then max(f1) then max(roc_auc) @ threshold=0.5",
    }

    with out_report.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Também salva um CSV amigável
    metrics_df = pd.DataFrame(results).sort_values(["recall", "f1", "roc_auc"], ascending=False)
    metrics_df.to_csv(out_report.parent / "metrics_table.csv", index=False)

    print("✅ Treino finalizado")
    print(f"🏆 Melhor modelo: {best_name}")
    print(f"📦 Pipeline salvo em: {out_model}")
    print(f"📊 Relatório salvo em: {out_report}")
    print(f"📄 Tabela CSV: {out_report.parent / 'metrics_table.csv'}")


if __name__ == "__main__":
    main()