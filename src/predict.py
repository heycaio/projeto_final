import argparse
from pathlib import Path

import pandas as pd
from joblib import load


def main():
    parser = argparse.ArgumentParser(description="Predição em lote para churn (pipeline salvo).")
    parser.add_argument("--model", type=str, required=True, help="Caminho do pipeline .joblib")
    parser.add_argument("--input", type=str, required=True, help="CSV de entrada")
    parser.add_argument("--output", type=str, required=True, help="CSV de saída com previsões")
    parser.add_argument("--target", type=str, default="churn", help="Se existir no input, será ignorado.")
    args = parser.parse_args()

    model_path = Path(args.model)
    in_path = Path(args.input)
    out_path = Path(args.output)

    if not model_path.exists():
        raise FileNotFoundError(f"Modelo não encontrado: {model_path}")
    if not in_path.exists():
        raise FileNotFoundError(f"CSV não encontrado: {in_path}")

    pipe = load(model_path)
    df = pd.read_csv(in_path)

    if args.target in df.columns:
        X = df.drop(columns=[args.target])
    else:
        X = df

    # Probabilidade de churn
    if hasattr(pipe.named_steps["model"], "predict_proba"):
        proba = pipe.predict_proba(X)[:, 1]
    else:
        scores = pipe.decision_function(X)
        proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)

    pred = (proba >= 0.5).astype(int)

    out = df.copy()
    out["churn_probability"] = proba
    out["churn_prediction"] = pred

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    print(f"✅ Predições salvas em: {out_path}")


if __name__ == "__main__":
    main()