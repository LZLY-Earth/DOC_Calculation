"""Verify the bundled DOC models and the 0–5 m integration on three stations."""
from pathlib import Path

import numpy as np
import pandas as pd

from calculate_doc import predict_doc, stock_table
from profile_normdoc_model import DEFAULT_MODEL_PATH as PROFILE
from surface_doc_model import DEFAULT_MODEL_PATH as SURFACE

ROOT = Path(__file__).resolve().parent


def main():
    for path in (SURFACE, PROFILE):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name}. Extract the entire archive including models/.")
    features = pd.read_csv(ROOT / "example/features.csv")
    print("Running the surface and profile models...", flush=True)
    predictions = predict_doc(features)
    stocks = stock_table(predictions)
    keys = ["cell", "month"]
    wide = predictions.pivot(index=keys, columns="depth_m", values="DOC_umol_L")
    wide = wide.rename(columns={0: "surface_DOC_umol_L", 5: "DOC_5m_umol_L"})
    summary = wide.join(stocks.set_index(keys)).rename(columns={"stock_gC_m2": "stock_0_5m_gC_m2"})
    expected = pd.read_csv(ROOT / "example/expected.csv").set_index(keys).sort_index()
    pd.testing.assert_index_equal(summary.index, expected.index)
    np.testing.assert_allclose(summary[expected.columns], expected, rtol=1e-7, atol=1e-6)
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    predictions.to_csv(folder / "predictions.csv", index=False)
    stocks.to_csv(folder / "stocks.csv", index=False)
    print(summary.reset_index().to_string(index=False))
    print("PASS  All three stations match the reference predictions and 0-5 m stocks.")
    print(f"Results saved in {folder}")


if __name__ == "__main__":
    main()
