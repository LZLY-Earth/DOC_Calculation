"""Compute coastal surface DOC, profile DOC and vertically integrated DOC stock.

Usage from the code directory
    python run_example.py
    python calculate_doc.py predict features.csv predictions.csv
    python calculate_doc.py stock profiles.csv stocks.csv
    python calculate_doc.py test

Prediction requires pandas, NumPy, joblib and scikit-learn 1.8.0. Use only
trusted fitted joblib files. Both models are bundled in the models subdirectory.
Supply --models DIRECTORY to select another model directory.

For predict, each CSV row pairs surface and subsurface predictors at the same
location and time. Repeat the same surface inputs for each depth. Include
Depth(m) and the predictors in the saved feature lists. Optional cell and
month columns are preserved. For stock, provide cell, month, depth_m and
DOC_umol_L with one row per sampled level, including the surface.
"""
import argparse
from pathlib import Path
import numpy as np


def integrate_stock(depth_m, doc_umol_l):
    """Trapezoidal stock in g C m^-2 through the deepest sampled level.

    Supply a complete profile on its sampled depth grid. Missing interior
    values invalidate the profile. No extrapolation to the seabed is applied.
    """
    z, c = np.asarray(depth_m, dtype=float), np.asarray(doc_umol_l, dtype=float)
    if z.ndim != 1 or c.shape != z.shape or not len(z):
        raise ValueError("Supply equal-length, nonempty depth and concentration vectors.")
    if not np.isfinite(z).all() or z[0] != 0 or np.any(np.diff(z) <= 0):
        raise ValueError("Depths must increase strictly from zero.")
    valid = np.flatnonzero(np.isfinite(c) & (c > 0))
    if len(valid) < 2 or valid[-1] + 1 != len(valid):
        return np.nan
    z, c = z[valid], c[valid]
    # One micromole C per litre corresponds to 0.012 g C per cubic metre.
    return 0.012 * np.sum(np.diff(z) * (c[:-1] + c[1:]) / 2)


def predict_doc(data, models=None):
    """Predict surface and absolute profile DOC in micromoles per litre."""
    from surface_doc_model import predict_surface_doc, DEFAULT_MODEL_PATH as surface_path
    from profile_normdoc_model import predict_profile_normdoc, DEFAULT_MODEL_PATH as profile_path
    if models is not None:
        surface_path = Path(models) / surface_path.name
        profile_path = Path(models) / profile_path.name
    depth = data["Depth(m)"].to_numpy(dtype=float)
    if not np.isfinite(depth).all() or (depth < 0).any():
        raise ValueError("Depth(m) must be finite and nonnegative.")
    surface = predict_surface_doc(data, surface_path)
    normalized = np.ones(len(data))
    deep = depth > 0
    if deep.any():
        normalized[deep] = predict_profile_normdoc(data.loc[deep], surface[deep], profile_path)
    result = data[[k for k in ("cell", "month", "surface_row", "profile_row") if k in data]].copy()
    result["depth_m"] = depth
    result["surface_DOC_umol_L"] = surface
    result["normDOC"] = normalized
    result["DOC_umol_L"] = normalized * surface
    return result


def stock_table(data):
    """Integrate one surface-to-depth profile per cell and month."""
    import pandas as pd
    keys = ["cell", "month"]
    if data[keys].isna().any().any():
        raise ValueError("A cell or month identifier is missing.")
    rows = []
    for (cell, month), profile in data.groupby(keys, sort=False):
        profile = profile.sort_values("depth_m")
        value = integrate_stock(profile.depth_m, profile.DOC_umol_L)
        rows.append([cell, month, value])
    return pd.DataFrame(rows, columns=keys + ["stock_gC_m2"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("test", help="Run a small integration example with NumPy only.")
    for name in ("predict", "stock"):
        command = actions.add_parser(name)
        command.add_argument("input", type=Path)
        command.add_argument("output", type=Path)
        if name == "predict":
            command.add_argument("--models", type=Path)
    args = parser.parse_args()
    if args.action == "test":
        value = integrate_stock([0, 5, 10], [120, 100, 80])
        np.testing.assert_allclose(value, 12.0)
        print(f"PASS  DOC stock = {value:.2f} g C m^-2")
        return
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose an output path distinct from the input.")
    import pandas as pd
    data = pd.read_csv(args.input)
    if args.action == "predict":
        result = predict_doc(data, args.models)
    else:
        result = stock_table(data)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
