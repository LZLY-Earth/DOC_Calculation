# Coastal dissolved organic carbon calculation

This package predicts surface and subsurface dissolved organic carbon (DOC) with two fitted random forests and integrates concentration profiles to obtain DOC stock per square metre. Both models and a three-station example are included. No model training, external data downloads or path edits are required.

> **Download the complete package** from [Releases](https://github.com/julialzl0911/DOC_Calculation/releases/latest). Select `DOC_Calculation.zip` under **Assets**. The GitHub-generated source archives do not include the two fitted models.

## Quick start

Extract the entire archive to a writable folder. Open a terminal in the `DOC_Calculation` folder containing this README. Use a fresh Python environment. The example was tested with 64-bit Python 3.14 on Windows.

```bash
python -m pip install -r requirements.txt
python run_example.py
```

On systems where Python is invoked as `python3`, use that command on both lines. The installation requires access to the Python packages. Prediction runs offline on the CPU.

The script reads `example/features.csv`, loads both models from `models/`, computes the predictions and integrates each profile. It then compares the results with `example/expected.csv`. A successful run prints **PASS** and writes two files under `results/`. Rerunning the example replaces those two files.

| Station | Month | Surface DOC (µmol L⁻¹) | DOC at 5 m (µmol L⁻¹) | 0–5 m stock (g C m⁻²) |
|---|---|---:|---:|---:|
| STA_00518 | July | 172.047469 | 130.363960 | 9.072343 |
| STA_00528 | April | 144.690302 | 133.141260 | 8.334947 |
| STA_00534 | October | 108.832985 | 94.336649 | 6.095089 |

The example uses three paired station records from the study's held-out CoastDOM data (source worksheet rows 568/569, 598/599 and 622/623). Each station has a surface and a 5 m row. The reference concentrations are archived model predictions. The check tests numerical reproducibility. It does not estimate prediction skill against independent measurements. The integrated stocks cover only the upper 5 m.

## Run the two steps separately

```bash
python calculate_doc.py predict example/features.csv results/predictions.csv
python calculate_doc.py stock results/predictions.csv results/stocks.csv
```

**Prediction.** Use the exact column names in `example/features.csv`. Each row represents one depth. Repeat the same surface predictors within a profile. Match environmental variables to the station, sampling period and depth before running the code.

- `cell` and `month` identify one profile. Use unique identifiers if you have several profiles in a month.
- The surface model uses `chlor_a`, `nflh`, `adg_443`, `bbp_443`, `Kd_490`, `par`, `sst`, `SSS` and `MLD`.
- The profile model uses temperature, salinity, apparent oxygen utilization, density, nitrate, silicate and oxygen at the target depth and the surface. The corresponding WOA columns use the suffix `_surf` for surface values. `ETOPO1` is bottom depth in metres and `Depth(m)` is sample depth, positive downwards. Keep the predictor units and conventions of the source products.
- The program supplies predicted surface DOC to the profile forest. At 0 m, normalized DOC is exactly 1. Below the surface, the model wrapper applies the saved calibration once. Absolute DOC equals surface DOC multiplied by calibrated normalized DOC.

`results/predictions.csv` contains the identifiers, depth, surface DOC, dimensionless normalized DOC and absolute DOC. Both concentrations are in µmol L⁻¹.

**Integration.** The stock command can also read a CSV of measured concentrations with columns `cell,month,depth_m,DOC_umol_L`. Supply a 0 m row and at least one deeper row per profile. Depths must be unique. Keep explicit rows with blank concentrations for missing levels so the code can detect gaps. A missing interior value invalidates the integral. The program cannot detect a missing depth if its entire row is omitted.

For each adjacent depth pair, multiply the mean of the two concentrations by the depth interval and by 0.012. Sum the intervals to obtain g C m⁻². Integration stops at the deepest valid level, with no extrapolation to the seabed. The output `results/stocks.csv` contains one stock per cell and month. A blank stock indicates insufficient or discontinuous data.

For a separate analytical check, run `python calculate_doc.py test`. A profile of 120, 100 and 80 µmol L⁻¹ at 0, 5 and 10 m should yield 12.00 g C m⁻².

## Included models and troubleshooting

- `models/RF_DOC_model_compressed.joblib` contains the surface forest and ordered feature names.
- `models/rf_doc_norm_best_model_calibrated_compressed.joblib` contains the profile forest and calibration parameters.
- Keep `RF_DOCnorm_WOA_AutoTune_Output/` beside the Python scripts. The profile model needs its calibration class during loading.
- Use scikit-learn 1.8.0 as specified in `requirements.txt`. Only load trusted joblib files. If a model is missing, verify that both files were extracted under `models/`. The predict command also accepts `--models DIRECTORY` for an alternative trusted model location.
