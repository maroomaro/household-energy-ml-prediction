# Household Electricity Consumption Prediction & Driver Analysis (100K Households)

Predictive regression and manual feature-ablation study estimating monthly household electricity consumption (`consumo_kwh`) across **100,000 residential records** (70,000 labeled training observations and 30,000 inference households) using 10 structural, environmental, and behavioral features.

## Executive Summary & Results
- **Winning Model:** **Polynomial Regression** selected after comparative validation against Decision Tree and K-Nearest Neighbors (KNN) regressors.
- **Generalization Performance:** Achieved **$R^2 = 0.869$** on the held-out test set (vs. $R^2 = 0.880$ on training data, confirming near-zero overfitting), with **RMSE = 56.5 kWh** and **MAE = 41.1 kWh** against a ~320 kWh baseline mean.
- **Residual Diagnostics:** Unbiased error distribution centered at **$-0.11\text{ kWh}$**, confirming no systematic over- or under-prediction across household profiles.
- **Production Inference Hygiene:** Cleaned missing, atypical, and outlier values across the 30,000-row inference dataset while preserving strict row order and zero row loss (`consumos_estimados.csv`).

## Methodology & Workflow
1. **Exploratory Data Analysis & Splitting:** Analyzed distributions and correlations across 70,000 labeled observations before partitioning into dedicated training, validation, and held-out test sets.
2. **Data Cleaning & Feature Scaling:** Resolved invalid/missing entries and standardized numerical features without data leakage.
3. **Model Benchmarking:** Trained and tuned Polynomial Regression, Decision Tree, and KNN models on validation data without black-box ensembles or automated pipeline abstractions.
4. **Held-Out Test Evaluation:** Retrained the winning Polynomial Regression architecture on the combined development set (training + validation) and evaluated once on unseen test data.
5. **Manual Ablation Feature Importance:** Performed leave-one-feature-out retraining (removing one predictor at a time and measuring exact $R^2$ degradation) to rank the strongest drivers of residential electricity demand.

## Feature Set (10 Predictors)
| Feature | Description |
| :--- | :--- |
| `area_util` | Usable floor area ($m^2$) |
| `numero_residentes` | Number of household residents |
| `idade_habitacao` | Age of dwelling (years) |
| `nivel_isolamento` | Thermal insulation rating (`1` = very good to `4` = poor) |
| `temperatura_media_exterior` | Average outdoor temperature during the 30-day period (°C) |
| `horas_presenca_diaria` | Average daily hours with at least one occupant at home |
| `numero_eletrodomesticos` | Count of major household appliances |
| `aquecimento_eletrico` | Electric heating indicator (`0` = no, `1` = yes) |
| `ar_condicionado` | Air conditioning indicator (`0` = no, `1` = yes) |
| `agua_quente_eletrica` | Electric domestic hot water indicator (`0` = no, `1` = yes) |

## Repository Structure
- `solucao.ipynb` — Complete Jupyter Notebook containing EDA, preprocessing, model comparison, test diagnostics, and ablation charts
- `consumos_estimados.csv` — 30,000 monthly household consumption predictions (kWh)
- `dataset.csv` — 70,000 labeled training observations
- `just_features.csv` — 30,000 unlabeled inference observations

## Tech Stack
- **Language & Libraries:** Python, NumPy, Pandas, Scikit-learn, Matplotlib / Seaborn