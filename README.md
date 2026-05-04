# House Price Prediction System

An interactive Streamlit dashboard for house price prediction with automated feature engineering, stacking ensemble models, SHAP-based explainability, and comprehensive PDF reporting.

## Features

- **CSV Upload or Demo Data** - Upload your own dataset or use the built-in Ames Housing dataset
- **Automated Preprocessing** - Handles missing values, outlier removal, encoding, scaling
- **Domain Feature Engineering** - Creates TotalSF, HouseAge, TotalBath, TotalPorchSF, and binary flags
- **Feature Selection** - LassoCV or RFECV with automatic comparison
- **6 Base Models** - LinearRegression, RidgeCV, LassoCV, RandomForest, XGBoost, LightGBM
- **Stacking Ensemble** - Combines best base models with RidgeCV meta-learner
- **Interactive Price Estimator** - Dynamic form with Pydantic input validation
- **SHAP Explainability** - Waterfall, force, beeswarm plots and partial dependence
- **PDF Report Generation** - Comprehensive report with leaderboard, insights, and plots

## Project Structure

```
hsp/
├── app.py                  # Main Streamlit dashboard (4 tabs)
├── preprocessing.py        # Data cleaning, ColumnTransformer, encoding
├── feature_engineering.py  # Custom sklearn transformers
├── train.py                # Model training, stacking, evaluation
├── explainability.py       # SHAP plots, partial dependence
├── validator.py            # Pydantic dynamic input validation
├── report.py               # PDF report generation
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── data/                   # Place ames.csv or train.csv here for demo mode
```

## Installation

1. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate    # Linux/Mac
   venv\Scripts\activate       # Windows
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. (Optional) Place the Ames Housing dataset in `data/ames.csv` or `data/train.csv` for demo mode.

## Usage

### Start the Dashboard

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

### Tab 1: Train & Evaluate

1. Upload a CSV file using the file uploader, or click "Use Demo Dataset"
2. Review and adjust column mapping (target, numeric, categorical)
3. Configure pipeline options:
   - Remove outliers (IQR filter)
   - Log transform target/skewed features
   - Enable interaction features
   - Choose feature selection method (LassoCV, RFECV, or none)
   - Toggle stacking ensemble
4. Click "Run Training"
5. View results:
   - Data preview and missing values heatmap
   - Feature correlation with target
   - Model leaderboard sorted by RMSE
   - Cross-validation boxplots
   - Actual vs predicted scatter, residual plots
   - Feature importance chart
6. Download trained pipeline and models

### Tab 2: Price Estimator

1. After training, input property details in the generated form
2. Fields are validated against Pydantic constraints (ranges, integer checks)
3. Click "Estimate Price" to get the prediction
4. View individual model predictions and ensemble result
5. Prediction range indicates uncertainty

### Tab 3: Explainability

1. Select a validation sample index
2. View SHAP waterfall plot (feature contributions for that prediction)
3. View SHAP force plot (visual impact flow)
4. View global SHAP summary (beeswarm) and bar plot
5. Interactive partial dependence plots for top 3 features

### Tab 4: Model Report

1. Review training summary statistics and leaderboard preview
2. Click "Download PDF Report" to generate a comprehensive report containing:
   - Dataset statistics
   - Selected features list
   - Model comparison leaderboard
   - Feature importance rankings
   - Residual analysis plots
   - SHAP summary visualization
   - Pipeline configuration details

## Dataset Requirements

Your CSV should contain:
- A target column (e.g., `SalePrice`, `Price`)
- Numeric features (areas, counts, years)
- Categorical features (neighborhood, condition, etc.)

The pipeline automatically detects column types and handles:
- Missing values (median for numeric, "None" for categorical)
- Skewed features (optional log transform)
- Rare categories (combined into "Other")
- Quality/condition columns (ordinal encoded)
- Nominal categories (one-hot encoded)

## Custom Expressions

You can define custom arithmetic features via the UI expression builder. Example:
```
LotArea / GrLivArea
TotalBsmtSF + 1stFlrSF
```

These are evaluated as Python expressions using column names as variables.

## Model Persistence

Trained artifacts are saved to a temporary directory and can be downloaded:
- `pipeline.pkl` - Full preprocessing pipeline
- `base_models.pkl` - Dictionary of individual base models
- `ensemble_model.pkl` - Stacking ensemble model

## Dependencies

| Library | Purpose |
|---------|---------|
| pandas, numpy | Data manipulation |
| scikit-learn | Preprocessing, modeling, feature selection |
| xgboost, lightgbm | Gradient boosting models |
| shap | Model interpretation |
| streamlit | Dashboard framework |
| plotly, matplotlib, seaborn | Visualization |
| pydantic | Input validation |
| fpdf | PDF report generation |
| joblib | Model persistence |

## Extending to Other Datasets

The pipeline is designed to be generic. To use with a different regression dataset:

1. Upload your CSV via the dashboard
2. Map columns using the dropdown selectors
3. Disable Ames-specific feature engineering if columns don't match
4. Use custom expression builder for domain-specific features
5. The rest of the pipeline (preprocessing, training, explanation) works automatically
