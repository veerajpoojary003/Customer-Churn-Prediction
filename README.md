# Customer Churn Prediction

An end-to-end machine learning project that predicts customer churn on the Telco Customer Churn dataset, served through a **FastAPI** backend and an interactive **Streamlit** dashboard.

## Features

- **Automated ML Pipeline** (`run.py`): Data loading, validation, 80/20 train/test split, feature engineering, preprocessing, class balancing with SMOTE (training data only), model training, hyperparameter tuning, evaluation, and artifact persistence.
- **Model Comparison**: Trains and evaluates Logistic Regression, Decision Tree, Random Forest, and XGBoost, automatically selecting the best model by **ROC AUC**.
- **REST API** (`api/`): FastAPI service exposing real-time churn predictions and probabilities with Pydantic validation.
- **Interactive Dashboard** (`streamlit_app/`): Multi-page Streamlit app for exploring the dataset, running live predictions, comparing models, and viewing business insights.
- **Exploratory Notebooks** (`notebooks/`): Step-by-step data understanding and EDA.

## Dataset

- **Source file:** `data/raw/telco_churn.csv`
- **Size:** 7,043 rows × 21 columns (split into 5,634 train / 1,409 test rows)
- **Target:** `Churn` (`Yes` / `No`)

### Feature Engineering

Implemented in `src/features/feature_engineering.py`:
- Drops `customerID`
- Converts `TotalCharges` to numeric and imputes missing values with the median
- `TenureGroup`: Binned tenure (`0-12`, `13-24`, `25-48`, `48+`)
- `HasFamily`: Whether the customer has a `Partner` or `Dependents`
- `TotalServices`: Count of subscribed add-on/core services
- `ChargeCategory`: Binned `MonthlyCharges` (`Low`, `Medium`, `High`)

## Model Comparison

Evaluated on the held-out test set (metrics from `reports/metrics/metrics.json`). Random Forest and XGBoost are tuned using 5-fold `RandomizedSearchCV` (`n_iter=10`, scoring=`roc_auc`).

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(selected)* | 0.7381 | 0.5043 | **0.7888** | **0.6152** | **0.8398** |
| XGBoost | **0.7786** | **0.5838** | 0.5775 | 0.5806 | 0.8325 |
| Random Forest | 0.7700 | 0.5731 | 0.5241 | 0.5475 | 0.8229 |
| Decision Tree | 0.7331 | 0.4976 | 0.5508 | 0.5228 | 0.6747 |

### Sample Visuals

| Contract vs Churn | Logistic Regression ROC Curve |
| :---: | :---: |
| ![Contract vs Churn](reports/images/contract_vs_churn.png) | ![Logistic Regression ROC Curve](reports/images/Logistic%20Regression_roc_curve.png) |

Additional confusion matrices and ROC curves for all four models are saved in `reports/images/`.

## Project Structure

```text
Customer-Churn-Prediction/
├── api/                         # FastAPI backend
│   ├── main.py                  # App entry point
│   ├── routes.py                # / and /predict endpoints
│   ├── schemas.py               # Pydantic request model (CustomerData)
│   └── prediction_service.py    # Model loading & inference
├── config/
│   └── config.yaml              # Paths, target column, split config
├── data/
│   ├── raw/telco_churn.csv
│   └── processed/               # train.csv and test.csv
├── models/
│   ├── best_model.pkl           # Saved best estimator
│   └── preprocessor.pkl         # Fitted preprocessing pipeline
├── notebooks/
│   ├── 01_Data_Understanding.ipynb
│   └── 02_EDA.ipynb
├── reports/
│   ├── images/                  # Confusion matrices, ROC curves, EDA plots
│   └── metrics/                 # metrics.json & model_comparison.csv
├── src/
│   ├── data/                    # Loader, validation, train/test splitter
│   ├── features/                # Feature engineering & SMOTE handler
│   ├── models/                  # Training, evaluation, model saving
│   ├── pipeline/                # TrainingPipeline orchestration
│   ├── preprocessing/           # Preprocessing pipeline & scaling
│   ├── utils/                   # Constants, exceptions, helpers, logger
│   └── visualization/           # Plotting and dashboard chart helpers
├── streamlit_app/
│   ├── app.py                   # Streamlit entry point
│   └── pages/                   # Dataset, Prediction, Model Comparison, Business Insights
├── requirements.txt
└── run.py                       # End-to-end training script
```

## Setup & Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/veerajpoojary003/Customer-Churn-Prediction.git
   cd Customer-Churn-Prediction
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Train the Models

Run the full training pipeline (saves the best model, preprocessor, metrics, and evaluation plots):

```bash
python run.py
```

### 2. Start the FastAPI Backend

```bash
uvicorn api.main:app --reload
```

- API root: `http://127.0.0.1:8000`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### 3. Launch the Streamlit Dashboard

In a second terminal (with the FastAPI server running so the Prediction page can reach `http://127.0.0.1:8000/predict`):

```bash
streamlit run streamlit_app/app.py
```

## API Reference

### `GET /`

Health check endpoint.

**Response:**
```json
{
  "message": "Customer Churn Prediction API is Running"
}
```

### `POST /predict`

Predicts churn probability for a single customer.

**Request Body:**
```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 79.85,
  "TotalCharges": 958.2
}
```

**Response:**
```json
{
  "Prediction": "Yes",
  "Probability": 0.7812
}
```

## Tech Stack

- **Data & ML:** NumPy, Pandas, SciPy, scikit-learn, imbalanced-learn (SMOTE), XGBoost, LightGBM, CatBoost, Joblib, SHAP
- **Visualization:** Matplotlib, Seaborn, Plotly
- **API & Frontend:** FastAPI, Uvicorn, Pydantic, Streamlit
- **Configuration & Notebooks:** PyYAML, python-dotenv, Jupyter

## License

This project is open source and available for educational and portfolio use.
