# 🏠 Smart Home Energy Usage Consumption Prediction
**DeepFabric Analytics Engineer – Round 1 Assessment**

## 🎯 1. Business Objective

Develop an end-to-end analytics and machine learning solution to predict household energy consumption for **Appliances** and **Lights**. The project covers data preparation, exploratory analysis, feature engineering, predictive modelling, evaluation, business insights, and API deployment.

## 📊 2. Dataset & Data Preparation

The dataset contains **19,735 observations** recorded at 10-minute intervals over approximately 4.5 months.

**To reproduce the project:** Download the supplied `energydata_complete.csv` dataset and place it inside the `data/` folder before running the notebook.

- **Targets:** `Appliances`, `lights`
- **Features:** Indoor temperature and humidity sensors, outdoor weather conditions, pressure, wind speed, visibility, and timestamps.
- Parsed timestamps and verified chronological ordering.
- Checked missing values, duplicate records, duplicate timestamps, and interval consistency.
- No missing values or duplicate records were identified.
- Investigated extreme consumption values and retained potential genuine usage peaks.
- Excluded `rv1` and `rv2` due to negligible predictive relationships with the targets.

## 🔍 3. Exploratory Data Analysis – Key Findings

- **Appliances:** Variable consumption with occasional high-usage peaks and noticeable daily patterns.
- **Lights:** Zero-heavy consumption, with increased activity during morning and evening hours, particularly around 8 PM.
- **Time patterns:** Time-of-day features provide useful predictive information, especially for Lights.
- **Environmental factors:** Individual sensor correlations with consumption are generally weak.
- **Noise variables:** `rv1` and `rv2` were not useful predictive features.

## ⚙️ 4. Feature Engineering & Modelling

Engineered:
- Cyclical hour, day-of-week, and month features using sine and cosine transformations.
- Weekend indicator.
- Lag features (1, 3, and 6 intervals).
- Rolling averages (previous 3 and 6 observations).

**Chronological data split (70:15:15):**

| Split | Records |
|---|---:|
| Training | 13,814 |
| Validation | 2,960 |
| Testing | 2,961 |

Multiple models were compared against a mean baseline using validation MAE and RMSE.

**Models Compared:**
- `DummyRegressor` – Mean baseline model
- `RandomForestRegressor`
- `ExtraTreesRegressor`
- `HistGradientBoostingRegressor`

**Selected models:**

| Target | Final model |
|---|---|
| Appliances | HistGradientBoostingRegressor |
| Lights | ExtraTreesRegressor |

Final models were trained on combined training and validation data and evaluated on the held-out test set.

## 📈 5. Final Test Performance

| Target | Model MAE | Baseline MAE | Model RMSE | Baseline RMSE |
|---|---:|---:|---:|---:|
| Appliances | **30.190** | 52.398 | **60.996** | 90.878 |
| Lights | **3.116** | 5.136 | **4.154** | 6.260 |

Both models outperform the mean baseline on the unseen test data across MAE and RMSE.

## 💡 6. Business Insights & Recommendations

| Finding | Recommendation |
|---|---|
| Appliances consumption has occasional high peaks. | Monitor recurring high-consumption periods. |
| Lights usage follows time-of-day patterns. | Consider schedule-aware lighting controls. |
| Recent consumption history improves predictions. | Use updated readings in rolling prediction workflows. |
| Environmental conditions vary over time. | Monitor performance across seasons and retrain when necessary. |
| Noise variables provide negligible predictive value. | Exclude irrelevant variables from the feature set. |

Lighting usage appears more schedule/time-driven than driven by individual environmental sensor readings. This is an observed association, not proof of causation.

## 🚀 7. FastAPI Deployment

Deployed both trained models through a **FastAPI REST API**.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API health check |
| POST | `/predict` | Returns both energy predictions |

**Run locally:**

```bash
pip install -r requirements.txt
uvicorn api.main:app --reload
```

**API documentation:** `http://127.0.0.1:8000/docs`

The prediction endpoint accepts a JSON `features` object containing all 42 engineered model inputs.

**Example response:**

```json
{
  "Appliances_prediction": 55.94,
  "Lights_prediction": 0.01
}
```

## ⚠️ 8. Assumptions & Limitations

- The dataset covers approximately 4.5 months and may not represent all seasons or households.
- Predictions use **rolling one-step-ahead inference**, requiring previous actual consumption readings to calculate lag and rolling features.
- The API expects all 42 engineered features from the caller.
- High appliance consumption peaks remain challenging to predict precisely.
- Model relationships are predictive, not causal.

## 🛠️ 9. Reproducibility & Technology Stack

Run `notebooks/energy_analysis.ipynb` to reproduce the analysis and modelling workflow.

**Project structure:**

```text
├── api/main.py
├── data/
├── models/
│   ├── appliances_model.pkl
│   └── lights_model.pkl
├── notebooks/energy_analysis.ipynb
├── outputs/predictions.csv
├── screenshots/api_prediction_result.png
├── src/
├── requirements.txt
└── README.md
```

**Technologies:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Jupyter, FastAPI, Uvicorn, Joblib, Git and GitHub.

**AI usage:** ChatGPT assisted with coding guidance, explanations, debugging, and documentation.