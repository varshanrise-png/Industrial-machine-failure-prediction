# Industrial Machine Failure Prediction

A Streamlit analytics dashboard and Random Forest demonstration for industrial machine failure prediction using the [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).

## Features

- Home dashboard with real dataset KPIs and interactive Plotly visualizations.
- Data quality inspection, filtering, descriptive statistics, signal analysis, and correlation heatmap.
- Reproducible Random Forest training, held-out evaluation, and manual failure-risk estimation.
- Machine monitoring form with transparent risk guidance and suggested follow-up.
- CSV dataset and prediction downloads plus a downloadable prediction summary.
- Upload and validation of AI4I-compatible CSV files; no paid APIs required.

## Project structure

```text
Industrial_Machine_Failure_Prediction/
├── app.py
├── common.py
├── dashboard.py
├── train_model.py
├── requirements.txt
├── README.md
├── assets/
│   └── style.css
├── dataset/
│   └── ai4i2020.csv                 # downloaded or supplied by the user
├── models/
│   └── failure_model.joblib         # created by training
├── outputs/                         # reserved for user exports
└── pages/
    ├── 1_Dashboard.py
    ├── 2_Data_Analysis.py
    ├── 3_Failure_Prediction.py
    ├── 4_Machine_Monitoring.py
    └── 5_Reports.py
```

## Installation

Use Python 3.10 or later. From the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` for the commands below.

## Dataset setup

Choose one:

1. **Download automatically from UCI** (internet required):

   ```powershell
   python train_model.py --download
   ```

   This downloads the official archive and extracts `ai4i2020.csv` into `dataset/`.

2. **Manual download:** get the AI4I 2020 Predictive Maintenance Dataset from the UCI link above, extract `ai4i2020.csv`, and place it at `dataset/ai4i2020.csv`.

3. **Upload a CSV:** run the app and use the sidebar uploader. Required columns can use the AI4I names (`Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, and `Machine failure`) or common unit-free aliases. The target must contain recognizable 0/1 values (or yes/no, true/false, normal/failure).

Uploaded/local data must contain all six model input fields and the `Machine Failure` target. Invalid or missing required columns are reported before analysis. Rows missing any model input or target are excluded from training; incomplete rows remain visible for data-quality analysis.

## Train the model

```powershell
python train_model.py
```

The trained pipeline is saved to `models/failure_model.joblib`. You can train against another CSV or use another model path:

```powershell
python train_model.py --dataset path\to\your_data.csv --model models\custom_model.joblib
```

The model uses exactly `Type`, air temperature, process temperature, rotational speed, torque, and tool wear (canonical internal names are documented in `common.py`). `Machine failure` is the label. Failure-type columns such as `TWF`, `HDF`, `PWF`, `OSF`, and `RNF`, as well as row IDs and product IDs, are intentionally excluded to prevent target leakage. Categorical machine type is one-hot encoded; numeric features pass through. The fixed random seed and stratified 80/20 split make the displayed held-out metrics reproducible for a given dataset and installed library version.

## Run the application

```powershell
streamlit run app.py
```

Open the local URL Streamlit prints (typically `http://localhost:8501`). Streamlit's multipage navigation links all five views. If no local dataset is present, upload a compatible CSV from the sidebar. Train or retrain in **Failure Prediction** after changing the active dataset.

## Understanding outputs

Accuracy, precision, recall, F1-score, and the confusion matrix are calculated on the held-out test split; the app does not use preset or randomly fabricated scores. Risk probabilities are model estimates, not guarantees, diagnoses, or confirmed machine conditions. Monitoring risk bands are demonstration guidance only and should not replace a manufacturer's safety process or a qualified technician.

## Troubleshooting

- **Dataset not found:** add `dataset/ai4i2020.csv`, run `python train_model.py --download`, or upload a CSV in the sidebar.
- **Invalid CSV:** confirm headers and target labels match the supported fields described above. CSV must be readable as standard comma-separated text.
- **Training says not enough examples:** provide at least 10 complete labeled rows and at least two examples of each class (normal and failure).
- **Download failed:** check internet access and try manual download from UCI; no download is needed if the CSV is already in `dataset/`.
- **Model compatibility error:** retrain with the current environment using `python train_model.py`.
- **Port already in use:** start Streamlit on another port with `streamlit run app.py --server.port 8502`.
- **PowerShell activation is disabled:** call `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.\.venv\Scripts\python.exe -m streamlit run app.py`.

## Outputs and privacy

CSV and text exports are generated in the browser session through download buttons. The app does not send dataset contents or predictions to external services. The optional official data download only retrieves the public UCI dataset.
