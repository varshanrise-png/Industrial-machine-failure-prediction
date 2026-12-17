# Project Report: Industrial Machine Failure Prediction (`Industrial Machine Intelligence`)

> **Report Scope & Verification Note:** Every technical claim in this report is grounded in direct inspection of the project files under `c:\Users\Admin\OneDrive\Desktop\mini`, execution of `train_model.py`, inspection of `dataset/ai4i2020.csv` and `models/failure_model.joblib`, and browser verification on `http://localhost:8501`. Where a component (such as a database, REST API, or Git commit log) does not exist in the repository, it is explicitly marked **Not found in project**. Any inferences or assumptions are labeled as **Assumption**.

---

## 1. Overview: Problem, Goal, Users, and Current Status

### Problem
Unexpected failures in industrial milling/manufacturing equipment cause unplanned downtime, scrap, safety hazards, and costly emergency maintenance. Raw sensor telemetry (temperatures, rotational speed, torque, and tool wear) is difficult for operators to interpret manually across nonlinear operating regimes (for example, combined torque-wear overstrain or narrow thermal differentials).

### Goal
Provide an interactive, self-contained web analytics and predictive maintenance application (`app.py`, `dashboard.py`, `train_model.py`, `pages/*.py`) built around the **AI4I 2020 Predictive Maintenance Dataset** (`README.md`, `dataset/ai4i2020.csv`) that enables users to:
1. Explore historical machine sensor signals, data completeness, and failure modes interactively (`dashboard.py`, `pages/2_Data_Analysis.py`).
2. Train and evaluate a leakage-free Random Forest failure classifier (`train_model.py`, `pages/3_Failure_Prediction.py`).
3. Run real-time what-if risk estimates, sensitivity sweeps, batch CSV scoring, simulated telemetry monitoring, and fleet watchlists (`pages/3_Failure_Prediction.py`, `pages/4_Machine_Monitoring.py`).
4. Export filtered datasets, prediction logs, and summary reports (`pages/5_Reports.py`).

### Target Users
- **Assumption (inferred from UI copy in `README.md`, `common.py`, and `pages/*.py`):** Maintenance engineers, reliability analysts, plant supervisors, and students/evaluators studying applied predictive maintenance with tabular ML. Note that `README.md`, `common.py`, and `pages/4_Machine_Monitoring.py` explicitly state that outputs are statistical estimates and demonstration guidance, not certified safety thresholds or replacements for qualified technicians.

### Current Status
- **Operational web application:** Fully functional multipage Streamlit web app actively tested and verified on `http://localhost:8501` (`app.py`, `pages/1_Dashboard.py` through `pages/5_Reports.py`).
- **Pre-loaded data and trained model present:** `dataset/ai4i2020.csv` (`10,000` rows, `14` columns) and `models/failure_model.joblib` (`16,162,908` bytes, trained `2026-12-16T04:06:19.234296+00:00`) are present on disk and ready for immediate inference without retraining.
- **No external APIs or paid services required:** Runs entirely locally (`README.md`).

---

## 2. Tech Stack: Languages, Libraries, Versions, and Purpose

| Category | Technology | Declared Constraint (`requirements.txt`) | Installed Version (`.venv`) | Why It Is Used |
| :--- | :--- | :--- | :--- | :--- |
| **Language** | Python | Python 3.10+ (`README.md`) | `3.12.10` | Core application, data processing, CLI training, and ML pipeline (`app.py`, `common.py`, `train_model.py`). |
| **Web UI Framework** | Streamlit | `streamlit>=1.50,<2.0` | `1.68.0` | Multipage web server, sidebar file uploader, tabs, sliders, session state, caching (`@st.cache_data`, `@st.cache_resource`), and CSV/TXT download buttons (`app.py`, `pages/*.py`). |
| **Data Manipulation** | pandas | `pandas>=2.0,<3.0` | `2.3.3` | CSV loading, column alias canonicalization, type coercion, groupby aggregations, missing-value analysis, and CSV serialization (`common.py`, `pages/*.py`). |
| **Numerical Computing** | NumPy | `numpy>=1.24,<3.0` | `2.5.5` | Parameter sweep grids (`np.linspace`) and threshold metric array slicing (`pages/3_Failure_Prediction.py`). |
| **Machine Learning** | scikit-learn | `scikit-learn>=1.3,<2.0` | `1.10.0` | `ColumnTransformer`, `OneHotEncoder`, `Pipeline`, `RandomForestClassifier`, `train_test_split`, and evaluation metrics (`train_model.py`, `pages/3_Failure_Prediction.py`). |
| **Interactive Charts** | Plotly (`plotly.express`, `plotly.graph_objects`, `plotly.subplots`) | `plotly>=5.18,<7.0` | `6.9.0` | Interactive donuts, grouped/horizontal bars, histograms, box/violin plots, 2D/3D scatter plots, gauges, sensitivity curves, heatmaps, ROC/PR curves, and dual-axis telemetry charts (`common.py`, `dashboard.py`, `pages/*.py`). |
| **Model Serialization** | joblib | `joblib>=1.3,<2.0` | `1.6.0` | Saving and loading the model bundle dictionary (`pipeline`, `metrics`, `params`, metadata) to/from `models/failure_model.joblib` (`train_model.py`, `common.py`). |
| **Styling** | Custom CSS3 | N/A | N/A | Dark-navy industrial theme, glass metric cards, status pills, black-on-white contrast overrides for light widgets/headers, and Plotly modebar styling (`assets/style.css`). |
| **Standard Library** | `argparse`, `io`, `urllib.request`, `zipfile`, `datetime`, `pathlib`, `re`, `math`, `random`, `time` | Built-in | Python `3.12.10` | CLI argument parsing and UCI zip download (`train_model.py`), regex header matching and derived physics calculations (`common.py`), and telemetry simulation playback (`pages/4_Machine_Monitoring.py`). |

---

## 3. Folder Structure: Purpose of Every Important File

*(Dependency directory `.venv/` and Python bytecode caches `__pycache__/` and `pages/__pycache__/` are skipped per rules.)*

```text
c:\Users\Admin\OneDrive\Desktop\mini\
├── app.py                          # Main Streamlit entrypoint (Home page)
├── common.py                       # Shared constants, validation, caching, theme, gauge & ML helpers
├── dashboard.py                    # Home dashboard rendering logic (filters, KPIs, 3 interactive tabs)
├── train_model.py                  # CLI & importable training pipeline + UCI dataset downloader
├── requirements.txt                # Pip dependency version constraints
├── README.md                       # Project documentation, setup, leakage rules, troubleshooting
├── assets/
│   └── style.css                   # Custom CSS injected into every page via load_styles()
├── dataset/
│   ├── .gitkeep                    # Directory placeholder
│   └── ai4i2020.csv                # AI4I 2020 Predictive Maintenance dataset (10,000 rows, 522,048 bytes)
├── models/
│   ├── .gitkeep                    # Directory placeholder
│   └── failure_model.joblib        # Trained scikit-learn Pipeline + metrics bundle (16,162,908 bytes)
├── outputs/
│   └── .gitkeep                    # Reserved export directory (README.md); currently unused by code
└── pages/
    ├── 1_Dashboard.py              # Multipage wrapper calling render_dashboard()
    ├── 2_Data_Analysis.py          # Interactive data explorer, quality checks, signal & correlation plots
    ├── 3_Failure_Prediction.py     # Model training, threshold/ROC evaluation, live what-if & batch scoring
    ├── 4_Machine_Monitoring.py     # Telemetry simulator, instant manual check, and fleet watchlist
    └── 5_Reports.py                # Failure analysis by type/wear, prediction report filters, CSV/TXT exports
```

| File | Role & Key Responsibilities |
| :--- | :--- |
| `app.py` | Configures Streamlit page (`layout="wide"`, `initial_sidebar_state="expanded"`), injects `assets/style.css`, renders sidebar data loader, and calls `render_dashboard()` (`dashboard.py`). |
| `common.py` | Defines canonical `FEATURES`, `NUMERIC_FEATURES`, `TARGET`, `DISPLAY_NAMES`, `FAILURE_MODE_NAMES`, `PRESET_SCENARIOS`, `_ALIASES`, CSV validation (`canonicalize_columns`, `validate_dataset`, `load_dataset`), cached loading (`_read_local_csv`, `_load_model_cached`), sidebar UI (`render_sidebar`), Plotly dark theming (`apply_plotly_theme`, `build_risk_gauge`), risk band & diagnostics (`assess_risk`, `signal_diagnostics`), and inference helpers (`predict_single`, `predict_batch`, `extract_feature_importances`, `complete_feature_rows`, `training_frame`). |
| `dashboard.py` | Implements `render_dashboard()` with interactive multi-column filters (machine type, tool wear, torque, outcome), 5 KPI cards + 4 operating signal metrics, and 3 tabs (`Overview & Failure Modes`, `2D / 3D Operating Envelope`, `Live Risk Sandbox`). |
| `train_model.py` | Implements `download_ai4i()`, `train_and_save()`, and CLI `main()` (`--dataset`, `--download`, `--model`). Builds and fits the `ColumnTransformer` + `RandomForestClassifier` pipeline and writes `models/failure_model.joblib`. |
| `assets/style.css` | Styles `.stApp`, metric cards, status pills, dark expanders, `[data-testid="stTab"]` pills, Plotly `.modebar` icons/tooltips, and forces `#000000` black text on white Streamlit headers, dropdowns, inputs, alerts, file uploader, and secondary/download buttons. |
| `pages/1_Dashboard.py` | Streamlit multipage mirror of the Home Dashboard so `Dashboard` also appears cleanly in sidebar navigation. |
| `pages/2_Data_Analysis.py` | Provides filtering + text search, `Explorer & Quality` (preview, schema, missing values, `describe`), `Signal Comparator` (histogram+box / violin + scatter), and `Correlation & Drivers` (Pearson/Spearman matrix + ranked bar chart). |
| `pages/3_Failure_Prediction.py` | Provides configurable retraining UI, `Live What-If Predictor` (presets, random Normal/Failure dataset sampling, live gauge, parameter sweep sensitivity curve), `Model Performance & Threshold` (interactive threshold tuning, confusion matrix, feature importances, ROC & PR curves), and `Batch CSV Scoring`. |
| `pages/4_Machine_Monitoring.py` | Provides `Live Telemetry Simulator` (synthetic progression or dataset replay, step/stream playback, rolling dual-axis chart, alert log `>=30%`), `Instant Manual Check`, and `Fleet Watchlist`. |
| `pages/5_Reports.py` | Provides failure rate breakdown by machine type and tool wear bin, selectable prediction source (`Session`, `Batch`, `Combined`), risk/type filters, probability histogram & donut, and CSV/TXT download buttons. |
| `dataset/ai4i2020.csv` | Local copy of UCI AI4I 2020 dataset (`10,000` rows × `14` columns, `0` missing values). |
| `models/failure_model.joblib` | Serialized dictionary containing trained `pipeline`, `features`, `target`, `metrics` (including ROC/PR curves and held-out labels/probabilities), `params`, `trained_at`, and `training_records`. |
| `outputs/.gitkeep` | Empty placeholder; `README.md` notes exports occur via browser download buttons rather than server-side writes. |
| `.streamlit/config.toml` | **Not found in project.** |
| Automated tests (`tests/`, `test_*.py`) | **Not found in project.** |

---

## 4. Architecture and Data Flow

The application follows a **local Python monolith** architecture hosted by Streamlit (`app.py` + `pages/*.py`) backed by local CSV and `joblib` files, with transient per-user state stored in `st.session_state`.

```mermaid
flowchart TD
    subgraph Offline_or_CLI["Offline / CLI Training (train_model.py)"]
        UCI["UCI Archive ZIP<br/>(archive.ics.uci.edu)"] -->|download_ai4i| CSV["dataset/ai4i2020.csv"]
        CSV -->|pd.read_csv| CANON_TR["common.canonicalize_columns()<br/>& training_frame()"]
        CANON_TR -->|80/20 stratified split| SK["sklearn Pipeline:<br/>ColumnTransformer + RandomForestClassifier"]
        SK -->|joblib.dump| MODEL["models/failure_model.joblib"]
    end

    subgraph Web_App["Streamlit Web Runtime (app.py & pages/1..5)"]
        USER["User Browser<br/>(http://localhost:8501)"] <-->|WebSocket / HTTP| ST["Streamlit Server"]
        SIDEBAR["common.render_sidebar()"] -->|Uploaded CSV or _read_local_csv| CANON_UI["canonicalize_columns()<br/>& validate_dataset()"]
        MODEL -->|_load_model_cached| BUNDLE["In-Memory Model Bundle"]
        CANON_UI --> PAGES["Views:<br/>1_Dashboard / 2_Data_Analysis /<br/>3_Failure_Prediction / 4_Machine_Monitoring / 5_Reports"]
        BUNDLE --> PAGES
        PAGES <-->|prediction_records, sim_history, widget keys| SESS["st.session_state"]
        PAGES -->|train_and_save| MODEL
        PAGES -->|st.download_button| EXPORT["Browser Downloads<br/>(CSV / TXT)"]
    end
```

### Data Flow Summary
1. **Ingestion (`common.py`):** Every page invokes `render_sidebar()`, which checks `st.session_state["dataset_upload"]`; if no file is uploaded, it reads `dataset/ai4i2020.csv` via `@st.cache_data` (`_read_local_csv`, keyed by file path and `mtime`).
2. **Canonicalization & Validation (`common.py`):** `canonicalize_columns()` strips non-alphanumeric characters, lowercases headers, maps aliases (`_ALIASES`) to canonical field names (`machine_type`, `air_temperature`, `process_temperature`, `rotational_speed`, `torque`, `tool_wear`, `machine_failure`), coerces numeric columns (`errors="coerce"`), and maps string labels (`0`, `1`, `true`, `false`, `yes`, `no`, `normal`, `failure`, `failed`) to nullable `Int64`. `validate_dataset()` enforces required columns, non-empty rows, and at least one recognizable target label.
3. **Model Loading (`common.py`):** `load_model()` loads `models/failure_model.joblib` via `@st.cache_resource` (`_load_model_cached`, keyed by path and `mtime`) and validates that `"pipeline"` and `"features"` keys exist.
4. **Interactive Analytics & Inference (`dashboard.py`, `pages/*.py`):**
   - Analytics pages slice the validated `DataFrame` in memory and render Plotly figures styled via `apply_plotly_theme()` with `theme=None`.
   - Single-row inference (`predict_single`) and batch inference (`predict_batch`) call `pipeline.predict_proba()`, extract class `1` probability, compare against threshold (`0.50` default or user slider), and assign risk bands via `assess_risk()`.
   - Logged predictions append to `st.session_state["prediction_records"]`; telemetry simulation steps append to `st.session_state["sim_history"]`.
5. **Exports (`pages/3_Failure_Prediction.py`, `pages/5_Reports.py`):** `st.download_button` streams UTF-8 CSV or TXT bytes directly to the user's browser.

---

## 5. Setup and Run Steps from a Fresh Machine

Based on `README.md`, `requirements.txt`, and verified `.venv` execution on Windows PowerShell:

1. **Prerequisites:** Install **Python 3.10 or later** (project `.venv` uses Python `3.12.10`).
2. **Create and activate a virtual environment** from the project directory (`c:\Users\Admin\OneDrive\Desktop\mini`):
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell execution policy blocks activation, call `.\.venv\Scripts\python.exe` and `.\.venv\Scripts\streamlit.exe` directly, per `README.md`.)*
3. **Install dependencies:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
4. **Ensure dataset is present (skip if `dataset/ai4i2020.csv` already exists):**
   ```powershell
   python train_model.py --download
   ```
   *(Requires internet access to fetch the zip from UCI Archive; alternatively place `ai4i2020.csv` manually in `dataset/` or upload via the sidebar.)*
5. **Train the model (skip if `models/failure_model.joblib` already exists and matches your scikit-learn version):**
   ```powershell
   python train_model.py
   ```
6. **Run the web application:**
   ```powershell
   streamlit run app.py
   ```
   *(Optional custom port: `streamlit run app.py --server.port 8502`, per `README.md`.)*
7. **Open in browser:** Navigate to `http://localhost:8501`.

---

## 6. Features: How Each Works (with File & Function Names)

| Feature | How It Works | Files & Key Functions/Symbols |
| :--- | :--- | :--- |
| **CSV Upload, Aliasing & Validation** | Accepts uploaded CSVs or defaults to `dataset/ai4i2020.csv`. Normalizes varied column names (`Type`, `Air temperature [K]`, `airtemperature`, etc.) via `_column_key()` and `_ALIASES`, converts target strings to `0`/`1`, and reports missing columns or invalid targets before analysis. | `common.py`: `_column_key`, `canonicalize_columns`, `validate_dataset`, `_read_local_csv`, `load_dataset`, `render_sidebar` |
| **Interactive Dashboard Filtering & KPIs** | Filters active DataFrame by `Machine Type`, `Tool Wear`, `Torque`, and `Outcome`. Recomputes 5 styled metric cards (Filtered Records, Failure Records, Normal Records, Failure Rate, Avg Air Temp) and 4 operating signal metrics dynamically. | `dashboard.py`: `_init_dash_filters`, `render_dashboard`; `app.py`; `pages/1_Dashboard.py` |
| **Failure Mode Breakdown & Signal Histogram** | Renders Normal/Failure donut, grouped outcomes by Machine Type, horizontal bar chart of AI4I mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) when present, and an interactive overlay histogram for any chosen numeric signal. | `dashboard.py`: `render_dashboard`; `common.py`: `FAILURE_MODE_NAMES`, `apply_plotly_theme` |
| **2D / 3D Operating Envelope** | Lets users pick X and Y axes and toggle between a 2D bubble scatter (bubble size = `tool_wear`) and a rotatable 3D WebGL scatter (`x × y × tool_wear` or `process_temperature`), capped by a `Max points` slider while preserving all failure points. | `dashboard.py`: `render_dashboard` (`tab_envelope`) |
| **Live Risk Sandbox (Home)** | Loads scenario presets (`PRESET_SCENARIOS`) into `st.session_state` or accepts real-time slider edits; updates a Plotly risk gauge (`0–100%`), status pill, and physics diagnostics instantaneously. | `dashboard.py`: `render_dashboard` (`tab_sandbox`); `common.py`: `build_risk_gauge`, `predict_single`, `assess_risk`, `signal_diagnostics` |
| **Data Explorer, Quality & Signal Comparator** | Supports type/status/ID text search, column selector, schema & null-count tables, `describe(include="all")`, Histogram+Box vs. Violin toggle, 2D scatter, and Pearson/Spearman correlation heatmap + ranked correlation with `machine_failure`. | `pages/2_Data_Analysis.py` |
| **Configurable Model Training & Evaluation** | Allows tuning `n_estimators` (`50–500`), `max_depth` (`Unlimited`, `6`, `10`, `15`, `20`), and `test_size` (`10%–40%`), then retrains, clears `@st.cache_resource`, and saves `models/failure_model.joblib`. Evaluates held-out metrics across an interactive threshold slider (`0.10–0.90`), confusion matrix, feature importances, ROC curve, and PR curve. | `train_model.py`: `train_and_save`; `pages/3_Failure_Prediction.py` (`tab_eval`); `common.py`: `extract_feature_importances` |
| **Live What-If Predictor & Parameter Sweep** | Provides presets, random Normal/Failure dataset row sampling, live sliders, adjustable threshold, session logging (`st.session_state["prediction_records"]`), and a 60-point sensitivity curve (`np.linspace`) sweeping one parameter while holding others constant. | `pages/3_Failure_Prediction.py` (`tab_whatif`); `common.py`: `predict_single`, `PRESET_SCENARIOS` |
| **Batch CSV Scoring** | Scores either the active dataset or a separately uploaded CSV via `predict_batch()`, sorts by `failure_probability` descending, displays top 100 rows, and exports full scored CSV. | `pages/3_Failure_Prediction.py` (`tab_batch`); `common.py`: `predict_batch`, `complete_feature_rows` |
| **Live Telemetry Simulator & Fleet Watchlist** | Simulates synthetic wear drift (`_next_simulated_reading` using deterministic seed `42 + step_num * 17`) or replays dataset rows; supports `Step +1`, `Advance +10`, `Stream 12 Live Steps` (`time.sleep(0.22)`), dual-axis trajectory plot, alert log (`>=30%`), manual check, and dataset fleet watchlist filtered by risk band. | `pages/4_Machine_Monitoring.py`: `_next_simulated_reading`, `_append_sim_step`, `_render_sim_dashboard` |
| **Interactive Reports & Exports** | Analyzes failure rates by machine type and tool-wear bins (`0-50`, `51-100`, `101-150`, `151-200`, `200+`), combines/filters session & batch predictions by risk band and machine type, plots probability histogram & risk donut, and downloads CSV/TXT files. | `pages/5_Reports.py` |

---

## 7. Database Schema and APIs

### Database Schema
- **Not found in project.** There is no SQL database, SQLite file, ORM, or NoSQL store in the repository.
- **Data Persistence Used Instead:**
  - **Source tabular data (`dataset/ai4i2020.csv`):** Flat CSV file with 14 columns (`UDI`, `Product ID`, `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, `Machine failure`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`). Canonicalized in memory (`common.py`) to `machine_type`, `air_temperature`, `process_temperature`, `rotational_speed`, `torque`, `tool_wear`, and `machine_failure`.
  - **Model artifact (`models/failure_model.joblib`):** Binary joblib-pickled Python dictionary (`pipeline`, `features`, `target`, `metrics`, `params`, `trained_at`, `training_records`).
  - **Transient UI state (`st.session_state`):** In-memory per-browser-session dictionaries/lists (`prediction_records`, `sim_history`, `dataset_upload`, widget state keys). Lost when the server restarts or the browser session closes.

### APIs
- **Custom REST / GraphQL / gRPC Backend APIs:** **Not found in project.** All Python logic executes inside the Streamlit server process and communicates with the browser over Streamlit's built-in HTTP/WebSocket protocol.
- **External HTTP Fetch (`train_model.py`):** One outbound HTTPS `GET` request inside `download_ai4i()` to `https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip` (with `User-Agent: IndustrialFailurePrediction/1.0`, `timeout=60`) only when `python train_model.py --download` is invoked.

---

## 8. AI/ML: Dataset, Preprocessing, Model, Training, Metrics, and Limitations

### Dataset (`dataset/ai4i2020.csv`)
- **Shape & Completeness:** `10,000` rows × `14` columns, `0` missing cells (`Nulls: 0`).
- **Machine Types (`Type`):** `L` = `6,000` (`60.0%`), `M` = `2,997` (`29.97%`), `H` = `1,003` (`10.03%`).
- **Target (`Machine failure`):** `0` (Normal) = `9,661` (`96.61%`), `1` (Failure) = `339` (`3.39%`) — strong class imbalance.
- **Failure Mode Flags (excluded from model inputs):** `TWF`: `46`, `HDF`: `115`, `PWF`: `95`, `OSF`: `98`, `RNF`: `19` (note: flag sum is `373` because multiple modes or `RNF` can occur).

### Leakage Prevention & Preprocessing (`common.py`, `train_model.py`)
- **Features Used (`FEATURES`):** `machine_type` (categorical) + 5 numeric signals (`air_temperature`, `process_temperature`, `rotational_speed`, `torque`, `tool_wear`).
- **Excluded Columns:** `UDI`, `Product ID`, and all 5 failure-mode indicator columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are dropped via `ColumnTransformer(..., remainder="drop")` and `training_frame()` to prevent target leakage (`README.md`, `train_model.py`).
- **Preprocessing (`ColumnTransformer`):**
  - Numeric features (`NUMERIC_FEATURES`): `"passthrough"` (no scaling, appropriate for tree ensembles).
  - Categorical feature (`machine_type`): `OneHotEncoder(handle_unknown="ignore")`.
- **Missing-Row Handling:** `complete_feature_rows()` and `training_frame()` drop rows missing any of the 6 features, empty `machine_type`, or missing target before training (`train_model.py` validates `>= 10` complete rows and `>= 2` examples per class).

### Model & Training Setup (`train_model.py`, `models/failure_model.joblib`)
- **Split:** Stratified train/test split (`train_test_split(..., test_size=0.2, random_state=42, stratify=y)`) -> `8,000` train / `2,000` test rows.
- **Estimator:** `RandomForestClassifier(n_estimators=300, max_depth=None, class_weight="balanced_subsample", random_state=42, n_jobs=-1)`.
- **Saved Artifact Timestamp:** `2026-12-16T04:06:19.234296+00:00`.

### Held-Out Test Metrics (Directly Observed from `models/failure_model.joblib`)
At default `0.50` classification threshold (`2,000` test rows):
- **Accuracy:** `0.9800` (`98.00%`)
- **Precision:** `0.9375` (`30 / 32`)
- **Recall:** `0.4412` (`30 / 68`)
- **F1-score:** `0.6000`
- **ROC-AUC:** `0.9661`
- **PR-AUC (Average Precision):** `0.7822`
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[1930, 2], [38, 30]]`

### Feature Importances (Observed from Saved Classifier)
1. `Torque (Nm)` (`numeric__torque`): `0.3014`
2. `Rotational Speed (rpm)` (`numeric__rotational_speed`): `0.2964`
3. `Tool Wear (min)` (`numeric__tool_wear`): `0.2034`
4. `Air Temperature (K)` (`numeric__air_temperature`): `0.1054`
5. `Process Temperature (K)` (`numeric__process_temperature`): `0.0731`
6. `Machine Type = L`: `0.0091`
7. `Machine Type = M`: `0.0068`
8. `Machine Type = H`: `0.0043`

### Limitations
1. **Low Default Recall (`44.12%` at threshold `0.50`):** `38` of `68` actual failures in the held-out test set are missed at threshold `0.50` (`FN=38`), even though `ROC-AUC` is `0.9661` — tuning the threshold lower (supported interactively in `pages/3_Failure_Prediction.py`) trades precision for higher recall.
2. **Row-Independent / No Time-Series Modeling:** `train_test_split` shuffles rows (`stratify=y`) without temporal grouping; the model treats each reading independently rather than modeling wear trajectories over time.
3. **Synthetic / Benchmark Dataset:** AI4I 2020 is a synthetic benchmark dataset representing a specific milling process; probabilities do not calibrate directly to real-world shop-floor machines without domain retraining (`README.md`).
4. **No Hyperparameter Cross-Validation or Probability Calibration:** Evaluates on a single 80/20 split without k-fold CV or Platt/isotonic calibration.

---

## 9. UI Pages and User Flow

```text
Sidebar (persistent across all pages via common.render_sidebar)
 ├── CSV Uploader (AI4I-compatible CSV or default dataset/ai4i2020.csv)
 ├── Dataset status & Model status ("Ready (Random Forest)" / "Not trained yet")
 ├── Session prediction counter + "Clear session logs" button
 └── Page Navigation:
      ├── app / 1_Dashboard   ──► Filter slice → KPIs → Overview / 2D-3D Envelope / Live Risk Sandbox
      ├── 2_Data_Analysis     ──► Filter & search → Explorer & Quality / Signal Comparator / Correlations
      ├── 3_Failure_Prediction► (Optional Retrain) → What-If & Sweep / Metrics & Threshold / Batch Scoring
      ├── 4_Machine_Monitoring► Live Telemetry Simulator / Instant Manual Check / Fleet Watchlist
      └── 5_Reports           ──► Failure Rate Tables & Charts → Filter Predictions → Download CSV / TXT
```

- **`app.py` / `pages/1_Dashboard.py`:** Landing command center; lets users filter the fleet slice, inspect failure modes, rotate 3D operating envelopes, and test sliders on a live risk gauge.
- **`pages/2_Data_Analysis.py`:** Deep-dive EDA, missingness verification, distribution comparisons, and correlation drivers.
- **`pages/3_Failure_Prediction.py`:** Model lifecycle hub: retrain with custom trees/depth/split, adjust decision thresholds on held-out test data, inspect ROC/PR curves and feature importances, sweep parameters, log predictions, or batch-score CSVs.
- **`pages/4_Machine_Monitoring.py`:** Operations simulator: step/stream simulated or replayed telemetry, check manual scenarios with engineering diagnostics, and inspect high-risk units in the dataset watchlist.
- **`pages/5_Reports.py`:** Aggregates failure rates by machine type and tool wear bins, lets users filter session/batch predictions by risk band, and exports CSV/TXT artifacts.

---

## 10. History: What Was Built, in What Order, Key Decisions, and Fixes (from Evidence)

*(Git repository `.git/` is **Not found in project**, so exact pre-session commit history is **Not found in project**. The progression below is reconstructed strictly from the baseline files read at session start and the changes verified during this session.)*

1. **Initial Baseline Project (Observed at Session Start):**
   - Core modules existed (`app.py`, `common.py`, `dashboard.py`, `train_model.py`, `assets/style.css`, `pages/1_Dashboard.py`..`5_Reports.py`, `README.md`, `requirements.txt`, `dataset/ai4i2020.csv`, `models/failure_model.joblib`).
   - Baseline architecture already enforced column alias mapping (`canonicalize_columns`), strict leakage exclusion (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`, `UDI`, `Product ID` excluded from `FEATURES`), stratified 80/20 `RandomForestClassifier` training, static KPI cards, and `st.form`-gated prediction inputs.
2. **Interactive Web Upgrade (This Session):**
   - **Shared helpers (`common.py`):** Added `@st.cache_data` / `@st.cache_resource` file loaders (`mtime`-keyed), `apply_plotly_theme()`, `build_risk_gauge()`, `assess_risk()`, `signal_diagnostics()`, `PRESET_SCENARIOS`, `predict_single()`, `predict_batch()`, `extract_feature_importances()`, and session log reset in `render_sidebar()`.
   - **Model bundle enrichment (`train_model.py`):** Extended `train_and_save()` with `n_estimators`, `max_depth`, `test_size`, `roc_auc`, `pr_auc`, `roc_curve`, `pr_curve`, `test_labels`, and `test_probabilities`, and regenerated `models/failure_model.joblib`.
   - **Interactive pages (`dashboard.py`, `pages/2..5`):** Added live dashboard filters, 2D/3D operating envelopes, live risk sandboxes, parameter sensitivity curves, threshold tuning, batch CSV scoring, live telemetry playback, fleet watchlists, and filtered report exports.
3. **Visual & Contrast Fixes (Verified via Live Browser Testing):**
   - **Chart theme & gauge margin fix (`common.py`, `dashboard.py`, `pages/*.py`):** Added `theme=None` on `st.plotly_chart(...)` calls so Streamlit's light theme no longer overrode dark chart titles/axes to dark grey; widened `build_risk_gauge` right margin (`r=38`) so the `100` tick label is unclipped.
   - **White-background black-font fix (`assets/style.css`):** Scoped light text strictly to dark containers and forced `#000000` black text on Streamlit's white header (`[data-testid="stHeader"]`), selectboxes/dropdowns (`[data-baseweb="select"]`, `[role="listbox"]`), inputs, alerts (`[data-testid="stAlert"]`), file uploader (`[data-testid="stFileUploaderDropzone"]`), and secondary/download buttons.
   - **Expander & `react-aria` tab contrast fix (`assets/style.css`):** Forced open/closed `[data-testid="stExpander"]` headers to stay dark (`#102438`) with `#f4f9ff` text/arrows, and targeted Streamlit 1.68's `react-aria` tab DOM (`[data-testid="stTab"]` / `[role="tab"]`) rather than BaseWeb `<button>` selectors so unselected tabs remain crisp white inside bordered dark pills.
   - **Plotly Modebar fix (`assets/style.css`, `common.py`):** Styled `.modebar-group` pills (`rgba(14, 32, 52, 0.94)`), bright `#e6f1fc` SVG paths (`#42b7ff` on hover/active), and black-on-white `[data-title]:after` tooltips so chart tools are clearly visible on hover.

---

## 11. Testing Done, Known Bugs, and Security Issues

### Testing Done
- **Automated unit/integration test suite (`pytest` / `unittest`):** **Not found in project.**
- **Checks actually executed and observed passing:**
  1. `python -m py_compile` across `app.py`, `common.py`, `dashboard.py`, `train_model.py`, and `pages/1_Dashboard.py`..`5_Reports.py` — exited with code `0`.
  2. `python train_model.py` executed end-to-end on `10,000` rows — exited with code `0`, generated `models/failure_model.joblib`.
  3. Live browser verification on `http://localhost:8501` across Home Dashboard (all 3 tabs including 3D WebGL plot and Live Risk Sandbox), `Data_Analysis`, `Failure_Prediction`, `Machine_Monitoring` (including `Advance +10` simulation), and `Reports` — `0` Streamlit exceptions or tracebacks observed.
  4. Verified dark-vs-white contrast fixes (top header bar, dropdowns, sidebar uploader, alert boxes, expanded expander headers, `stTab` pills, and Plotly modebar icons/tooltips on hover).

### Known Bugs / Visual Quirks Observed
1. **Gauge center readout alignment (`common.py` `build_risk_gauge`):** During browser verification at `1280×900`, the `0.0%` numeric value inside the Plotly `go.Indicator` gauge rendered offset toward the bottom-right near the `100` end of the arc rather than centered beneath the arc.
2. **Modebar visibility before hover:** Because Plotly defaults to `displayModeBar: "hover"`, the chart toolbar remains hidden (`opacity: 0`) until the user moves the cursor over a chart (`step_129_shot_1.png` vs `step_129.png` observation); once hovered, all 8 icons and tooltips are crisp.
3. **Narrow-viewport modebar/title proximity:** On `649px` column widths, a long chart title (`Recorded AI4I Failure Modes (Filtered)`) sits close to the top-right modebar; narrower browser windows may cause the modebar to overlap the right end of long chart titles when hovered.
4. **Unused `outputs/` directory:** `outputs/.gitkeep` exists, but downloads go directly to the browser without writing to `outputs/`.
5. **CSS hot-reload caveat:** Streamlit watches `.py` files for reruns, not `assets/style.css`; editing `style.css` requires a browser reload or `.py` save to re-inject styles.

### Security Issues & Considerations
- **No hardcoded credentials, API keys, or `.env` files found in project.**
- **Pickle deserialization risk (`common.py` `load_model`):** `joblib.load()` uses Python's `pickle` format under the hood. Loading an untrusted `.joblib` file from an external source can execute arbitrary code; safe only when `models/failure_model.joblib` is locally generated or trusted.
- **CSV upload parsing & memory (`common.py`, `pages/3_Failure_Prediction.py`):** Relies on Streamlit's upload size cap (`200MB` default) and `pd.read_csv()` without formula-injection sanitization (e.g., cells starting with `=`, `+`, `-`, `@`) when re-exporting uploaded strings to CSV (`pages/5_Reports.py`).
- **`unsafe_allow_html=True` (`common.py`, `dashboard.py`, `pages/3_Failure_Prediction.py`, `pages/4_Machine_Monitoring.py`):** Used for `assets/style.css` injection, `.metric-card` blocks, and `.status-pill` badges. Interpolated values are currently numeric metrics, labels, or fixed `risk_label` strings (not raw user-entered text), limiting XSS risk, though any future interpolation of dataset text into HTML must be escaped.
- **Network binding (`streamlit run`):** By default Streamlit binds all interfaces (`0.0.0.0:8501` / `:::8501` as observed in server logs), exposing the local dashboard on the LAN (`Network URL`) unless `--server.address 127.0.0.1` is passed.

---

## 12. Incomplete, Mocked, or Hardcoded Parts

- **Simulated Telemetry (`pages/4_Machine_Monitoring.py`):** The *Live Telemetry Simulator* does **not** connect to real PLC/OPC-UA/MQTT hardware sensors. It either replays rows sequentially from `dataset/ai4i2020.csv` or synthesizes a deterministic pseudo-random walk (`random.Random(42 + step_num * 17)`) bounded to fixed sensor ranges (`air_temperature` `295–308 K`, `process_temperature` `304–316 K`, `rotational_speed` `1150–2800 rpm`, `torque` `18–78 Nm`, `tool_wear` `<=260 min`).
- **Hardcoded Domain Thresholds & Presets (`common.py`):**
  - `PRESET_SCENARIOS` (5 fixed operating profiles).
  - Risk band cutoffs in `assess_risk()`: `>= 0.60` (`Elevated`), `>= 0.30` (`Moderate`), `< 0.30` (`Lower`).
  - Engineering diagnostic rules in `signal_diagnostics()`: `delta_t < 8.6 and rpm < 1380`, `wear >= 200`, `power_w < 3500 or power_w > 9000`, `torque * wear > 11000`.
- **Hardcoded Sensitivity Sweep Bounds (`pages/3_Failure_Prediction.py`):** `sweep_bounds` fixes sweep intervals (`air_temperature`: `294–306`, `process_temperature`: `304–315`, `rotational_speed`: `1100–2900`, `torque`: `5–80`, `tool_wear`: `0–260`) instead of deriving them dynamically from the active dataset's min/max.
- **Hardcoded ML Seed & Class Weight (`train_model.py`):** `random_state=42` and `class_weight="balanced_subsample"` are fixed.
- **Unused Directory (`outputs/.gitkeep`):** Reserved for exports in `README.md`, never written to by code.
- **Missing `.streamlit/config.toml`:** Theme relies on runtime CSS overrides in `assets/style.css` rather than native Streamlit `config.toml` theming.
- **Missing Test Suite:** No `tests/` directory or automated test files exist.

---

## 13. Future Improvements

1. **Add an Automated Test Suite (`pytest`):** Unit tests for `canonicalize_columns`, `validate_dataset`, `training_frame`, leakage exclusion, `train_and_save` on synthetic edge cases, `predict_single`/`predict_batch`, and Streamlit `AppTest` smoke tests across all 5 pages.
2. **Improve Recall & Probability Calibration:** Add cross-validated hyperparameter search (`RandomizedSearchCV` optimizing PR-AUC or recall at fixed precision), probability calibration (`CalibratedClassifierCV`), and support for gradient-boosted trees (e.g., HistGradientBoosting / XGBoost / LightGBM) alongside Random Forest.
3. **Add Native `.streamlit/config.toml` & Fix Gauge Readout Alignment:** Configure `[theme]` cleanly in `.streamlit/config.toml` to eliminate light-mode CSS workarounds, and fix the `go.Indicator` number positioning (`gauge` domain/align) so `0.0%` sits centered under the arc.
4. **Dynamic Sweep Bounds & Multi-Class Failure Mode Prediction:** Derive `sweep_bounds` (`pages/3_Failure_Prediction.py`) from the active dataset's range, and optionally train a secondary multi-label / multi-class diagnostic model to indicate *which* failure mode (`TWF`, `HDF`, `PWF`, `OSF`) is most plausible once a failure is flagged.
5. **Real Telemetry & Persistent Storage:** Replace or augment `st.session_state` and synthetic simulation with a lightweight SQLite/DuckDB log for prediction audit trails and an optional MQTT/REST ingestion connector for real sensor streams.
6. **CSV Formula Sanitization & Localhost Binding:** Neutralize leading `=`, `+`, `-`, `@` in exported CSV cells and default docs/launch scripts to `--server.address 127.0.0.1` for local workstation security.

---

## 14. 20 Viva / Interview Questions with Answers

1. **Q: What problem does this project solve?**
   **A:** It predicts industrial machine failures before breakdown using 6 operating readings (`machine_type`, air/process temperature, rotational speed, torque, tool wear) and provides interactive analytics, what-if risk estimation, monitoring simulation, and CSV/TXT reporting (`README.md`, `common.py`).

2. **Q: Why is Streamlit used instead of a separate React + FastAPI stack?**
   **A:** Streamlit (`1.68.0`) enables rapid Python-native development of multipage analytics, interactive Plotly charts, file uploads, caching, and session state in a single codebase without separate frontend/backend boilerplate (`app.py`, `pages/*.py`).

3. **Q: Which dataset is used and what are its exact dimensions and class balance?**
   **A:** The UCI AI4I 2020 Predictive Maintenance Dataset (`dataset/ai4i2020.csv`), containing `10,000` rows, `14` columns, `0` missing values, `9,661` normal rows (`96.61%`), and `339` failure rows (`3.39%`).

4. **Q: How does the app prevent data/target leakage during model training?**
   **A:** Only the 6 sensor/type inputs (`FEATURES` in `common.py`) pass through `ColumnTransformer(..., remainder="drop")` in `train_model.py`. Identifiers (`UDI`, `Product ID`) and failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are strictly excluded.

5. **Q: Why does `canonicalize_columns()` exist in `common.py`?**
   **A:** Users upload CSVs with varying header formats (e.g., `Air temperature [K]` vs `airtemperature`). `_column_key()` strips non-alphanumeric characters and maps aliases (`_ALIASES`) to canonical column names, checking for duplicate mappings and coercing numeric/target types safely.

6. **Q: How are categorical and numeric features preprocessed in the scikit-learn pipeline?**
   **A:** `ColumnTransformer` passes numeric features (`NUMERIC_FEATURES`) through unchanged (`"passthrough"`) and applies `OneHotEncoder(handle_unknown="ignore")` to `machine_type` (`train_model.py`). Feature scaling is unnecessary because Random Forests are scale-invariant.

7. **Q: Why did you choose `RandomForestClassifier` with `class_weight="balanced_subsample"`?**
   **A:** Random Forests capture nonlinear interactions (e.g., torque × tool wear or narrow thermal gaps) without feature scaling, resist overfitting via bagging, and `balanced_subsample` upweights the minority failure class (`3.39%`) per bootstrap tree sample (`train_model.py`).

8. **Q: Why is `Accuracy` (`98.0%`) misleading on its own here, and which metrics matter more?**
   **A:** Because `96.61%` of rows are normal, a trivial all-normal classifier already achieves `96.61%` accuracy. Precision (`0.9375`), Recall (`0.4412`), F1 (`0.6000`), ROC-AUC (`0.9661`), and PR-AUC (`0.7822`) on the `2,000`-row held-out split give an honest view of minority-class detection.

9. **Q: Look at the confusion matrix `[[1930, 2], [38, 30]]`—what do `38` and `2` mean, and how can an operator reduce `38`?**
   **A:** `2` are false alarms (False Positives) and `38` are missed failures (False Negatives) at the `0.50` threshold. Lowering the classification threshold via the interactive threshold slider in `pages/3_Failure_Prediction.py` increases recall (catching more failures) at the cost of more false alarms.

10. **Q: Which sensor signals contribute most to the trained model's predictions?**
    **A:** In `models/failure_model.joblib`, `Torque (Nm)` (`0.3014`), `Rotational Speed (rpm)` (`0.2964`), and `Tool Wear (min)` (`0.2034`) account for ~80.1% of total Gini importance, followed by `Air Temperature` (`0.1054`), `Process Temperature` (`0.0731`), and `Machine Type` (`0.0202` combined).

11. **Q: How does `predict_single()` compute probability and class for custom thresholds?**
    **A:** It builds a 1-row `DataFrame` ordered by `FEATURES`, looks up index `classes.index(1)` from `predict_proba()` (avoiding hardcoded column index assumptions), and returns `int(proba >= threshold)` alongside `proba` (`common.py`).

12. **Q: How do `@st.cache_data` and `@st.cache_resource` improve performance without serving stale files?**
    **A:** `_read_local_csv(path_str, mtime)` and `_load_model_cached(path_str, mtime)` include the file's modification timestamp (`stat().st_mtime`) as a cache key parameter, automatically invalidating when the CSV or `.joblib` file changes, and retraining explicitly calls `st.cache_resource.clear()` (`common.py`, `pages/3_Failure_Prediction.py`).

13. **Q: How does the Parameter Sensitivity Curve ("What-If Sweep") work?**
    **A:** In `pages/3_Failure_Prediction.py`, it constructs a 60-row `DataFrame` holding 5 inputs fixed at the user's current sliders while sweeping the chosen feature across `np.linspace(lo, hi, 60)`, then plots `predict_proba` across that grid alongside the current point and decision threshold line.

14. **Q: How is class imbalance handled in the 2D/3D Operating Envelope plot (`dashboard.py`)?**
    **A:** When filtered rows exceed `sample_limit`, the code keeps **all** failure rows (`TARGET == 1`) first and randomly samples only normal rows (`random_state=42`) to fill the remaining budget, so rare failure clusters are never hidden by downsampling.

15. **Q: How does the Live Telemetry Simulator in `pages/4_Machine_Monitoring.py` work?**
    **A:** It supports two modes: replaying consecutive rows from the loaded dataset, or generating a bounded deterministic random walk (`random.Random(42 + step_num * 17)`) scaled by `stress_factor`, evaluating each step with `predict_single`, updating a dual-axis Plotly trajectory, and logging alerts when risk `>= 30%`.

16. **Q: Why are there derived physics checks (`signal_diagnostics`) if a Random Forest is already predicting?**
    **A:** `signal_diagnostics()` (`common.py`) computes transparent engineering quantities—thermal gap (`Process - Air`) and mechanical power (`Torque × ω`)—to give technicians interpretable context next to the black-box probability score.

17. **Q: Why does `app.py` coexist with `pages/1_Dashboard.py`?**
    **A:** `app.py` is Streamlit's root entrypoint (`streamlit run app.py`), while `pages/1_Dashboard.py` exposes `Dashboard` cleanly in the multipage sidebar menu. Both delegate to `render_dashboard()` in `dashboard.py` so dashboard logic is never duplicated.

18. **Q: What CSS challenge occurred with Streamlit's light theme and `st.tabs`, and how was it solved?**
    **A:** Without `.streamlit/config.toml`, Streamlit's light base rendered white headers, selectboxes, alerts, file uploaders, and `react-aria` tab labels (`[data-testid="stTab"]`). `assets/style.css` scopes light text to dark containers, forces `#000000` black text on all white widget surfaces, targets `[data-testid="stTab"]`/`[role="tab"]` for dark tab pills, and styles Plotly `.modebar` icons/tooltips, while `st.plotly_chart(..., theme=None)` preserves custom dark chart styling.

19. **Q: Why does the project have no SQL database, and what happens to logged predictions on restart?**
    **A:** The project uses file-based persistence (`dataset/ai4i2020.csv`, `models/failure_model.joblib`) and in-memory `st.session_state` (`prediction_records`, `sim_history`) for zero-setup portability. Consequently, session-logged predictions are cleared when the browser session ends or the server restarts unless downloaded via `pages/5_Reports.py`.

20. **Q: What are the top security and reliability gaps if deploying this to a real factory?**
    **A:** Key gaps are `joblib.load()` pickle deserialization trust, lack of authentication/TLS and `0.0.0.0` default binding, no persistent database or automated test suite, single-split evaluation without temporal validation, and the fact that AI4I 2020 is synthetic benchmark data rather than calibrated plant telemetry.
