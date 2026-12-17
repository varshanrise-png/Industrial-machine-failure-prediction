"""Shared data loading, validation, styling, visualization, and model helpers."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "dataset" / "ai4i2020.csv"
MODEL_PATH = ROOT / "models" / "failure_model.joblib"

FEATURES = [
    "machine_type",
    "air_temperature",
    "process_temperature",
    "rotational_speed",
    "torque",
    "tool_wear",
]
NUMERIC_FEATURES = FEATURES[1:]
TARGET = "machine_failure"
DISPLAY_NAMES = {
    "machine_type": "Machine Type",
    "air_temperature": "Air Temperature (K)",
    "process_temperature": "Process Temperature (K)",
    "rotational_speed": "Rotational Speed (rpm)",
    "torque": "Torque (Nm)",
    "tool_wear": "Tool Wear (min)",
    "machine_failure": "Machine Failure",
}
FAILURE_MODE_NAMES = {
    "TWF": "Tool Wear Failure (TWF)",
    "HDF": "Heat Dissipation Failure (HDF)",
    "PWF": "Power Failure (PWF)",
    "OSF": "Overstrain Failure (OSF)",
    "RNF": "Random Failure (RNF)",
}
PRESET_SCENARIOS: dict[str, dict[str, Any]] = {
    "Normal Baseline": {
        "machine_type": "M",
        "air_temperature": 298.5,
        "process_temperature": 308.8,
        "rotational_speed": 1520,
        "torque": 40.0,
        "tool_wear": 45,
        "description": "Balanced thermal differential, moderate speed & torque, low tool wear.",
    },
    "Severe Tool Wear": {
        "machine_type": "L",
        "air_temperature": 300.2,
        "process_temperature": 310.1,
        "rotational_speed": 1410,
        "torque": 52.0,
        "tool_wear": 225,
        "description": "Extended tool wear (>200 min) combined with elevated torque load.",
    },
    "Heat Dissipation Risk": {
        "machine_type": "M",
        "air_temperature": 303.4,
        "process_temperature": 310.8,
        "rotational_speed": 1310,
        "torque": 50.5,
        "tool_wear": 120,
        "description": "Narrow air-to-process temperature gap (<8.6 K) at lower RPM.",
    },
    "High Torque Overstrain": {
        "machine_type": "L",
        "air_temperature": 299.6,
        "process_temperature": 309.5,
        "rotational_speed": 1280,
        "torque": 69.5,
        "tool_wear": 195,
        "description": "Heavy torque load alongside high accumulated tool wear.",
    },
    "High Power Stress": {
        "machine_type": "H",
        "air_temperature": 300.0,
        "process_temperature": 310.0,
        "rotational_speed": 2650,
        "torque": 36.0,
        "tool_wear": 90,
        "description": "High rotational speed generating elevated mechanical power output.",
    },
}

_ALIASES = {
    "machine_type": {"type", "producttype", "machinetype"},
    "air_temperature": {"airtemperaturek", "airtemperature"},
    "process_temperature": {"processtemperaturek", "processtemperature"},
    "rotational_speed": {"rotationalspeedrpm", "rotationalspeed"},
    "torque": {"torquenm", "torque"},
    "tool_wear": {"toolwearmin", "toolwear"},
    "machine_failure": {"machinefailure", "failure", "target"},
}


def _column_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def canonicalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Map AI4I column names and common user aliases to stable internal names."""
    rename: dict[Any, str] = {}
    for column in frame.columns:
        key = _column_key(column)
        for canonical, aliases in _ALIASES.items():
            if key in aliases:
                rename[column] = canonical
                break
    result = frame.rename(columns=rename).copy()
    if result.columns.duplicated().any():
        duplicates = result.columns[result.columns.duplicated()].tolist()
        raise ValueError(f"Multiple columns map to the same field: {', '.join(duplicates)}.")

    for column in NUMERIC_FEATURES:
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")

    if TARGET in result.columns:
        normalized = result[TARGET].astype("string").str.strip().str.lower()
        target_map = {
            "0": 0,
            "0.0": 0,
            "false": 0,
            "no": 0,
            "normal": 0,
            "1": 1,
            "1.0": 1,
            "true": 1,
            "yes": 1,
            "failure": 1,
            "failed": 1,
        }
        result[TARGET] = normalized.map(target_map).astype("Int64")
    return result


def validate_dataset(frame: pd.DataFrame) -> list[str]:
    required = FEATURES + [TARGET]
    missing = [DISPLAY_NAMES.get(name, name) for name in required if name not in frame.columns]
    if missing:
        return ["Missing required column(s): " + ", ".join(missing)]
    if frame.empty:
        return ["The CSV contains no data rows."]
    if frame[TARGET].notna().sum() == 0:
        return ["The Machine Failure column contains no recognizable 0/1 labels."]
    return []


@st.cache_data(show_spinner=False)
def _read_local_csv(path_str: str, mtime: float) -> pd.DataFrame:
    del mtime  # cache key invalidates when file mtime changes
    return pd.read_csv(path_str)


def load_dataset(uploaded_file: Any = None) -> tuple[pd.DataFrame | None, str, str | None]:
    """Load an uploaded CSV or the project's local AI4I CSV."""
    try:
        if uploaded_file is not None:
            uploaded_file.seek(0)
            raw = pd.read_csv(uploaded_file)
            source = getattr(uploaded_file, "name", "Uploaded CSV")
        elif DATASET_PATH.exists():
            raw = _read_local_csv(str(DATASET_PATH), DATASET_PATH.stat().st_mtime)
            source = str(DATASET_PATH)
        else:
            return None, "No dataset", None

        data = canonicalize_columns(raw)
        issues = validate_dataset(data)
        if issues:
            return None, source, " ".join(issues)
        return data, source, None
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        return None, getattr(uploaded_file, "name", "Dataset"), str(exc)


def render_sidebar() -> tuple[pd.DataFrame | None, str, str | None]:
    st.sidebar.markdown("## ⚙️ Machine Intelligence")
    st.sidebar.caption("Interactive industrial analytics & predictive maintenance")
    st.sidebar.markdown("---")
    upload = st.sidebar.file_uploader(
        "Use an AI4I-compatible CSV",
        type=["csv"],
        help="Required: type, six machine readings, and Machine Failure (0/1).",
        key="dataset_upload",
    )
    data, source, error = load_dataset(upload)
    if error:
        st.sidebar.error(error)
    elif data is None:
        st.sidebar.info(
            "No dataset found. Upload a CSV here or run "
            "`python train_model.py --download` from the project folder."
        )
    else:
        st.sidebar.success(f"Loaded {len(data):,} records")
        st.sidebar.caption(f"Source: {Path(source).name}")

    model_bundle = load_model()
    if model_bundle is not None:
        st.sidebar.caption("Model status: Ready (Random Forest)")
    else:
        st.sidebar.caption("Model status: Not trained yet")

    records = st.session_state.get("prediction_records", [])
    if records:
        st.sidebar.markdown("---")
        st.sidebar.caption(f"Session predictions logged: {len(records)}")
        if st.sidebar.button("Clear session logs", width="stretch"):
            st.session_state["prediction_records"] = []
            st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.caption("Model outputs are estimates, not confirmed machine conditions.")
    return data, source, error


def load_styles() -> None:
    css_path = ROOT / "assets" / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def apply_plotly_theme(fig: go.Figure, height: int | None = None) -> go.Figure:
    """Apply consistent cyan-cobalt industrial HUD styling to any Plotly figure."""
    layout_updates: dict[str, Any] = {
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(5, 29, 61, 0.42)",
        "plot_bgcolor": "rgba(4, 24, 52, 0.65)",
        "font": {"family": "Segoe UI, Inter, Arial, sans-serif", "color": "#e6f6ff"},
        "title_font": {"color": "#ffffff", "size": 16},
        "legend": {"font": {"color": "#cbeeff"}},
        "hoverlabel": {
            "bgcolor": "#052347",
            "bordercolor": "#1ec8ff",
            "font": {"color": "#ffffff"},
        },
        "modebar": {
            "bgcolor": "rgba(4, 27, 56, 0.94)",
            "color": "#d7f0ff",
            "activecolor": "#1ec8ff",
        },
    }
    if height is not None:
        layout_updates["height"] = height
    fig.update_layout(**layout_updates)
    fig.update_layout(title={"font": {"color": "#ffffff", "size": 16}})
    fig.update_xaxes(
        gridcolor="rgba(30, 200, 255, 0.14)",
        zerolinecolor="rgba(30, 200, 255, 0.28)",
        tickfont={"color": "#9dd8ff"},
        title_font={"color": "#d7f0ff"},
    )
    fig.update_yaxes(
        gridcolor="rgba(30, 200, 255, 0.14)",
        zerolinecolor="rgba(30, 200, 255, 0.28)",
        tickfont={"color": "#9dd8ff"},
        title_font={"color": "#d7f0ff"},
    )
    return fig


def build_risk_gauge(probability: float, title: str = "Estimated Failure Risk") -> go.Figure:
    """Create a live Plotly indicator gauge for failure probability (0-100%)."""
    pct = max(0.0, min(100.0, probability * 100.0))
    if pct >= 60:
        bar_color = "#ff5252"
    elif pct >= 30:
        bar_color = "#c8e629"
    else:
        bar_color = "#00f5a0"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 34, "color": "#ffffff"}},
            title={"text": title, "font": {"size": 14, "color": "#9dd8ff"}},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": "#1ec8ff",
                    "tickfont": {"color": "#9dd8ff", "size": 11},
                },
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "rgba(5, 29, 61, 0.85)",
                "borderwidth": 1.5,
                "bordercolor": "rgba(30, 200, 255, 0.45)",
                "steps": [
                    {"range": [0, 30], "color": "rgba(0, 245, 160, 0.16)"},
                    {"range": [30, 60], "color": "rgba(200, 230, 41, 0.16)"},
                    {"range": [60, 100], "color": "rgba(255, 82, 82, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": "#1ec8ff", "width": 2.5},
                    "thickness": 0.80,
                    "value": pct,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(5, 29, 61, 0.42)",
        font={"family": "Segoe UI, Inter, Arial, sans-serif", "color": "#e6f6ff"},
        height=245,
        margin=dict(l=34, r=38, t=46, b=16),
    )
    return fig


def assess_risk(probability: float) -> tuple[str, str, str]:
    """Map failure probability to (risk_label, pill_css_class, suggested_action)."""
    if probability >= 0.60:
        return (
            "Elevated",
            "pill-high",
            "Arrange a prompt inspection; review readings and maintenance history with a qualified technician.",
        )
    if probability >= 0.30:
        return (
            "Moderate",
            "pill-mod",
            "Review recent operating trends and schedule a preventive check if elevated readings persist.",
        )
    return (
        "Lower",
        "pill-low",
        "Continue routine monitoring and follow the manufacturer's standard maintenance schedule.",
    )


def signal_diagnostics(readings: dict[str, Any]) -> list[str]:
    """Return transparent engineering calculations derived directly from the entered readings."""
    notes: list[str] = []
    air_t = float(readings["air_temperature"])
    proc_t = float(readings["process_temperature"])
    rpm = float(readings["rotational_speed"])
    torque = float(readings["torque"])
    wear = float(readings["tool_wear"])

    delta_t = proc_t - air_t
    power_w = torque * (rpm * 2.0 * math.pi / 60.0)
    notes.append(f"Thermal differential (Process - Air): {delta_t:.1f} K")
    notes.append(f"Estimated mechanical power: {power_w:,.0f} W")
    if delta_t < 8.6 and rpm < 1380:
        notes.append("Low thermal gap (<8.6 K) paired with low RPM — inspect cooling / heat dissipation.")
    if wear >= 200:
        notes.append("Tool wear is >= 200 min — check cutting tool condition.")
    if power_w < 3500 or power_w > 9000:
        notes.append("Mechanical power sits outside the typical 3,500–9,000 W operating band.")
    if torque * wear > 11000:
        notes.append("High combined torque-wear load (Torque x Tool Wear > 11,000 Nm·min).")
    return notes


@st.cache_resource(show_spinner=False)
def _load_model_cached(path_str: str, mtime: float) -> dict[str, Any]:
    del mtime
    return joblib.load(path_str)


def load_model() -> dict[str, Any] | None:
    if not MODEL_PATH.exists():
        return None
    try:
        bundle = _load_model_cached(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    except (OSError, ValueError, EOFError) as exc:
        st.error(f"Could not load the saved model: {exc}")
        return None
    if not isinstance(bundle, dict) or "pipeline" not in bundle or "features" not in bundle:
        st.error("The saved model file has an unsupported format. Retrain the model.")
        return None
    return bundle


def predict_single(
    model: dict[str, Any],
    readings: dict[str, Any],
    threshold: float = 0.5,
) -> tuple[int, float]:
    """Run single-sample prediction and return (predicted_class, failure_probability)."""
    sample = pd.DataFrame([readings], columns=FEATURES)
    classes = list(model["pipeline"].named_steps["classifier"].classes_)
    proba = float(model["pipeline"].predict_proba(sample)[0][classes.index(1)])
    pred_class = int(proba >= threshold)
    return pred_class, proba


def predict_batch(
    model: dict[str, Any],
    frame: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Run batch predictions on complete feature rows and append probability & class columns."""
    complete = complete_feature_rows(frame)
    if complete.empty:
        return pd.DataFrame()
    scored = complete[FEATURES].copy()
    classes = list(model["pipeline"].named_steps["classifier"].classes_)
    probas = model["pipeline"].predict_proba(scored)[:, classes.index(1)]
    scored["failure_probability"] = probas
    scored["estimated_class"] = (probas >= threshold).astype(int)
    scored["risk_category"] = [assess_risk(p)[0] for p in probas]
    return scored


def extract_feature_importances(model: dict[str, Any]) -> pd.DataFrame:
    """Extract sorted feature importances from the trained sklearn pipeline."""
    pipeline = model["pipeline"]
    pre = pipeline.named_steps["preprocessing"]
    clf = pipeline.named_steps["classifier"]
    if not hasattr(clf, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance"])

    names: list[str] = []
    for name in pre.get_feature_names_out():
        if name.startswith("numeric__"):
            raw = name.removeprefix("numeric__")
            names.append(DISPLAY_NAMES.get(raw, raw))
        elif name.startswith("categorical__machine_type_"):
            suffix = name.removeprefix("categorical__machine_type_")
            names.append(f"Machine Type = {suffix}")
        else:
            names.append(name)

    df = pd.DataFrame({"feature": names, "importance": clf.feature_importances_})
    return df.sort_values("importance", ascending=True).reset_index(drop=True)


def complete_feature_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Return records with all model inputs present and usable."""
    clean = frame.copy()
    for column in NUMERIC_FEATURES:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    clean["machine_type"] = clean["machine_type"].astype("string").str.strip()
    clean = clean.dropna(subset=FEATURES)
    return clean.loc[clean["machine_type"].ne("")]


def training_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    clean = complete_feature_rows(frame)
    clean = clean.dropna(subset=[TARGET])
    return clean[FEATURES], clean[TARGET].astype(int)
