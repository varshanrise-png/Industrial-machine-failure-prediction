from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import streamlit as st

from common import (
    TARGET,
    apply_plotly_theme,
    assess_risk,
    load_model,
    load_styles,
    predict_batch,
    render_sidebar,
)


st.set_page_config(page_title="Reports | Machine Intelligence", page_icon="📄", layout="wide")
load_styles()
data, source, error = render_sidebar()
st.markdown('<div class="eyebrow">REPORTING / ANALYTICS & EXPORTS</div>', unsafe_allow_html=True)
st.title("Interactive Reports & Exports")
st.markdown("Filter failure analytics, review session or batch predictions, and export formatted summaries.")

if data is None:
    st.warning(error or "Upload an AI4I-compatible CSV in the sidebar to generate reports.")
    st.stop()

labeled = data.dropna(subset=[TARGET])
failures = int(labeled[TARGET].eq(1).sum())
failure_rate = 100 * failures / len(labeled) if len(labeled) else 0.0

one, two, three, four = st.columns(4)
one.metric("Analyzed records", f"{len(data):,}")
two.metric("Labeled records", f"{len(labeled):,}")
three.metric("Failure records", f"{failures:,}")
four.metric("Observed failure rate", f"{failure_rate:.2f}%")
st.caption(f"Source: {source}")

st.markdown("### Failure analysis by machine type & wear stage")
if not labeled.empty:
    c_left, c_right = st.columns(2)
    type_failure = (
        labeled.groupby("machine_type", dropna=False)[TARGET]
        .agg(["count", "sum", "mean"])
        .reset_index()
        .rename(columns={"count": "Labeled records", "sum": "Failures", "mean": "Failure fraction"})
    )
    type_failure["Failure rate (%)"] = 100 * type_failure["Failure fraction"]
    fig = px.bar(
        type_failure,
        x="machine_type",
        y="Failure rate (%)",
        text_auto=".2f",
        labels={"machine_type": "Machine type"},
        color="Failure rate (%)",
        color_continuous_scale=["#1ec8ff", "#c8e629", "#ff5252"],
        title="Observed Failure Rate by Machine Type",
    )
    fig.update_layout(coloraxis_showscale=False, margin=dict(t=45, b=20))
    c_left.plotly_chart(apply_plotly_theme(fig, 340), width="stretch", theme=None)

    wear_labeled = labeled.dropna(subset=["tool_wear"]).copy()
    if not wear_labeled.empty:
        wear_labeled["Wear bin"] = pd.cut(
            wear_labeled["tool_wear"],
            bins=[-1, 50, 100, 150, 200, 1000],
            labels=["0-50", "51-100", "101-150", "151-200", "200+"],
        )
        wear_summary = (
            wear_labeled.groupby("Wear bin", observed=False)[TARGET]
            .agg(["count", "mean"])
            .reset_index()
        )
        wear_summary["Failure rate (%)"] = 100 * wear_summary["mean"]
        fig_wear = px.bar(
            wear_summary,
            x="Wear bin",
            y="Failure rate (%)",
            text_auto=".2f",
            labels={"Wear bin": "Tool wear window (min)"},
            color="Failure rate (%)",
            color_continuous_scale=["#1ec8ff", "#c8e629", "#ff5252"],
            title="Observed Failure Rate by Tool Wear Window",
        )
        fig_wear.update_layout(coloraxis_showscale=False, margin=dict(t=45, b=20))
        c_right.plotly_chart(apply_plotly_theme(fig_wear, 340), width="stretch", theme=None)

    st.dataframe(type_failure.drop(columns=["Failure fraction"]), width="stretch", hide_index=True)
else:
    st.info("No labeled outcomes are available for failure analysis.")

st.markdown("### Interactive prediction report & exports")
model = load_model()
session_rows = st.session_state.get("prediction_records", [])
session_df = pd.DataFrame(session_rows) if session_rows else pd.DataFrame()
batch_df = predict_batch(model, data) if model is not None else pd.DataFrame()
if not batch_df.empty:
    batch_df["source"] = "Dataset batch estimate"
    batch_df["prediction_time_utc"] = datetime.now(timezone.utc).isoformat()

source_options = []
if not session_df.empty:
    source_options.append("Session predictions")
if not batch_df.empty:
    source_options.append("Dataset batch estimates")
if not session_df.empty and not batch_df.empty:
    source_options.append("Combined (Session + Batch)")

if not source_options:
    st.download_button(
        "Download source dataset (CSV)",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name="machine_dataset.csv",
        mime="text/csv",
        width="stretch",
    )
    st.info("Train a model or submit a prediction to unlock prediction analytics and exports.")
    st.stop()

f1, f2, f3 = st.columns([1.3, 1.2, 1.0])
selected_source = f1.selectbox("Prediction source", source_options)
if selected_source == "Session predictions":
    predictions = session_df.copy()
elif selected_source == "Dataset batch estimates":
    predictions = batch_df.copy()
else:
    predictions = pd.concat([session_df, batch_df], ignore_index=True)

if "risk_category" not in predictions.columns and "failure_probability" in predictions.columns:
    predictions["risk_category"] = [assess_risk(p)[0] for p in predictions["failure_probability"]]

all_bands = ["Elevated", "Moderate", "Lower"]
chosen_bands = f2.multiselect("Filter risk band", all_bands, default=all_bands)
all_mtypes = sorted(predictions["machine_type"].dropna().astype(str).unique())
chosen_mtypes = f3.multiselect("Filter machine type", all_mtypes, default=all_mtypes)

filtered_preds = predictions[
    predictions["risk_category"].isin(chosen_bands)
    & predictions["machine_type"].astype(str).isin(chosen_mtypes)
].copy()

if not filtered_preds.empty:
    p_left, p_right = st.columns(2)
    fig_hist = px.histogram(
        filtered_preds,
        x="failure_probability",
        nbins=25,
        color="risk_category",
        color_discrete_map={"Lower": "#00f5a0", "Moderate": "#c8e629", "Elevated": "#ff5252"},
        labels={"failure_probability": "Estimated Failure Probability", "risk_category": "Risk Band"},
        title="Predicted Risk Probability Distribution",
    )
    fig_hist.update_layout(margin=dict(t=45, b=20))
    p_left.plotly_chart(apply_plotly_theme(fig_hist, 320), width="stretch", theme=None)

    band_counts = filtered_preds["risk_category"].value_counts().rename_axis("Risk Band").reset_index(name="Count")
    fig_pie = px.pie(
        band_counts,
        values="Count",
        names="Risk Band",
        hole=0.6,
        color="Risk Band",
        color_discrete_map={"Lower": "#00f5a0", "Moderate": "#c8e629", "Elevated": "#ff5252"},
        title="Risk Band Breakdown",
    )
    fig_pie.update_layout(margin=dict(t=45, b=20))
    p_right.plotly_chart(apply_plotly_theme(fig_pie, 320), width="stretch", theme=None)

    display = filtered_preds.sort_values("failure_probability", ascending=False).head(250).copy()
    if "estimated_class" in display.columns:
        display["estimated_class"] = display["estimated_class"].map({0: "Normal", 1: "Failure"})
    st.dataframe(display, width="stretch", hide_index=True)
else:
    st.warning("No predictions match the active report filters.")

d1, d2, d3 = st.columns(3)
d1.download_button(
    "Download source dataset (CSV)",
    data=data.to_csv(index=False).encode("utf-8"),
    file_name="machine_dataset.csv",
    mime="text/csv",
    width="stretch",
)
d2.download_button(
    "Download filtered predictions (CSV)",
    data=filtered_preds.to_csv(index=False).encode("utf-8"),
    file_name="machine_failure_predictions.csv",
    mime="text/csv",
    width="stretch",
    disabled=filtered_preds.empty,
)
report_lines = [
    "INDUSTRIAL MACHINE FAILURE PREDICTION — SUMMARY REPORT",
    f"Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
    f"Dataset source: {source}",
    f"Dataset records: {len(data):,}",
    f"Labeled records: {len(labeled):,}",
    f"Observed failure records: {failures:,}",
    f"Observed failure rate: {failure_rate:.2f}%",
    f"Prediction source view: {selected_source}",
    f"Filtered prediction rows: {len(filtered_preds):,}",
    f"Elevated risk predictions: {int(filtered_preds['risk_category'].eq('Elevated').sum()) if not filtered_preds.empty else 0:,}",
    f"Moderate risk predictions: {int(filtered_preds['risk_category'].eq('Moderate').sum()) if not filtered_preds.empty else 0:,}",
    f"Lower risk predictions: {int(filtered_preds['risk_category'].eq('Lower').sum()) if not filtered_preds.empty else 0:,}",
    "",
    "Note: Model predictions are statistical estimates, not confirmed machine conditions.",
]
d3.download_button(
    "Download summary report (TXT)",
    data="\n".join(report_lines).encode("utf-8"),
    file_name="machine_failure_report.txt",
    mime="text/plain",
    width="stretch",
)
