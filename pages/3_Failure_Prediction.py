from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from common import (
    DISPLAY_NAMES,
    FEATURES,
    MODEL_PATH,
    NUMERIC_FEATURES,
    PRESET_SCENARIOS,
    TARGET,
    apply_plotly_theme,
    assess_risk,
    build_risk_gauge,
    extract_feature_importances,
    load_model,
    load_styles,
    predict_batch,
    predict_single,
    render_sidebar,
    signal_diagnostics,
)
from train_model import train_and_save


st.set_page_config(page_title="Failure Prediction | Machine Intelligence", page_icon="🧠", layout="wide")
load_styles()
data, source, error = render_sidebar()
st.markdown('<div class="eyebrow">MACHINE LEARNING / MODEL & WHAT-IF INFERENCE</div>', unsafe_allow_html=True)
st.title("Machine Failure Prediction")
st.markdown(
    "Train and tune a Random Forest classifier, explore parameter sensitivity live, and score batch CSV files."
)
st.info(
    "Predictions are statistical estimates based on the training data. They are not guarantees "
    "or confirmation of a machine's physical condition."
)

if data is None:
    st.warning(error or "Upload a labeled dataset in the sidebar to train the model.")
    st.stop()

with st.expander("Train / retrain Random Forest & leakage guardrails", expanded=False):
    st.write(
        "Inputs: Machine Type, Air Temperature, Process Temperature, Rotational Speed, Torque, and Tool Wear. "
        "Failure-mode columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) and identifiers are excluded to prevent leakage."
    )
    p1, p2, p3, p4 = st.columns([1, 1, 1, 1.2])
    n_trees = int(p1.number_input("Trees (n_estimators)", min_value=50, max_value=500, value=300, step=50))
    depth_opt = p2.selectbox("Max depth", ["Unlimited", 6, 10, 15, 20], index=0)
    test_pct = int(p3.number_input("Held-out test %", min_value=10, max_value=40, value=20, step=5))
    p4.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
    if p4.button("Train / retrain model", type="primary", width="stretch"):
        with st.spinner("Training and evaluating Random Forest..."):
            try:
                max_depth_val = None if depth_opt == "Unlimited" else int(depth_opt)
                result = train_and_save(
                    data,
                    MODEL_PATH,
                    n_estimators=int(n_trees),
                    max_depth=max_depth_val,
                    test_size=test_pct / 100.0,
                )
                st.session_state["training_message"] = (
                    f"Model trained using {result['training_records']:,} complete labeled records."
                )
                st.cache_resource.clear()
                st.rerun()
            except (ValueError, OSError) as exc:
                st.error(f"Training could not be completed: {exc}")

if st.session_state.get("training_message"):
    st.success(st.session_state.pop("training_message"))

model = load_model()
if model is None:
    st.warning("No trained model is available. Expand the training panel above to train one.")
    st.stop()

tab_whatif, tab_eval, tab_batch = st.tabs(
    ["🎛️ Live What-If Predictor", "📊 Model Performance & Threshold", "📦 Batch CSV Scoring"]
)

type_options = sorted(data["machine_type"].dropna().astype(str).unique()) or ["M"]

with tab_whatif:
    st.markdown("Choose a preset or sample row, then enter sensor values manually to calculate estimated risk and sensitivity.")
    preset_cols = st.columns([1.6, 1.0, 1.0])
    chosen_preset = preset_cols[0].selectbox(
        "Scenario preset",
        ["Custom"] + list(PRESET_SCENARIOS.keys()),
        key="pred_preset",
    )
    st.session_state.setdefault("wf_type", type_options[0])
    st.session_state.setdefault("wf_wear", 45)
    st.session_state.setdefault("wf_air", 298.5)
    st.session_state.setdefault("wf_proc", 308.8)
    st.session_state.setdefault("wf_rpm", 1520)
    st.session_state.setdefault("wf_torque", 40.0)
    st.session_state.setdefault("wf_thresh", 0.50)
    if chosen_preset != "Custom" and st.session_state.get("_last_pred_preset") != chosen_preset:
        preset = PRESET_SCENARIOS[chosen_preset]
        st.session_state["wf_type"] = preset["machine_type"]
        st.session_state["wf_air"] = float(preset["air_temperature"])
        st.session_state["wf_proc"] = float(preset["process_temperature"])
        st.session_state["wf_rpm"] = int(preset["rotational_speed"])
        st.session_state["wf_torque"] = float(preset["torque"])
        st.session_state["wf_wear"] = int(preset["tool_wear"])
        st.session_state["_last_pred_preset"] = chosen_preset

    if preset_cols[1].button("Load random Normal row", width="stretch"):
        pool = data[data[TARGET].eq(0)].dropna(subset=FEATURES)
        if not pool.empty:
            row = pool.sample(n=1).iloc[0]
            st.session_state["wf_type"] = str(row["machine_type"])
            st.session_state["wf_air"] = float(row["air_temperature"])
            st.session_state["wf_proc"] = float(row["process_temperature"])
            st.session_state["wf_rpm"] = int(row["rotational_speed"])
            st.session_state["wf_torque"] = float(row["torque"])
            st.session_state["wf_wear"] = int(row["tool_wear"])
            st.session_state["_last_pred_preset"] = "Custom"
            st.rerun()

    if preset_cols[2].button("Load random Failure row", width="stretch"):
        pool = data[data[TARGET].eq(1)].dropna(subset=FEATURES)
        if not pool.empty:
            row = pool.sample(n=1).iloc[0]
            st.session_state["wf_type"] = str(row["machine_type"])
            st.session_state["wf_air"] = float(row["air_temperature"])
            st.session_state["wf_proc"] = float(row["process_temperature"])
            st.session_state["wf_rpm"] = int(row["rotational_speed"])
            st.session_state["wf_torque"] = float(row["torque"])
            st.session_state["wf_wear"] = int(row["tool_wear"])
            st.session_state["_last_pred_preset"] = "Custom"
            st.rerun()

    left_inputs, right_result = st.columns([1.3, 1.0])
    with left_inputs:
        r1a, r1b = st.columns(2)
        wf_type = r1a.selectbox("Machine Type", type_options, key="wf_type")
        wf_wear = int(r1b.number_input("Tool Wear (min)", min_value=0, max_value=500, step=1, key="wf_wear"))
        r2a, r2b = st.columns(2)
        wf_air = float(r2a.number_input("Air Temperature (K)", min_value=250.0, max_value=350.0, step=0.1, format="%.2f", key="wf_air"))
        wf_proc = float(r2b.number_input("Process Temperature (K)", min_value=250.0, max_value=400.0, step=0.1, format="%.2f", key="wf_proc"))
        r3a, r3b = st.columns(2)
        wf_rpm = int(r3a.number_input("Rotational Speed (rpm)", min_value=0, max_value=10000, step=10, key="wf_rpm"))
        wf_torque = float(r3b.number_input("Torque (Nm)", min_value=0.0, max_value=500.0, step=0.5, format="%.2f", key="wf_torque"))
        wf_threshold = float(st.number_input("Alert decision threshold", min_value=0.05, max_value=0.95, step=0.05, format="%.2f", key="wf_thresh"))

    readings = {
        "machine_type": wf_type,
        "air_temperature": wf_air,
        "process_temperature": wf_proc,
        "rotational_speed": wf_rpm,
        "torque": wf_torque,
        "tool_wear": wf_wear,
    }
    try:
        pred_class, proba = predict_single(model, readings, threshold=wf_threshold)
    except (ValueError, KeyError, IndexError) as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

    risk_label, pill_cls, action = assess_risk(proba)
    with right_result:
        st.plotly_chart(build_risk_gauge(proba), width="stretch", theme=None)
        st.markdown(
            f'<div style="text-align:center;margin-top:-10px;">'
            f'<span class="status-pill {pill_cls}">{risk_label} Risk · Predicted: {"Failure" if pred_class else "Normal"} (at ≥{wf_threshold:.0%})</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.markdown("")
        if st.button("Log this estimate to Reports", width="stretch"):
            record = dict(readings)
            record.update({
                "estimated_class": pred_class,
                "failure_probability": proba,
                "risk_category": risk_label,
                "suggested_action": action,
                "prediction_time_utc": datetime.now(timezone.utc).isoformat(),
                "source": "What-If prediction",
            })
            st.session_state.setdefault("prediction_records", []).append(record)
            st.success("Added to session prediction log (available in Reports).")

    for note in signal_diagnostics(readings):
        st.caption(f"• {note}")

    st.markdown("#### Parameter Sensitivity Curve (What-If Sweep)")
    sweep_feature = st.selectbox(
        "Sweep parameter across operating range (holding all other inputs fixed)",
        NUMERIC_FEATURES,
        index=NUMERIC_FEATURES.index("torque"),
        format_func=lambda c: DISPLAY_NAMES[c],
    )
    sweep_bounds = {
        "air_temperature": (294.0, 306.0),
        "process_temperature": (304.0, 315.0),
        "rotational_speed": (1100.0, 2900.0),
        "torque": (5.0, 80.0),
        "tool_wear": (0.0, 260.0),
    }
    lo, hi = sweep_bounds[sweep_feature]
    grid = np.linspace(lo, hi, 60)
    sweep_df = pd.DataFrame([readings] * len(grid), columns=FEATURES)
    sweep_df[sweep_feature] = grid
    classes = list(model["pipeline"].named_steps["classifier"].classes_)
    sweep_probs = model["pipeline"].predict_proba(sweep_df)[:, classes.index(1)] * 100.0

    fig_sweep = go.Figure()
    fig_sweep.add_trace(
        go.Scatter(
            x=grid,
            y=sweep_probs,
            mode="lines",
            line=dict(color="#c8e629", width=3),
            fill="tozeroy",
            fillcolor="rgba(200, 230, 41, 0.14)",
            name="Failure Probability (%)",
        )
    )
    fig_sweep.add_trace(
        go.Scatter(
            x=[readings[sweep_feature]],
            y=[proba * 100.0],
            mode="markers",
            marker=dict(size=12, color="#ff5252", line=dict(color="#ffffff", width=2)),
            name="Current setting",
        )
    )
    fig_sweep.add_hline(
        y=wf_threshold * 100.0,
        line_dash="dash",
        line_color="#1ec8ff",
        annotation_text=f"Decision threshold ({wf_threshold:.0%})",
    )
    fig_sweep.update_layout(
        title=f"Failure Risk Response vs {DISPLAY_NAMES[sweep_feature]}",
        xaxis_title=DISPLAY_NAMES[sweep_feature],
        yaxis_title="Estimated Failure Probability (%)",
        yaxis=dict(range=[0, 102]),
        margin=dict(t=45, b=20),
    )
    st.plotly_chart(apply_plotly_theme(fig_sweep, 330), width="stretch", theme=None)

with tab_eval:
    metrics = model.get("metrics") or {}
    if not metrics:
        st.info("No held-out metrics stored in this model bundle. Retrain above to view evaluation details.")
    else:
        has_curves = "test_labels" in metrics and "test_probabilities" in metrics
        if has_curves:
            eval_thresh = float(st.number_input(
                "Explore classification threshold on held-out test set",
                min_value=0.05,
                max_value=0.95,
                value=0.50,
                step=0.05,
                format="%.2f",
                key="eval_thresh",
            ))
            y_true = np.array(metrics["test_labels"])
            y_prob = np.array(metrics["test_probabilities"])
            y_pred = (y_prob >= eval_thresh).astype(int)
            acc = accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            matrix = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
        else:
            st.caption("Showing saved default-threshold (0.50) metrics. Click **Train / retrain model** above to unlock interactive threshold tuning and ROC/PR curves.")
            acc = metrics.get("accuracy", 0.0)
            prec = metrics.get("precision", 0.0)
            rec = metrics.get("recall", 0.0)
            f1 = metrics.get("f1", 0.0)
            matrix = metrics.get("confusion_matrix", [])

        score_cols = st.columns(5)
        score_cols[0].metric("Accuracy", f"{acc:.3f}")
        score_cols[1].metric("Precision", f"{prec:.3f}")
        score_cols[2].metric("Recall", f"{rec:.3f}")
        score_cols[3].metric("F1-score", f"{f1:.3f}")
        roc_auc_val = metrics.get("roc_auc")
        score_cols[4].metric("ROC-AUC", f"{roc_auc_val:.3f}" if roc_auc_val is not None else "—")

        ev_left, ev_right = st.columns(2)
        if len(matrix) == 2:
            matrix_fig = px.imshow(
                matrix,
                text_auto=True,
                x=["Predicted normal", "Predicted failure"],
                y=["Actual normal", "Actual failure"],
                color_continuous_scale="Blues",
                labels={"x": "Predicted class", "y": "Actual class", "color": "Records"},
                title="Held-Out Confusion Matrix",
            )
            matrix_fig.update_layout(margin=dict(t=45, b=20))
            ev_left.plotly_chart(apply_plotly_theme(matrix_fig, 350), width="stretch", theme=None)

        imp_df = extract_feature_importances(model)
        if not imp_df.empty:
            fig_imp = px.bar(
                imp_df,
                x="importance",
                y="feature",
                orientation="h",
                color="importance",
                color_continuous_scale=["#1ec8ff", "#00f5a0", "#c8e629"],
                labels={"importance": "Relative Importance", "feature": "Model Feature"},
                title="Random Forest Feature Importances",
            )
            fig_imp.update_layout(coloraxis_showscale=False, margin=dict(t=45, b=20))
            ev_right.plotly_chart(apply_plotly_theme(fig_imp, 350), width="stretch", theme=None)

        if has_curves and "roc_curve" in metrics and "pr_curve" in metrics:
            c_left, c_right = st.columns(2)
            roc = metrics["roc_curve"]
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name=f"ROC (AUC={metrics['roc_auc']:.3f})", line=dict(color="#1ec8ff", width=2.5))
            )
            fig_roc.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color="#7b93ab", dash="dash"))
            )
            fig_roc.update_layout(title="ROC Curve (Held-Out Test)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", margin=dict(t=45, b=20))
            c_left.plotly_chart(apply_plotly_theme(fig_roc, 330), width="stretch", theme=None)

            pr = metrics["pr_curve"]
            fig_pr = go.Figure()
            fig_pr.add_trace(
                go.Scatter(x=pr["recall"], y=pr["precision"], mode="lines", name=f"PR (AP={metrics['pr_auc']:.3f})", line=dict(color="#00f5a0", width=2.5))
            )
            fig_pr.update_layout(title="Precision–Recall Curve (Held-Out Test)", xaxis_title="Recall", yaxis_title="Precision", margin=dict(t=45, b=20))
            c_right.plotly_chart(apply_plotly_theme(fig_pr, 330), width="stretch", theme=None)

        st.caption(
            f"Train rows: {metrics.get('train_records', '—'):,} · "
            f"Test rows: {metrics.get('test_records', '—'):,} · "
            f"Trained at (UTC): {model.get('trained_at', '—')}"
        )

with tab_batch:
    st.markdown("Score either the active dataset or upload a separate CSV to rank machines by estimated failure risk.")
    b1, b2 = st.columns([1.4, 1.0])
    batch_source = b1.radio("Batch input source", ["Active dataset", "Upload another CSV"], horizontal=True)
    batch_thresh = float(b2.number_input(
        "Batch failure threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        format="%.2f",
        key="batch_thresh",
    ))

    target_frame = None
    if batch_source == "Active dataset":
        target_frame = data
    else:
        batch_file = st.file_uploader("Upload CSV with machine readings", type=["csv"], key="batch_csv")
        if batch_file is not None:
            from common import canonicalize_columns
            try:
                raw_batch = pd.read_csv(batch_file)
                target_frame = canonicalize_columns(raw_batch)
            except Exception as exc:
                st.error(f"Could not read uploaded CSV: {exc}")

    if target_frame is not None:
        missing_feats = [f for f in FEATURES if f not in target_frame.columns]
        if missing_feats:
            st.error("Missing required feature columns: " + ", ".join(missing_feats))
        else:
            scored = predict_batch(model, target_frame, threshold=batch_thresh)
            if scored.empty:
                st.info("No complete feature rows found to score.")
            else:
                scored_sorted = scored.sort_values("failure_probability", ascending=False).reset_index(drop=True)
                flagged = int(scored_sorted["estimated_class"].eq(1).sum())
                m1, m2, m3 = st.columns(3)
                m1.metric("Rows scored", f"{len(scored_sorted):,}")
                m2.metric("Flagged as Failure", f"{flagged:,}")
                m3.metric("Highest Probability", f"{scored_sorted['failure_probability'].max():.1%}")

                st.dataframe(scored_sorted.head(100), width="stretch", hide_index=True)
                st.download_button(
                    "Download full batch predictions (CSV)",
                    data=scored_sorted.to_csv(index=False).encode("utf-8"),
                    file_name="batch_failure_predictions.csv",
                    mime="text/csv",
                    width="stretch",
                )
