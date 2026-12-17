import random
import time
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from common import (
    FEATURES,
    PRESET_SCENARIOS,
    apply_plotly_theme,
    assess_risk,
    build_risk_gauge,
    load_model,
    load_styles,
    predict_batch,
    predict_single,
    render_sidebar,
    signal_diagnostics,
)


st.set_page_config(page_title="Machine Monitoring | Machine Intelligence", page_icon="📡", layout="wide")
load_styles()
data, source, error = render_sidebar()
st.markdown('<div class="eyebrow">OPERATIONS / TELEMETRY & FLEET MONITORING</div>', unsafe_allow_html=True)
st.title("Machine Monitoring")
st.markdown(
    "Simulate live telemetry streams, run instant manual risk checks, and inspect high-risk machines across the dataset."
)
st.info(
    "This tool simulates telemetry and evaluates entered/dataset readings with the trained model. "
    "Outputs are statistical estimates, not live physical sensor connections or confirmed diagnoses."
)

model = load_model()
if model is None:
    st.warning("A trained model is required. Train one on the **Failure Prediction** page.")
    st.stop()

machine_types = (
    sorted(data["machine_type"].dropna().astype(str).unique())
    if data is not None else ["L", "M", "H"]
) or ["M"]

tab_sim, tab_manual, tab_fleet = st.tabs(
    ["📡 Live Telemetry Simulator", "🩺 Instant Manual Check", "🏭 Fleet Watchlist"]
)


def _next_simulated_reading(history: list[dict], sim_mode: str, sim_type: str, stress_factor: float) -> dict:
    step_num = len(history) + 1
    if sim_mode == "Replay dataset sequence" and data is not None:
        clean = data.dropna(subset=FEATURES).reset_index(drop=True)
        if not clean.empty:
            idx = (step_num - 1) % len(clean)
            row = clean.iloc[idx]
            return {
                "step": step_num,
                "machine_type": str(row["machine_type"]),
                "air_temperature": float(row["air_temperature"]),
                "process_temperature": float(row["process_temperature"]),
                "rotational_speed": int(row["rotational_speed"]),
                "torque": float(row["torque"]),
                "tool_wear": int(row["tool_wear"]),
            }

    prev = history[-1] if history else {
        "air_temperature": 298.5,
        "process_temperature": 308.8,
        "rotational_speed": 1520,
        "torque": 39.0,
        "tool_wear": 20,
    }
    rng = random.Random(42 + step_num * 17)
    air_t = round(min(308.0, max(295.0, prev["air_temperature"] + rng.uniform(-0.2, 0.28 * stress_factor))), 1)
    proc_t = round(min(316.0, max(304.0, prev["process_temperature"] + rng.uniform(-0.15, 0.22 * stress_factor))), 1)
    rpm = int(min(2800, max(1150, prev["rotational_speed"] + rng.randint(-45, 45))))
    torque = round(min(78.0, max(18.0, prev["torque"] + rng.uniform(-1.8, 2.6 * stress_factor))), 1)
    wear = int(min(260, prev["tool_wear"] + rng.randint(3, max(4, int(8 * stress_factor)))))
    return {
        "step": step_num,
        "machine_type": sim_type,
        "air_temperature": air_t,
        "process_temperature": proc_t,
        "rotational_speed": rpm,
        "torque": torque,
        "tool_wear": wear,
    }


def _append_sim_step(sim_mode: str, sim_type: str, stress_factor: float) -> None:
    history = st.session_state.setdefault("sim_history", [])
    reading = _next_simulated_reading(history, sim_mode, sim_type, stress_factor)
    model_input = {k: reading[k] for k in FEATURES}
    pred_class, proba = predict_single(model, model_input)
    risk_label, _, action = assess_risk(proba)
    reading.update({
        "estimated_class": pred_class,
        "failure_probability": proba,
        "risk_category": risk_label,
        "suggested_action": action,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%H:%M:%S"),
    })
    history.append(reading)


def _render_sim_dashboard(container) -> None:
    history = st.session_state.get("sim_history", [])
    with container.container():
        if not history:
            st.info("Click **Step +1**, **Advance +10**, or **Stream 12 Live Steps** to start telemetry playback.")
            return

        latest = history[-1]
        proba = latest["failure_probability"]
        risk_label, pill_cls, action = assess_risk(proba)

        top_l, top_r = st.columns([1.0, 1.5])
        with top_l:
            st.plotly_chart(build_risk_gauge(proba, f"Step #{latest['step']} Risk"), width="stretch", theme=None)
            st.markdown(
                f'<div style="text-align:center;margin-top:-10px;">'
                f'<span class="status-pill {pill_cls}">{risk_label} Risk · Type {latest["machine_type"]}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with top_r:
            m1, m2, m3 = st.columns(3)
            m1.metric("Rotational Speed", f"{latest['rotational_speed']:,} rpm")
            m2.metric("Torque", f"{latest['torque']:.1f} Nm")
            m3.metric("Tool Wear", f"{latest['tool_wear']} min")
            m4, m5, m6 = st.columns(3)
            m4.metric("Air Temp", f"{latest['air_temperature']:.1f} K")
            m5.metric("Process Temp", f"{latest['process_temperature']:.1f} K")
            m6.metric("Thermal Gap", f"{latest['process_temperature'] - latest['air_temperature']:.1f} K")
            st.markdown(f"**Suggested next step:** {action}")

        hist_df = pd.DataFrame(history)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Scatter(
                x=hist_df["step"],
                y=hist_df["failure_probability"] * 100.0,
                name="Failure Risk (%)",
                mode="lines+markers",
                line=dict(color="#ff5252", width=3),
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=hist_df["step"],
                y=hist_df["torque"],
                name="Torque (Nm)",
                mode="lines",
                line=dict(color="#1ec8ff", width=2, dash="dot"),
            ),
            secondary_y=True,
        )
        fig.add_trace(
            go.Scatter(
                x=hist_df["step"],
                y=hist_df["tool_wear"],
                name="Tool Wear (min)",
                mode="lines",
                line=dict(color="#c8e629", width=2),
            ),
            secondary_y=True,
        )
        fig.add_hline(y=60, line_dash="dash", line_color="#ff5252", annotation_text="Elevated (60%)")
        fig.add_hline(y=30, line_dash="dot", line_color="#c8e629", annotation_text="Moderate (30%)")
        fig.update_layout(
            title="Simulated Telemetry & Risk Trajectory",
            xaxis_title="Telemetry Step",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=55, b=20),
        )
        fig.update_yaxes(title_text="Failure Risk (%)", range=[0, 102], secondary_y=False)
        fig.update_yaxes(title_text="Torque (Nm) / Tool Wear (min)", secondary_y=True)
        st.plotly_chart(apply_plotly_theme(fig, 340), width="stretch", theme=None)

        alerts = hist_df[hist_df["failure_probability"] >= 0.30].sort_values("step", ascending=False)
        if not alerts.empty:
            st.markdown("#### Alert Event Log (≥30% Risk)")
            st.dataframe(
                alerts[["step", "timestamp_utc", "machine_type", "torque", "tool_wear", "failure_probability", "risk_category"]].head(10),
                width="stretch",
                hide_index=True,
            )


with tab_sim:
    s1, s2, s3 = st.columns([1.2, 0.9, 1.1])
    sim_mode = s1.radio(
        "Telemetry source",
        ["Synthetic wear progression", "Replay dataset sequence"],
        horizontal=True,
    )
    sim_type = s2.selectbox("Machine Type", machine_types, key="sim_type")
    stress_factor = float(s3.number_input(
        "Wear & load stress factor",
        min_value=0.5,
        max_value=2.0,
        value=1.1,
        step=0.1,
        format="%.1f",
    ))

    b1, b2, b3, b4 = st.columns(4)
    step_once = b1.button("Step +1", width="stretch")
    step_ten = b2.button("Advance +10", width="stretch")
    stream_live = b3.button("Stream 12 Live Steps", type="primary", width="stretch")
    reset_sim = b4.button("Reset Telemetry", width="stretch")

    if reset_sim:
        st.session_state["sim_history"] = []
        st.rerun()

    if step_once:
        _append_sim_step(sim_mode, sim_type, stress_factor)
    elif step_ten:
        for _ in range(10):
            _append_sim_step(sim_mode, sim_type, stress_factor)

    sim_placeholder = st.empty()
    if stream_live:
        for _ in range(12):
            _append_sim_step(sim_mode, sim_type, stress_factor)
            _render_sim_dashboard(sim_placeholder)
            time.sleep(0.22)
    else:
        _render_sim_dashboard(sim_placeholder)


with tab_manual:
    st.markdown("Enter machine readings manually (or pick a preset) to inspect risk bands and actionable guidance.")
    p_col, _ = st.columns([1.5, 2.5])
    mon_preset = p_col.selectbox("Scenario preset", ["Custom"] + list(PRESET_SCENARIOS.keys()), key="mon_preset")
    st.session_state.setdefault("mon_type", machine_types[0])
    st.session_state.setdefault("mon_wear", 45)
    st.session_state.setdefault("mon_air", 300.0)
    st.session_state.setdefault("mon_proc", 310.0)
    st.session_state.setdefault("mon_rpm", 1500)
    st.session_state.setdefault("mon_torque", 40.0)
    if mon_preset != "Custom" and st.session_state.get("_last_mon_preset") != mon_preset:
        preset = PRESET_SCENARIOS[mon_preset]
        st.session_state["mon_type"] = preset["machine_type"]
        st.session_state["mon_air"] = float(preset["air_temperature"])
        st.session_state["mon_proc"] = float(preset["process_temperature"])
        st.session_state["mon_rpm"] = int(preset["rotational_speed"])
        st.session_state["mon_torque"] = float(preset["torque"])
        st.session_state["mon_wear"] = int(preset["tool_wear"])
        st.session_state["_last_mon_preset"] = mon_preset

    left_m, right_m = st.columns([1.3, 1.0])
    with left_m:
        m_a, m_b = st.columns(2)
        m_type = m_a.selectbox("Machine Type", machine_types, key="mon_type")
        m_wear = int(m_b.number_input("Tool Wear (min)", min_value=0, max_value=500, step=1, key="mon_wear"))
        m_c, m_d = st.columns(2)
        m_air = float(m_c.number_input("Air Temperature (K)", min_value=250.0, max_value=350.0, step=0.1, format="%.2f", key="mon_air"))
        m_proc = float(m_d.number_input("Process Temperature (K)", min_value=250.0, max_value=400.0, step=0.1, format="%.2f", key="mon_proc"))
        m_e, m_f = st.columns(2)
        m_rpm = int(m_e.number_input("Rotational Speed (rpm)", min_value=0, max_value=10000, step=10, key="mon_rpm"))
        m_torque = float(m_f.number_input("Torque (Nm)", min_value=0.0, max_value=500.0, step=0.5, format="%.2f", key="mon_torque"))

    manual_sample = {
        "machine_type": m_type,
        "air_temperature": m_air,
        "process_temperature": m_proc,
        "rotational_speed": m_rpm,
        "torque": m_torque,
        "tool_wear": m_wear,
    }
    pred_class, proba = predict_single(model, manual_sample)
    risk_label, pill_cls, action = assess_risk(proba)

    with right_m:
        st.plotly_chart(build_risk_gauge(proba), width="stretch", theme=None)
        st.markdown(
            f'<div style="text-align:center;margin-top:-10px;">'
            f'<span class="status-pill {pill_cls}">{risk_label} Risk · Class: {"Failure" if pred_class else "Normal"}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.markdown("")
        if st.button("Save check to Reports", type="primary", width="stretch"):
            record = dict(manual_sample)
            record.update({
                "estimated_class": pred_class,
                "failure_probability": proba,
                "risk_category": risk_label,
                "suggested_action": action,
                "prediction_time_utc": datetime.now(timezone.utc).isoformat(),
                "source": "Machine monitoring",
            })
            st.session_state.setdefault("prediction_records", []).append(record)
            st.success("Monitoring check saved to session logs.")

    st.markdown(f"**Suggested next step:** {action}")
    for note in signal_diagnostics(manual_sample):
        st.caption(f"• {note}")
    st.caption("Risk bands are demonstration guidance, not certified safety thresholds or a diagnosis.")


with tab_fleet:
    if data is None:
        st.info("Load a dataset in the sidebar to inspect fleet-wide risk watchlists.")
    else:
        scored_fleet = predict_batch(model, data)
        if scored_fleet.empty:
            st.info("No complete machine rows available to score.")
        else:
            if "Product ID" in data.columns:
                scored_fleet.insert(0, "Product ID", data.loc[scored_fleet.index, "Product ID"].values)
            f1, f2, f3 = st.columns([1.2, 1.0, 1.0])
            band_filter = f1.multiselect(
                "Risk category",
                options=["Elevated", "Moderate", "Lower"],
                default=["Elevated", "Moderate"],
            )
            type_filter = f2.multiselect(
                "Machine Type",
                options=machine_types,
                default=machine_types,
                key="fleet_types",
            )
            top_n = int(f3.number_input("Rows to display", min_value=10, max_value=200, value=30, step=10))

            watch = scored_fleet[
                scored_fleet["risk_category"].isin(band_filter)
                & scored_fleet["machine_type"].astype(str).isin(type_filter)
            ].sort_values("failure_probability", ascending=False)

            w1, w2, w3 = st.columns(3)
            w1.metric("Elevated Risk Units", f"{int(scored_fleet['risk_category'].eq('Elevated').sum()):,}")
            w2.metric("Moderate Risk Units", f"{int(scored_fleet['risk_category'].eq('Moderate').sum()):,}")
            w3.metric("Lower Risk Units", f"{int(scored_fleet['risk_category'].eq('Lower').sum()):,}")

            if watch.empty:
                st.success("No machines match the selected watchlist risk bands.")
            else:
                st.dataframe(watch.head(top_n), width="stretch", hide_index=True)
