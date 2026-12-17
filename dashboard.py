"""Interactive home dashboard view."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from common import (
    DISPLAY_NAMES,
    FAILURE_MODE_NAMES,
    NUMERIC_FEATURES,
    PRESET_SCENARIOS,
    TARGET,
    apply_plotly_theme,
    assess_risk,
    build_risk_gauge,
    load_model,
    predict_single,
    signal_diagnostics,
)


def _init_dash_filters(data: pd.DataFrame) -> tuple[list[str], float, float]:
    all_types = sorted(data["machine_type"].dropna().astype(str).unique())
    wear_series = data["tool_wear"].dropna()
    wear_min = float(wear_series.min()) if not wear_series.empty else 0.0
    wear_max = float(wear_series.max()) if not wear_series.empty else 300.0
    if wear_min == wear_max:
        wear_max = wear_min + 1.0
    return all_types, wear_min, wear_max


def render_dashboard(data: pd.DataFrame | None, source: str, error: str | None = None) -> None:
    st.markdown('<div class="eyebrow">INDUSTRIAL ANALYTICS / COMMAND CENTER</div>', unsafe_allow_html=True)
    st.title("Machine Health Dashboard")
    st.markdown(
        "Filter operating regimes, inspect 2D/3D sensor envelopes, and test failure risk in real time."
    )

    if error:
        st.warning(f"Dataset not loaded: {error}")
    if data is None:
        st.info(
            "Load an AI4I-compatible CSV using the sidebar to populate the dashboard. "
            "For the official dataset, see the setup instructions in README.md."
        )
        return

    all_types, wear_min, wear_max = _init_dash_filters(data)
    torque_series = data["torque"].dropna()
    torque_min = float(torque_series.min()) if not torque_series.empty else 0.0
    torque_max = float(torque_series.max()) if not torque_series.empty else 100.0
    if torque_min == torque_max:
        torque_max = torque_min + 1.0

    with st.expander("Interactive dashboard filters", expanded=True):
        f1, f2a, f2b, f3a, f3b, f4 = st.columns([1.25, 0.85, 0.85, 0.85, 0.85, 0.9])
        selected_types = f1.multiselect(
            "Machine Type",
            options=all_types,
            default=all_types,
            key="dash_types",
        )
        wear_lo = f2a.number_input(
            "Tool Wear Min",
            min_value=float(wear_min),
            max_value=float(wear_max),
            value=float(wear_min),
            step=5.0,
            key="dash_wear_min",
        )
        wear_hi = f2b.number_input(
            "Tool Wear Max",
            min_value=float(wear_min),
            max_value=float(wear_max),
            value=float(wear_max),
            step=5.0,
            key="dash_wear_max",
        )
        torque_lo = f3a.number_input(
            "Torque Min (Nm)",
            min_value=float(torque_min),
            max_value=float(torque_max),
            value=float(torque_min),
            step=1.0,
            key="dash_torque_min",
        )
        torque_hi = f3b.number_input(
            "Torque Max (Nm)",
            min_value=float(torque_min),
            max_value=float(torque_max),
            value=float(torque_max),
            step=1.0,
            key="dash_torque_max",
        )
        status_choice = f4.selectbox(
            "Outcome",
            ["All", "Normal", "Failure"],
            key="dash_status",
        )
        wear_range = (min(wear_lo, wear_hi), max(wear_lo, wear_hi))
        torque_range = (min(torque_lo, torque_hi), max(torque_lo, torque_hi))

    filtered = data.copy()
    if selected_types:
        filtered = filtered[filtered["machine_type"].astype("string").isin(selected_types)]
    else:
        filtered = filtered.iloc[0:0]
    filtered = filtered[
        filtered["tool_wear"].between(wear_range[0], wear_range[1], inclusive="both")
        & filtered["torque"].between(torque_range[0], torque_range[1], inclusive="both")
    ]
    if status_choice == "Normal":
        filtered = filtered[filtered[TARGET].eq(0)]
    elif status_choice == "Failure":
        filtered = filtered[filtered[TARGET].eq(1)]

    labeled = filtered.dropna(subset=[TARGET])
    failures = int(labeled[TARGET].eq(1).sum())
    normal = int(labeled[TARGET].eq(0).sum())
    fail_rate = 100 * failures / len(labeled) if len(labeled) else 0.0
    avg_temp = filtered["air_temperature"].mean()
    avg_speed = filtered["rotational_speed"].mean()
    avg_proc = filtered["process_temperature"].mean()

    cards = st.columns(5)
    metrics = [
        ("FILTERED RECORDS", f"{len(filtered):,}", f"of {len(data):,} total rows", ""),
        ("FAILURE RECORDS", f"{failures:,}", "Observed failures", "card-coral"),
        ("NORMAL RECORDS", f"{normal:,}", "Observed normal", "card-aqua"),
        ("FAILURE RATE", f"{fail_rate:.2f}%", "Within active filter", "card-lime"),
        ("AVG AIR TEMP", f"{avg_temp:.1f} K" if pd.notna(avg_temp) else "—", "Mean reading", ""),
    ]
    for column, (label, value, note, card_cls) in zip(cards, metrics):
        column.markdown(
            f'<div class="metric-card {card_cls}"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
            unsafe_allow_html=True,
        )

    st.caption(f"Data source: {source} · Active slice: {len(filtered):,} / {len(data):,} records")
    if filtered.empty:
        st.warning("No records match the current filter selection. Widen your filter ranges above.")
        return

    sig1, sig2, sig3, sig4 = st.columns(4)
    sig1.metric("Avg Rotational Speed", f"{avg_speed:,.0f} rpm" if pd.notna(avg_speed) else "—")
    sig2.metric("Avg Process Temp", f"{avg_proc:.1f} K" if pd.notna(avg_proc) else "—")
    sig3.metric("Avg Torque", f"{filtered['torque'].mean():.1f} Nm")
    sig4.metric("Avg Tool Wear", f"{filtered['tool_wear'].mean():.1f} min")

    tab_overview, tab_envelope, tab_sandbox = st.tabs(
        ["📊 Overview & Failure Modes", "🧭 2D / 3D Operating Envelope", "⚡ Live Risk Sandbox"]
    )

    with tab_overview:
        top_left, top_right = st.columns(2)
        if not labeled.empty:
            dist = (
                labeled[TARGET]
                .map({0: "Normal", 1: "Failure"})
                .value_counts()
                .rename_axis("Status")
                .reset_index(name="Records")
            )
            fig = px.pie(
                dist,
                values="Records",
                names="Status",
                hole=0.64,
                color="Status",
                color_discrete_map={"Normal": "#1ec8ff", "Failure": "#ff5252"},
                title="Normal vs Failure Split",
            )
            fig.update_layout(legend_title_text="", margin=dict(t=45, b=15))
            top_left.plotly_chart(apply_plotly_theme(fig, 340), width="stretch", theme=None)
        else:
            top_left.info("No labeled records available for failure distribution.")

        type_data = filtered.dropna(subset=["machine_type", TARGET]).copy()
        if not type_data.empty:
            type_data[TARGET] = type_data[TARGET].map({0: "Normal", 1: "Failure"})
            grouped = (
                type_data.groupby(["machine_type", TARGET], observed=False)
                .size()
                .reset_index(name="Records")
            )
            fig = px.bar(
                grouped,
                x="machine_type",
                y="Records",
                color=TARGET,
                barmode="group",
                labels={"machine_type": "Machine type", TARGET: "Status"},
                color_discrete_map={"Normal": "#1ec8ff", "Failure": "#ff5252"},
                title="Outcomes by Machine Type",
            )
            fig.update_layout(legend_title_text="", margin=dict(t=45, b=15))
            top_right.plotly_chart(apply_plotly_theme(fig, 340), width="stretch", theme=None)
        else:
            top_right.info("Machine type / failure labels are unavailable.")

        bottom_left, bottom_right = st.columns(2)
        available_modes = [col for col in FAILURE_MODE_NAMES if col in filtered.columns]
        if available_modes:
            mode_counts = []
            for mode in available_modes:
                count = int(pd.to_numeric(filtered[mode], errors="coerce").fillna(0).eq(1).sum())
                mode_counts.append({"Mode": FAILURE_MODE_NAMES[mode], "Failures": count})
            mode_df = pd.DataFrame(mode_counts).sort_values("Failures", ascending=True)
            fig = px.bar(
                mode_df,
                x="Failures",
                y="Mode",
                orientation="h",
                color="Failures",
                color_continuous_scale=["#1ec8ff", "#c8e629", "#ff5252"],
                title="Recorded AI4I Failure Modes (Filtered)",
            )
            fig.update_layout(coloraxis_showscale=False, margin=dict(t=45, b=15))
            bottom_left.plotly_chart(apply_plotly_theme(fig, 340), width="stretch", theme=None)
        else:
            fig = px.histogram(
                filtered,
                x="air_temperature",
                nbins=35,
                color_discrete_sequence=["#1ec8ff"],
                labels={"air_temperature": DISPLAY_NAMES["air_temperature"]},
                title="Air Temperature Distribution",
            )
            fig.update_layout(margin=dict(t=45, b=15), showlegend=False)
            bottom_left.plotly_chart(apply_plotly_theme(fig, 340), width="stretch", theme=None)

        chosen_signal = bottom_right.selectbox(
            "Inspect signal distribution",
            options=NUMERIC_FEATURES,
            index=NUMERIC_FEATURES.index("torque"),
            format_func=lambda col: DISPLAY_NAMES[col],
            key="dash_signal_hist",
        )
        hist_df = filtered.dropna(subset=[chosen_signal, TARGET]).copy()
        if not hist_df.empty:
            hist_df["Status"] = hist_df[TARGET].map({0: "Normal", 1: "Failure"})
            fig = px.histogram(
                hist_df,
                x=chosen_signal,
                color="Status",
                nbins=35,
                barmode="overlay",
                opacity=0.72,
                labels={chosen_signal: DISPLAY_NAMES[chosen_signal]},
                color_discrete_map={"Normal": "#1ec8ff", "Failure": "#ff5252"},
                title=f"{DISPLAY_NAMES[chosen_signal]} by Status",
            )
            fig.update_layout(legend_title_text="", margin=dict(t=45, b=15))
            bottom_right.plotly_chart(apply_plotly_theme(fig, 285), width="stretch", theme=None)
        else:
            bottom_right.info("No labeled data for the selected signal.")

    with tab_envelope:
        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.1, 1.1, 1.1, 0.9])
        view_mode = ctrl1.radio("Plot mode", ["2D Interactive", "3D Rotatable"], horizontal=True)
        x_axis = ctrl2.selectbox(
            "X-Axis",
            options=NUMERIC_FEATURES,
            index=NUMERIC_FEATURES.index("rotational_speed"),
            format_func=lambda c: DISPLAY_NAMES[c],
            key="env_x",
        )
        y_axis = ctrl3.selectbox(
            "Y-Axis",
            options=NUMERIC_FEATURES,
            index=NUMERIC_FEATURES.index("torque"),
            format_func=lambda c: DISPLAY_NAMES[c],
            key="env_y",
        )
        sample_limit = int(ctrl4.number_input(
            "Max points",
            min_value=500,
            max_value=5000,
            value=min(2500, max(500, len(filtered))),
            step=500,
        ))

        plot_df = filtered.dropna(subset=[x_axis, y_axis, "tool_wear", TARGET]).copy()
        if len(plot_df) > sample_limit:
            # Always keep all failures within cap so rare failure patterns remain visible
            failures_df = plot_df[plot_df[TARGET].eq(1)]
            normals_df = plot_df[plot_df[TARGET].eq(0)]
            normal_take = max(0, sample_limit - len(failures_df))
            if len(normals_df) > normal_take:
                normals_df = normals_df.sample(n=normal_take, random_state=42)
            plot_df = pd.concat([failures_df, normals_df], ignore_index=True)

        if plot_df.empty:
            st.info("No complete points available for the selected axes.")
        else:
            plot_df["Status"] = plot_df[TARGET].map({0: "Normal", 1: "Failure"})
            if view_mode == "2D Interactive":
                fig = px.scatter(
                    plot_df,
                    x=x_axis,
                    y=y_axis,
                    color="Status",
                    symbol="machine_type",
                    size="tool_wear",
                    size_max=13,
                    opacity=0.78,
                    hover_data=["machine_type", "air_temperature", "process_temperature", "tool_wear"],
                    labels={x_axis: DISPLAY_NAMES[x_axis], y_axis: DISPLAY_NAMES[y_axis]},
                    color_discrete_map={"Normal": "#1ec8ff", "Failure": "#ff5252"},
                    title=f"{DISPLAY_NAMES[y_axis]} vs {DISPLAY_NAMES[x_axis]} (bubble size = Tool Wear)",
                )
                fig.update_layout(legend_title_text="", margin=dict(t=50, b=20))
                st.plotly_chart(apply_plotly_theme(fig, 480), width="stretch", theme=None)
            else:
                z_axis = "tool_wear" if "tool_wear" not in (x_axis, y_axis) else "process_temperature"
                fig = px.scatter_3d(
                    plot_df,
                    x=x_axis,
                    y=y_axis,
                    z=z_axis,
                    color="Status",
                    opacity=0.78,
                    hover_data=["machine_type", "air_temperature", "process_temperature", "tool_wear"],
                    labels={
                        x_axis: DISPLAY_NAMES[x_axis],
                        y_axis: DISPLAY_NAMES[y_axis],
                        z_axis: DISPLAY_NAMES[z_axis],
                    },
                    color_discrete_map={"Normal": "#1ec8ff", "Failure": "#ff5252"},
                    title=f"3D Envelope: {DISPLAY_NAMES[x_axis]} × {DISPLAY_NAMES[y_axis]} × {DISPLAY_NAMES[z_axis]}",
                )
                fig.update_traces(marker=dict(size=4))
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(5, 29, 61, 0.42)",
                    height=540,
                    margin=dict(t=50, b=10, l=10, r=10),
                )
                st.plotly_chart(fig, width="stretch", theme=None)

    with tab_sandbox:
        model = load_model()
        if model is None:
            st.warning("Train a model on the **Failure Prediction** page to unlock the live risk sandbox.")
            return

        st.markdown("Enter values manually (or pick a preset) to recalculate estimated failure probability instantaneously.")
        preset_col, _ = st.columns([1.4, 2.6])
        preset_name = preset_col.selectbox(
            "Load a scenario preset",
            ["Custom"] + list(PRESET_SCENARIOS.keys()),
            key="dash_preset",
        )
        st.session_state.setdefault("sb_type", (all_types or ["M"])[0])
        st.session_state.setdefault("sb_wear", 45)
        st.session_state.setdefault("sb_air", 298.5)
        st.session_state.setdefault("sb_proc", 308.8)
        st.session_state.setdefault("sb_rpm", 1520)
        st.session_state.setdefault("sb_torque", 40.0)
        if preset_name != "Custom" and st.session_state.get("_last_dash_preset") != preset_name:
            preset = PRESET_SCENARIOS[preset_name]
            st.session_state["sb_type"] = preset["machine_type"]
            st.session_state["sb_air"] = float(preset["air_temperature"])
            st.session_state["sb_proc"] = float(preset["process_temperature"])
            st.session_state["sb_rpm"] = int(preset["rotational_speed"])
            st.session_state["sb_torque"] = float(preset["torque"])
            st.session_state["sb_wear"] = int(preset["tool_wear"])
            st.session_state["_last_dash_preset"] = preset_name

        left_ctrl, right_gauge = st.columns([1.35, 1.0])
        with left_ctrl:
            c1, c2 = st.columns(2)
            m_type = c1.selectbox("Machine Type", all_types or ["M"], key="sb_type")
            wear = int(c2.number_input("Tool Wear (min)", min_value=0, max_value=500, step=1, key="sb_wear"))
            c3, c4 = st.columns(2)
            air_t = float(c3.number_input("Air Temperature (K)", min_value=250.0, max_value=350.0, step=0.1, format="%.2f", key="sb_air"))
            proc_t = float(c4.number_input("Process Temperature (K)", min_value=250.0, max_value=400.0, step=0.1, format="%.2f", key="sb_proc"))
            c5, c6 = st.columns(2)
            rpm = int(c5.number_input("Rotational Speed (rpm)", min_value=0, max_value=10000, step=10, key="sb_rpm"))
            torque = float(c6.number_input("Torque (Nm)", min_value=0.0, max_value=500.0, step=0.5, format="%.2f", key="sb_torque"))

        readings = {
            "machine_type": m_type,
            "air_temperature": air_t,
            "process_temperature": proc_t,
            "rotational_speed": rpm,
            "torque": torque,
            "tool_wear": wear,
        }
        try:
            pred_class, proba = predict_single(model, readings)
        except (ValueError, KeyError, IndexError) as exc:
            st.error(f"Prediction failed: {exc}")
            return

        risk_label, pill_cls, action = assess_risk(proba)
        with right_gauge:
            st.plotly_chart(build_risk_gauge(proba), width="stretch", theme=None)
            st.markdown(
                f'<div style="text-align:center;margin-top:-10px;">'
                f'<span class="status-pill {pill_cls}">{risk_label} Risk · Class: {"Failure" if pred_class else "Normal"}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown(f"**Suggested guidance:** {action}")
        notes = signal_diagnostics(readings)
        st.caption(" · ".join(notes))
