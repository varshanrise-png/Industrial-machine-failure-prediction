import pandas as pd
import plotly.express as px
import streamlit as st

from common import (
    DISPLAY_NAMES,
    FEATURES,
    TARGET,
    apply_plotly_theme,
    load_styles,
    render_sidebar,
)


st.set_page_config(page_title="Data Analysis | Machine Intelligence", page_icon="📊", layout="wide")
load_styles()
data, source, error = render_sidebar()
st.markdown('<div class="eyebrow">EXPLORATION / DATA QUALITY & SIGNALS</div>', unsafe_allow_html=True)
st.title("Interactive Data Analysis")
st.markdown("Slice machine records, compare sensor distributions, and inspect signal correlations.")

if data is None:
    st.warning(error or "Upload an AI4I-compatible CSV in the sidebar to begin.")
    st.stop()

numeric_columns = [column for column in FEATURES[1:] if column in data.columns]
all_types = sorted(data["machine_type"].dropna().astype(str).unique())

with st.expander("Filter & slice dataset", expanded=True):
    f1, f2, f3, f4 = st.columns([1.2, 1.0, 1.2, 0.9])
    selected_types = f1.multiselect("Machine type", options=all_types, default=all_types)
    failure_filter = f2.selectbox("Failure status", ["All", "Normal", "Failure"])
    search_text = f3.text_input("Search ID / text", placeholder="e.g. M14860 or 100")
    max_rows = int(f4.number_input("Preview rows", min_value=5, max_value=100, value=15, step=5))

filtered = data[data["machine_type"].astype("string").isin(selected_types)].copy()
if failure_filter != "All":
    wanted = 1 if failure_filter == "Failure" else 0
    filtered = filtered[filtered[TARGET].eq(wanted)]
if search_text.strip():
    needle = search_text.strip().lower()
    mask = pd.Series(False, index=filtered.index)
    for col in filtered.columns:
        if col in ("Product ID", "UDI", "machine_type"):
            mask = mask | filtered[col].astype("string").str.lower().str.contains(needle, na=False)
    if not mask.any():
        mask = filtered.astype("string").apply(
            lambda s: s.str.lower().str.contains(needle, na=False)
        ).any(axis=1)
    filtered = filtered[mask]

st.caption(f"Showing {len(filtered):,} of {len(data):,} records · Source: {source}")
if filtered.empty:
    st.warning("No rows match the active filters.")
    st.stop()

tab_quality, tab_signals, tab_corr = st.tabs(
    ["🗂️ Explorer & Quality", "📈 Signal Comparator", "🔗 Correlation & Drivers"]
)

with tab_quality:
    selected_cols = st.multiselect(
        "Columns to preview",
        options=list(filtered.columns),
        default=list(filtered.columns),
    )
    if selected_cols:
        st.dataframe(filtered[selected_cols].head(max_rows), width="stretch", hide_index=True)

    info_cols = st.columns(4)
    info_cols[0].metric("Rows after filters", f"{len(filtered):,}")
    info_cols[1].metric("Columns", str(filtered.shape[1]))
    info_cols[2].metric("Missing cells", f"{int(filtered.isna().sum().sum()):,}")
    labeled_cnt = int(filtered[TARGET].notna().sum())
    info_cols[3].metric("Labeled rows", f"{labeled_cnt:,}")

    q_left, q_right = st.columns(2)
    with q_left:
        st.markdown("#### Schema & completeness")
        info = filtered.dtypes.astype(str).rename("Data type").to_frame()
        info["Non-null"] = filtered.notna().sum()
        info["Missing"] = filtered.isna().sum()
        st.dataframe(info, width="stretch")

    with q_right:
        st.markdown("#### Missing-value profile")
        missing = filtered.isna().sum().rename_axis("Column").reset_index(name="Missing values")
        missing = missing.sort_values("Missing values", ascending=False)
        if missing["Missing values"].sum():
            fig = px.bar(
                missing,
                x="Column",
                y="Missing values",
                color="Missing values",
                color_continuous_scale=["#1ec8ff", "#ff5252"],
            )
            fig.update_layout(margin=dict(t=20, b=20), coloraxis_showscale=False)
            st.plotly_chart(apply_plotly_theme(fig, 320), width="stretch", theme=None)
        else:
            st.success("No missing cells in the filtered records.")

    st.markdown("#### Descriptive statistics")
    st.dataframe(filtered.describe(include="all").T, width="stretch")

with tab_signals:
    if not numeric_columns:
        st.info("No numeric signal columns found.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        signal_x = c1.selectbox(
            "Primary signal (X)",
            numeric_columns,
            index=0,
            format_func=lambda col: DISPLAY_NAMES[col],
        )
        signal_y = c2.selectbox(
            "Comparison signal (Y)",
            numeric_columns,
            index=min(4, len(numeric_columns) - 1),
            format_func=lambda col: DISPLAY_NAMES[col],
        )
        dist_style = c3.radio("Distribution style", ["Histogram + Box", "Violin Plot"], horizontal=True)
        color_by = c4.selectbox("Color grouping", ["Observed status", "Machine type"])

        chart_data = filtered.dropna(subset=[signal_x, signal_y, TARGET, "machine_type"]).copy()
        if chart_data.empty:
            st.info("No complete values for the selected signals under current filters.")
        else:
            chart_data["Observed status"] = chart_data[TARGET].map({0: "Normal", 1: "Failure"})
            chart_data["Machine type"] = chart_data["machine_type"].astype(str)
            color_map = (
                {"Normal": "#1ec8ff", "Failure": "#ff5252"}
                if color_by == "Observed status"
                else {"L": "#1ec8ff", "M": "#00f5a0", "H": "#c8e629"}
            )

            left, right = st.columns(2)
            if dist_style == "Histogram + Box":
                fig_dist = px.histogram(
                    chart_data,
                    x=signal_x,
                    color=color_by,
                    marginal="box",
                    barmode="overlay",
                    opacity=0.72,
                    labels={signal_x: DISPLAY_NAMES[signal_x]},
                    color_discrete_map=color_map,
                    title=f"{DISPLAY_NAMES[signal_x]} Distribution",
                )
            else:
                fig_dist = px.violin(
                    chart_data,
                    x=color_by,
                    y=signal_x,
                    color=color_by,
                    box=True,
                    points="outliers",
                    labels={signal_x: DISPLAY_NAMES[signal_x]},
                    color_discrete_map=color_map,
                    title=f"{DISPLAY_NAMES[signal_x]} Violin Comparison",
                )
            fig_dist.update_layout(legend_title_text="", margin=dict(t=45, b=15))
            left.plotly_chart(apply_plotly_theme(fig_dist, 410), width="stretch", theme=None)

            scatter_df = chart_data
            if len(scatter_df) > 3000:
                fail_rows = scatter_df[scatter_df[TARGET].eq(1)]
                norm_rows = scatter_df[scatter_df[TARGET].eq(0)].sample(
                    n=max(0, 3000 - len(fail_rows)), random_state=42
                )
                scatter_df = pd.concat([fail_rows, norm_rows], ignore_index=True)

            fig_scat = px.scatter(
                scatter_df,
                x=signal_x,
                y=signal_y,
                color=color_by,
                opacity=0.76,
                hover_data=["machine_type", "tool_wear", "Observed status"],
                labels={signal_x: DISPLAY_NAMES[signal_x], signal_y: DISPLAY_NAMES[signal_y]},
                color_discrete_map=color_map,
                title=f"{DISPLAY_NAMES[signal_y]} vs {DISPLAY_NAMES[signal_x]}",
            )
            fig_scat.update_layout(legend_title_text="", margin=dict(t=45, b=15))
            right.plotly_chart(apply_plotly_theme(fig_scat, 410), width="stretch", theme=None)

with tab_corr:
    m_col, cols_col = st.columns([1, 2.5])
    corr_method = m_col.radio("Correlation method", ["pearson", "spearman"], horizontal=True)
    default_corr_cols = numeric_columns + [TARGET]
    chosen_corr_cols = cols_col.multiselect(
        "Columns to correlate",
        options=default_corr_cols,
        default=default_corr_cols,
        format_func=lambda c: DISPLAY_NAMES.get(c, c),
    )

    if len(chosen_corr_cols) < 2:
        st.info("Select at least two columns to compute correlations.")
    else:
        corr_data = filtered[chosen_corr_cols].apply(lambda col: pd.to_numeric(col, errors="coerce"))
        if len(corr_data.dropna(how="all")) > 1:
            corr = corr_data.corr(method=corr_method, numeric_only=True)
            pretty_labels = [DISPLAY_NAMES.get(c, c) for c in corr.columns]
            corr_display = corr.copy()
            corr_display.index = pretty_labels
            corr_display.columns = pretty_labels

            h_left, h_right = st.columns([1.4, 1.0])
            fig = px.imshow(
                corr_display,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                labels={"color": "Correlation"},
                title=f"{corr_method.title()} Correlation Matrix",
            )
            fig.update_layout(margin=dict(t=45, b=20))
            h_left.plotly_chart(apply_plotly_theme(fig, 480), width="stretch", theme=None)

            if TARGET in corr.columns:
                target_corr = (
                    corr[TARGET]
                    .drop(labels=[TARGET], errors="ignore")
                    .dropna()
                    .rename_axis("Signal")
                    .reset_index(name="Correlation")
                )
                target_corr["Signal"] = target_corr["Signal"].map(lambda c: DISPLAY_NAMES.get(c, c))
                target_corr["Abs"] = target_corr["Correlation"].abs()
                target_corr = target_corr.sort_values("Abs", ascending=True)
                fig_bar = px.bar(
                    target_corr,
                    x="Correlation",
                    y="Signal",
                    orientation="h",
                    color="Correlation",
                    color_continuous_scale="RdBu_r",
                    range_color=[-1, 1],
                    title="Correlation with Machine Failure",
                )
                fig_bar.update_layout(margin=dict(t=45, b=20), coloraxis_showscale=False)
                h_right.plotly_chart(apply_plotly_theme(fig_bar, 480), width="stretch", theme=None)
        else:
            st.info("Not enough numeric data to calculate correlations.")
