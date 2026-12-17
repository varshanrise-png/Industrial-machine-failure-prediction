from common import load_styles, render_sidebar
from dashboard import render_dashboard

import streamlit as st


st.set_page_config(
    page_title="Industrial Machine Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_styles()
data, source, error = render_sidebar()
render_dashboard(data, source, error)
