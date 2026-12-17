import streamlit as st

from common import load_styles, render_sidebar
from dashboard import render_dashboard


st.set_page_config(page_title="Dashboard | Machine Intelligence", page_icon="⚙️", layout="wide")
load_styles()
data, source, error = render_sidebar()
render_dashboard(data, source, error)
