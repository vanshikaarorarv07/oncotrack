# app.py
# Phase 8: the OncoTrack dashboard. This file only sets up the page and the menu.
#   patients_page.py : the study's test patients, checked against the expert (online: made-up patients)
#   upload_page.py   : upload a new MRI scan and run the same models on it
#
# Run:  streamlit run app.py

import streamlit as st
from paths import DEMO
from ui import page_style

st.set_page_config(page_title="OncoTrack Lite", page_icon=":material/neurology:", layout="wide")
page_style()   # HUD look: dark glass panels, corner brackets, soft entrance (ui.py)

page = st.navigation([
    st.Page("patients_page.py", title="Demo patients" if DEMO else "Test patients", icon=":material/groups:", default=True),
    st.Page("upload_page.py", title="Analyse a new scan", icon=":material/upload_file:"),
])
page.run()
