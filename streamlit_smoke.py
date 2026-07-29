"""Minimal Streamlit smoke test — no NLVS imports."""
import streamlit as st

st.set_page_config(page_title="NLVS smoke", layout="centered")
st.success("Streamlit OK on KV260")
st.caption("If you see this, networking and Streamlit work. Stop and run run_streamlit.sh filip.")
