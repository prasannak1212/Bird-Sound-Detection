import streamlit as st
import requests

st.title("🐦 Bird Sound Detection")

if st.button("check backend"):
    res = requests.get('http://localhost:8000/root')
    st.json(res.json())