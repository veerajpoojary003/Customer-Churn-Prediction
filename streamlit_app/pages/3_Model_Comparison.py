import streamlit as st
import pandas as pd

st.title("📈 Model Comparison")

df = pd.read_csv(
    "reports/metrics/model_comparison.csv"
)

st.dataframe(df)