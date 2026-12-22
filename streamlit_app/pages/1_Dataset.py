import streamlit as st
import pandas as pd

st.title("📊 Dataset Overview")

df = pd.read_csv("data/raw/telco_churn.csv")

st.subheader("Dataset")

st.dataframe(df)

st.subheader("Shape")

st.write(df.shape)

st.subheader("Columns")

st.write(df.columns.tolist())

st.subheader("Missing Values")

st.write(df.isnull().sum())