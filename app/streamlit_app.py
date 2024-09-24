
# app/streamlit_app.py
import streamlit as st
import requests
import pandas as pd

# Set the base URL of your FastAPI app
BASE_URL = "http://trading-model-service:80"  #test locally
st.title("Trading Model - Cluster Analysis")

# Health Check
st.header("Health Check")
if st.button("Check Server Health"):
    response = requests.get(f"{BASE_URL}/")
    if response.status_code == 200:
        st.success(f"Server is healthy: {response.json()}")
    else:
        st.error(f"Server health check failed with status code: {response.status_code}")

# Get Data from BigQuery
st.header("Get Data from BigQuery")
if st.button("Fetch Data"):
    response = requests.get(f"{BASE_URL}/get-data")
    if response.status_code == 200:
        data = pd.DataFrame(response.json())
        st.write("Data fetched successfully:")
        st.dataframe(data)
    else:
        st.error(f"Failed to fetch data with status code: {response.status_code}")

# Run Clustering on Fetched Data
st.header("Run Clustering")
if st.button("Run Clustering"):
    response = requests.post(f"{BASE_URL}/cluster", json={"datafile": "app/data/trades.csv"})
    if response.status_code == 200:
        result = response.json()
        st.write("Clustering Results:")
        st.json(result)
    else:
        st.error(f"Clustering failed with status code: {response.status_code}")