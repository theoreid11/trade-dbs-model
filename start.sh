#!/bin/bash

# Start FastAPI using Uvicorn
fastapi run app/main.py --host 0.0.0.0 --port=8000 &

# Start Streamlit
streamlit run /code/app/streamlit_app.py --server.port=8501 --server.enableCORS=false