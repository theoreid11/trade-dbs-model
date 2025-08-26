from fastapi import FastAPI, Query
from pydantic import BaseModel
import pandas as pd
from google.cloud import bigquery

from app.data.trade_DBS import TradeDBS
from app.data.session_DBS import SessionDBS  # <-- Add this import


app = FastAPI()

data_name = "trades_aug.csv"
datafile = "app/data/" + data_name
session_datafile = "app/data/sessionData.csv"  # <-- Add this line

class DataFilePath(BaseModel):
    datafile: str

trade_DBS = TradeDBS(datafile)
session_DBS = SessionDBS(session_datafile)  # <-- Add this line
§
@app.get("/")
def health_check():
    return {'health_check': 'ok'}

@app.post("/cluster")
def get_user_clusters(data: DataFilePath):
    try:
        trade_clustering = TradeDBS(datafile)
        result = trade_clustering.fit_model()
        return result
    except Exception as e:
        return {"error": str(e)}

@app.get("/get-data")
def get_data():
    try:
        # Read data from CSV file
        df = pd.read_csv(datafile)
        return df.to_dict(orient='records')
    except Exception as e:
        return {"error": str(e)}