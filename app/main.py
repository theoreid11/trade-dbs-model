from fastapi import FastAPI, Query
from pydantic import BaseModel

from app.data.trade_DBS import TradeDBS

app = FastAPI()



data_name = "trades.csv"
datafile = "app/data/"+data_name
class DataFilePath(BaseModel):
    datafile: str

trade_DBS =TradeDBS(datafile)

app = FastAPI()
@app.get("/")
def health_check():
    return {'health_check': 'ok'}

@app.post("/cluster")
def get_user_clusters(datafile: str = Query(..., description="Path to the CSV file")):
    try:
        trade_clustering = TradeDBS(datafile)
        result = trade_clustering.fit_model()
        return result
    except Exception as e:
        return {"error": str(e)}
