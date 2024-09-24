from fastapi import FastAPI, Query
from pydantic import BaseModel
from google.cloud import bigquery

from app.data.trade_DBS import TradeDBS

app = FastAPI()
project_id = 'webb-dev'
client = bigquery.Client(project=project_id)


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
        query = """
        select * from `metrics.eventMetricsItemCreation1` where reason = 'trade' and timestamp > CURRENT_TIMESTAMP() - INTERVAL 7 DAY
        """
        query_job = client.query(query)
        rows = query_job.result()
        return [dict(row) for row in rows]
    except Exception as e:
        return {"error": str(e)}