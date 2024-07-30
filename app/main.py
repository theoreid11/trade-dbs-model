from fastapi import FastAPI, Query

from app.data.trade_DBS import TradeDBS

app = FastAPI()



data_name = "trades.csv"
datafile = "app/data/"+data_name


trade_DBS =TradeDBS(datafile)

app = FastAPI()
@app.get("/")
def health_check():
    return {'health_check': 'ok'}

@app.get("/cluster")
def get_user_clusters(datafile: str = Query(..., description="Path to the CSV file")):
    try:
        trade_clustering = TradeDBS(datafile)
        result = trade_clustering.fit_model()
        return result
    except Exception as e:
        return {"error": str(e)}
