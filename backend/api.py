from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from backend.schemas import ForecastResponse, NetworkResponse, ClimateResponse, ExplainResponse, MetadataResponse, OverviewResponse
from backend.inference_service import get_forecast, get_network_data, get_climate_data, get_explain_data, get_reservoir_names, get_max_batches, get_overview_metrics, get_reservoirs_metadata

app = FastAPI(title="GNN-ReservoirNet API", version="1.0.0")

# Configure CORS for development frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/metadata", response_model=MetadataResponse)
def get_metadata():
    try:
        return {
            "reservoirs": get_reservoirs_metadata(),
            "max_batches": get_max_batches()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/forecast/{batch_num}/{res_idx}", response_model=ForecastResponse)
def api_get_forecast(batch_num: int, res_idx: int):
    try:
        max_batch = get_max_batches()
        if batch_num < 0 or batch_num > max_batch:
            raise HTTPException(status_code=400, detail=f"Invalid batch_num. Must be between 0 and {max_batch}")
            
        reservoirs = get_reservoir_names()
        if res_idx < 0 or res_idx >= len(reservoirs):
            raise HTTPException(status_code=400, detail=f"Invalid res_idx. Must be between 0 and {len(reservoirs)-1}")
            
        return get_forecast(batch_num, res_idx)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/network/{batch_num}", response_model=NetworkResponse)
def api_get_network(batch_num: int):
    try:
        return get_network_data(batch_num)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/climate/{batch_num}", response_model=ClimateResponse)
def api_get_climate(batch_num: int):
    try:
        return get_climate_data(batch_num)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/explain", response_model=ExplainResponse)
def api_get_explain():
    try:
        return get_explain_data()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/overview", response_model=OverviewResponse)
def api_get_overview():
    try:
        return get_overview_metrics()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

