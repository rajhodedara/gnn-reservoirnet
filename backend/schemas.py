from pydantic import BaseModel
from typing import List, Dict, Any

class ForecastResponse(BaseModel):
    weeks: List[int]
    p10: List[float]
    p50: List[float]
    p90: List[float]
    ground_truth: List[float]

class MetadataResponse(BaseModel):
    reservoirs: List[Dict[str, Any]]
    max_batches: int

class NodeData(BaseModel):
    id: str
    features: List[float]  # We can expand this later if we know feature indices

class EdgeData(BaseModel):
    source: str
    target: str

class NetworkResponse(BaseModel):
    nodes: List[NodeData]
    edges: List[EdgeData]

class ClimateResponse(BaseModel):
    indices: List[float]

class ExplainResponse(BaseModel):
    feature_importance: Dict[str, Any]
    spatial_attention: Dict[str, float]

class OverviewResponse(BaseModel):
    reservoirs: List[Dict[str, Any]]
    enso: List[Dict[str, Any]]

