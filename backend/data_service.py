import yaml
import torch
import os
from main import build_datasets, build_reservoir_graph

CONFIG_PATH = "configs/default_config.yaml"

_cached_data = None
_cached_config = None

def get_config():
    global _cached_config
    if _cached_config is not None:
        return _cached_config
        
    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)
        
    if "data" in config and "reservoirs_file" in config["data"]:
        res_path = config["data"]["reservoirs_file"]
        if os.path.exists(res_path):
            with open(res_path, "r") as f:
                config["reservoirs"] = yaml.safe_load(f)["reservoirs"]
                
    _cached_config = config
    return config

def get_data():
    global _cached_data
    if _cached_data is not None:
        return _cached_data
        
    config = get_config()
    
    # We must set device to CPU by default for Streamlit to prevent GPU OOM 
    device = torch.device("cpu")
    
    # Graph
    graph = build_reservoir_graph(config.get("reservoirs", []), config.get("graph", {}))
    
    # Data
    _, val_loader, test_loader, normalizer = build_datasets(config, graph)
    
    _cached_data = (val_loader, graph, normalizer, device)
    return _cached_data
