import torch
import os
from main import apply_model_config
from src.models.reservoir_gnn import ReservoirGNN
from backend.data_service import get_config, get_data

CHECKPOINT_PATH = "runs/best_model_finetune.pt"

_cached_model = None

def get_model():
    global _cached_model
    if _cached_model is not None:
        return _cached_model
        
    config = get_config()
    val_loader, graph, normalizer, device = get_data()
    
    # Model config
    apply_model_config(config)
    # Dynamically set config values like in main.py
    config["model"]["spatial_in_channels"] = val_loader.dataset.dataset.node_feat_dim
    config["model"]["tcn_in_channels"] = val_loader.dataset.dataset.node_feat_dim
    config["model"]["climate_input"] = val_loader.dataset.dataset.climate.shape[1]
    
    model = ReservoirGNN(config=config["model"])
    
    if os.path.exists(CHECKPOINT_PATH):
        state_dict = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(state_dict)
        
    model.to(device)
    model.eval()
    
    _cached_model = model
    return model
