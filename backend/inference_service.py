import os
import torch
import numpy as np
from backend.data_service import get_data
from backend.model_service import get_model

_VAL_PREDS_CACHE = None

def _get_saved_val_preds():
    global _VAL_PREDS_CACHE
    if _VAL_PREDS_CACHE is not None:
        return _VAL_PREDS_CACHE
    npz_path = "runs/predictions_val.npz"
    if os.path.exists(npz_path):
        data = np.load(npz_path, allow_pickle=True)
        _VAL_PREDS_CACHE = {
            "preds_all": data["preds_all"],
            "targets": data["targets"],
        }
    return _VAL_PREDS_CACHE

def get_forecast(batch_num: int, res_idx: int) -> dict:
    """
    Returns 12-week P10/P50/P90 inflow predictions and ground truth for a batch/reservoir.
    Uses saved validation GNN predictions (runs/predictions_val.npz) when available for
    accurate, unclipped per-reservoir curves, falling back to live forward pass.
    """
    saved = _get_saved_val_preds()
    if saved is not None:
        preds_all = saved["preds_all"]
        targets = saved["targets"]
        day_idx = min(preds_all.shape[0] - 1, batch_num * 16)
        pred_sample = np.maximum(preds_all[day_idx, res_idx], 0.0)
        target_sample = np.maximum(targets[day_idx, res_idx], 0.0)
        weeks = np.arange(1, len(target_sample) + 1).tolist()
        return {
            "weeks": weeks,
            "p10": pred_sample[:, 0].tolist(),
            "p50": pred_sample[:, 1].tolist(),
            "p90": pred_sample[:, 2].tolist(),
            "ground_truth": target_sample.tolist()
        }

    val_loader, graph, normalizer, device = get_data()
    model = get_model()
    
    # Get the specific batch
    batch = None
    for i, b in enumerate(val_loader):
        if i == batch_num:
            batch = b
            break
            
    if batch is None:
        raise ValueError(f"Batch {batch_num} not found. Max batch index: {len(val_loader)-1}")
            
    node_features = batch['node_features'].to(device)
    climate_indices = batch['climate_indices'].to(device)
    targets = batch['targets'].to(device)
    edge_index = graph.edge_index.to(device)
    
    with torch.no_grad():
        predictions = model(node_features, climate_indices, edge_index)
    
    if isinstance(predictions, tuple):
        predictions = predictions[0] # We only want inflow predictions
        
    # Take the first sample in the batch
    sample_idx = 0
    
    # Predictions shape: (batch, nodes, weeks, quantiles)
    # Targets shape: (batch, nodes, weeks)
    pred_sample = predictions[sample_idx, res_idx].cpu().numpy() # (weeks, 3)
    target_sample = targets[sample_idx, res_idx].cpu().numpy()   # (weeks,)
    
    # Unscale predictions if normalizer is available
    if normalizer is not None and "mean" in normalizer:
        mean_arr = normalizer["mean"]
        std_arr = normalizer["std"]
        if hasattr(mean_arr, "cpu"):
            mean_arr = mean_arr.cpu().numpy()
            std_arr = std_arr.cpu().numpy()
            
        mean = mean_arr[res_idx]
        std = std_arr[res_idx]
        
        pred_sample = (pred_sample * std) + mean
        target_sample = (target_sample * std) + mean
        
        # ReLU to prevent negative inflows
        pred_sample = np.maximum(pred_sample, 0.0)
        target_sample = np.maximum(target_sample, 0.0)
    
    weeks = np.arange(1, len(target_sample) + 1).tolist()
    
    return {
        "weeks": weeks,
        "p10": pred_sample[:, 0].tolist(),
        "p50": pred_sample[:, 1].tolist(),
        "p90": pred_sample[:, 2].tolist(),
        "ground_truth": target_sample.tolist()
    }

def get_reservoir_names() -> list:
    """Helper to fetch reservoir IDs."""
    from backend.data_service import get_config
    config = get_config()
    reservoirs = config.get("reservoirs", [])
    return [res["id"] for res in reservoirs]

def get_reservoirs_metadata() -> list:
    from backend.data_service import get_config
    config = get_config()
    return config.get("reservoirs", [])

def get_max_batches() -> int:
    val_loader, _, _, _ = get_data()
    return len(val_loader) - 1

def get_network_data(batch_num: int) -> dict:
    from backend.data_service import get_config
    config = get_config()
    reservoirs_meta = config.get("reservoirs", [])
    val_loader, graph, normalizer, _ = get_data()
    reservoir_names = get_reservoir_names()
    
    batch = None
    for i, b in enumerate(val_loader):
        if i == batch_num:
            batch = b
            break
            
    if batch is None:
        raise ValueError(f"Batch {batch_num} not found.")
        
    # Get last day of lookback window for each node (sample 0)
    # Shape: (batch, nodes, days, features) -> features[-1]
    last_day_feats = batch['node_features'][0, :, -1, :].cpu().numpy()
    
    nodes = []
    for i, name in enumerate(reservoir_names):
        feats = last_day_feats[i]
        
        # Unnormalize if stats are available
        if normalizer and "features_mean" in normalizer:
            f_mean = normalizer["features_mean"][i*5 : (i+1)*5]
            f_std = normalizer["features_std"][i*5 : (i+1)*5]
            feats = (feats * f_std) + f_mean
            
        nodes.append({
            "id": name,
            "features": feats.tolist(),
            "gross_capacity_mcm": reservoirs_meta[i].get("gross_capacity_mcm", 0)
        })
        
    edges = []
    edge_idx = graph.edge_index.cpu().numpy()
    for i in range(edge_idx.shape[1]):
        src_idx = int(edge_idx[0, i])
        dst_idx = int(edge_idx[1, i])
        edges.append({
            "source": reservoir_names[src_idx],
            "target": reservoir_names[dst_idx]
        })
        
    return {"nodes": nodes, "edges": edges}

def get_climate_data(batch_num: int) -> dict:
    val_loader, _, normalizer, _ = get_data()
    
    batch = None
    for i, b in enumerate(val_loader):
        if i == batch_num:
            batch = b
            break
            
    if batch is None:
        raise ValueError(f"Batch {batch_num} not found.")
        
    # Climate shape: (batch, seq, features). Take the latest sequence step for sample 0.
    climate = batch['climate_indices'][0, -1, :].cpu().numpy()
    
    # Unnormalize if stats are available
    if normalizer and "climate_mean" in normalizer:
        c_mean = normalizer["climate_mean"]
        c_std = normalizer["climate_std"]
        climate = (climate * c_std) + c_mean
        
    return {"indices": climate.tolist()}

def get_explain_data() -> dict:
    import json
    import os
    report_path = "runs/explainability_report.json"
    if os.path.exists(report_path):
        with open(report_path, "r") as f:
            return json.load(f)
    return {"feature_importance": {}, "spatial_attention": {}}

def get_overview_metrics() -> dict:
    import pandas as pd
    import os
    
    res_path = "runs/evaluation_metrics_per_reservoir.csv"
    enso_path = "runs/evaluation_metrics_enso.csv"
    
    metrics = {"reservoirs": [], "enso": []}
    
    if os.path.exists(res_path):
        df_res = pd.read_csv(res_path)
        metrics["reservoirs"] = df_res.to_dict(orient="records")
        
    if os.path.exists(enso_path):
        df_enso = pd.read_csv(enso_path)
        metrics["enso"] = df_enso.to_dict(orient="records")
        
    return metrics


