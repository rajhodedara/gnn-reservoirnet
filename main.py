"""GNN-ReservoirNet: Main Entry Point.

Orchestrates the full pipeline for spatiotemporal prediction of
reservoir levels in Peninsular India during El Niño events.

Usage:
    # Full training
    python main.py --config configs/default_config.yaml

    # Evaluate a trained checkpoint
    python main.py --config configs/default_config.yaml --evaluate --checkpoint runs/best_model.pt

    # Export to ONNX
    python main.py --config configs/default_config.yaml --export-onnx --checkpoint runs/best_model.pt
"""

import argparse
import logging
import random
import sys
import os
from pathlib import Path

import numpy as np
import torch
import yaml

TMC_PER_M3SDAY_TMC = 86400.0 * 35.3146667 / 1e9  # weekly m3/s-days -> TMC

from src.data.graph_builder import build_reservoir_graph
from src.data.dataset import ReservoirInflowDataset, create_temporal_splits
from src.data.enso_loader import create_climate_tensor, classify_enso_phase

from src.models.reservoir_gnn import ReservoirGNN
from src.training.trainer import Trainer
from src.training.losses import CombinedLoss
from src.evaluation.evaluator import Evaluator
from src.explainability.integrated_gradients import IGExplainer
from src.explainability.attention_maps import AttentionMapExtractor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("GNN-ReservoirNet")


def load_config(config_path: str) -> dict:
    """Load YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Configuration dictionary.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    logger.info(f"Loaded configuration from {config_path}")
    
    # Inject reservoirs into config
    if "data" in config and "reservoirs_file" in config["data"]:
        reservoirs_path = config["data"]["reservoirs_file"]
        if os.path.exists(reservoirs_path):
            with open(reservoirs_path, "r") as f:
                res_config = yaml.safe_load(f)
                config["reservoirs"] = res_config.get("reservoirs", [])

    # Map nested model.* YAML onto the flat keys ReservoirGNN reads.
    apply_model_config(config)
                
    return config


def apply_model_config(config: dict) -> list:
    """Map the nested ``model.*`` YAML onto the flat keys ReservoirGNN reads.

    The model reads flat keys (``tcn_channels``, ``tcn_kernel``, ``climate_embed``,
    ``head_hidden``, ...) while the YAML nests them (``model.temporal.num_channels``).
    Without this mapping every value silently fell back to its default. Returns the
    list of expected keys still absent so the caller can warn instead of guessing.
    """
    model_cfg = config.setdefault("model", {})
    spatial = model_cfg.get("spatial", {})
    temporal = model_cfg.get("temporal", {})
    climate = model_cfg.get("climate", {})
    head = model_cfg.get("quantile_head", {})

    if "hidden_dim" in spatial:
        model_cfg["spatial_hidden"] = spatial["hidden_dim"]
    if "num_heads" in spatial:
        model_cfg["gat_heads"] = spatial["num_heads"]
    if "num_channels" in temporal:
        model_cfg["tcn_channels"] = temporal["num_channels"]
    if "kernel_size" in temporal:
        model_cfg["tcn_kernel"] = temporal["kernel_size"]
    if "embed_dim" in climate:
        model_cfg["climate_embed"] = climate["embed_dim"]
    if "num_heads" in climate:
        model_cfg["climate_heads"] = climate["num_heads"]
    if "hidden_dim" in head:
        model_cfg["head_hidden"] = head["hidden_dim"]
    if "forecast_steps" in head:
        model_cfg["num_weeks"] = head["forecast_steps"]
    if "quantiles" in head:
        model_cfg["num_quantiles"] = len(head["quantiles"])

    # Climate channel layout: [enso..., iod]. The IOD channel must exist and be
    # last, so reserve exactly one trailing channel for it.
    enso_indices = climate.get("enso_indices", [])
    if enso_indices:
        names = [str(x).lower() for x in enso_indices]
        if "iod" not in names:
            raise ValueError(
                "model.climate.enso_indices must include an 'iod' entry so the "
                "ENSO/IOD cross-attention has a real IOD channel"
            )
        model_cfg["num_enso_indices"] = len(enso_indices) - 1

    expected = [
        "spatial_hidden", "gat_heads", "tcn_channels", "tcn_kernel",
        "climate_embed", "climate_heads", "head_hidden", "num_weeks",
        "num_quantiles", "num_enso_indices",
    ]
    return [k for k in expected if k not in model_cfg]


def describe_architecture(model: ReservoirGNN, config: dict) -> None:
    """Log the EFFECTIVE architecture actually built (not what the YAML intends)."""
    model_cfg = config["model"]
    tcn_channels = [b.conv1.out_channels for b in model.temporal_module.network]
    kernel = model.temporal_module.network[0].conv1.kernel_size[0]
    logger.info(
        "Effective architecture: spatial_hidden=%s gat_heads=%s tcn_channels=%s "
        "tcn_kernel=%s climate_embed=%s climate_heads=%s head_hidden=%s "
        "num_weeks=%s num_quantiles=%s num_enso_indices=%s",
        model_cfg.get("spatial_hidden"),
        model.spatial_module.gat1.heads,
        tcn_channels,
        kernel,
        model.climate_module.fc[0].out_features,
        model_cfg.get("climate_heads"),
        model.quantile_head.mlp[0].out_features,
        model_cfg.get("num_weeks"),
        model_cfg.get("num_quantiles"),
        model_cfg.get("num_enso_indices"),
    )


def build_graph(config: dict) -> object:
    """Build the reservoir graph from configuration.

    Args:
        config: Full configuration dictionary.

    Returns:
        PyTorch Geometric Data object representing the reservoir graph.
    """
    reservoirs_path = config["data"]["reservoirs_file"]
    with open(reservoirs_path, "r") as f:
        reservoirs_config = yaml.safe_load(f)

    graph = build_reservoir_graph(
        reservoirs=reservoirs_config["reservoirs"],
        correlation_threshold=config["graph"]["correlation_threshold"],
        block_cross_ghats=config["graph"]["block_cross_ghats"],
        use_physical=config["graph"]["physical_edges"],
        use_climatological=config["graph"]["climatological_edges"],
    )
    # Use the (correlation) edge weight as a scalar edge attribute so GATv2 can
    # condition attention on it; ones when weights are absent.
    if (
        getattr(graph, "edge_weight", None) is not None
        and graph.edge_weight.numel() == graph.edge_index.shape[1]
    ):
        graph.edge_attr = graph.edge_weight.view(-1, 1).float()
    else:
        graph.edge_attr = torch.ones(graph.edge_index.shape[1], 1)
    logger.info(
        f"Built graph: {graph.num_nodes} nodes, "
        f"{graph.edge_index.shape[1]} edges"
    )
    return graph


def create_model(config: dict, graph: object) -> ReservoirGNN:
    """Instantiate the ReservoirGNN model from configuration.

    Args:
        config: Full configuration dictionary.
        graph: PyTorch Geometric graph object.

    Returns:
        Initialized ReservoirGNN model.
    """
    missing = apply_model_config(config)
    if missing:
        logger.warning("Model config keys not mapped (defaults will be used): %s", missing)

    config["model"]["spatial_in_channels"] = 5
    config["model"]["tcn_in_channels"] = 5
    # Climate input width = number of lag features per index (lag 0 + configured
    # lags_months), NOT the 90-day lookback.
    lags = config["model"]["climate"].get("lags_months", [1, 3, 6])
    config["model"]["climate_input"] = len(set(lags) | {0})

    model = ReservoirGNN(config=config["model"])
    describe_architecture(model, config)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model created: {num_params:,} trainable parameters")
    return model


def build_datasets(config: dict, graph: object):
    import os
    import pandas as pd
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from src.data.wris_loader import load_reservoir_data, load_climate_indices
    from src.data.dataset import ReservoirInflowDataset, create_temporal_splits

    wris_dir = config["data"]["wris_data_dir"]
    enso_file = os.path.join(config["data"]["enso_data_dir"], "combined_climate_indices.csv")
    
    # Try to load climate indices
    climate_df = load_climate_indices(enso_file)
    if climate_df.empty:
        # Fallback to zeros if user hasn't provided ENSO data yet
        dates = pd.date_range(start="2005-01-01", end="2025-01-01", freq='D')
        climate_df = pd.DataFrame(0.0, index=dates, columns=['ONI', 'DMI', 'PDO'])
        climate_df.index.name = 'Date'
        logger.warning("Climate indices CSV not found. Using zero-filled climate data.")

    inflow_dict = {}
    storage_dict = {}
    features_dict = {}

    reservoirs = config.get("reservoirs", [{"id": f"R{i:02d}"} for i in range(1, 11)])
    num_nodes = graph.num_nodes
    node_feat_dim = 5 # inflow, storage, rainfall(tp; runoff proxy if tp absent), evap(e), soil_moisture(swvl1)

    import xarray as xr
    import glob
    pre_path = os.path.join(config["data"].get("era5_data_dir", "data/raw/era5"), "reservoir_era5_daily.csv")
    era5_pre = None
    if os.path.exists(pre_path):
        era5_pre = pd.read_csv(pre_path, parse_dates=["Date"], index_col="Date")
        era5_mode = "precomputed"
        logger.info("ERA5 precomputed point extraction loaded: %s (%d rows)", pre_path, len(era5_pre))
    else:
        era5_files = glob.glob(os.path.join(config["data"].get("era5_data_dir", "data/raw/era5"), "*.nc"))
        if era5_files:
            era5_ds = xr.open_mfdataset(era5_files, combine='by_coords')
            era5_mode = "netcdf"
        else:
            era5_ds = None
            era5_mode = "none"
            logger.warning("No ERA5 precomputed CSV or NetCDF files found. Weather features will be zeroed.")

    for i, res in enumerate(reservoirs):
        res_id = res["id"]
        # Look for both .csv and _data.csv
        file_path = os.path.join(wris_dir, f"{res_id}.csv")
        if not os.path.exists(file_path):
            file_path = os.path.join(wris_dir, f"{res_id}_data.csv")

        df = load_reservoir_data(file_path, res_id)
        if df.empty:
            # Fail loudly: silent random-fill produced runs indistinguishable
            # from real ones (review P1-5/P1-10).
            raise FileNotFoundError(
                f"No reservoir data found for {res_id} at {file_path}. "
                "Refusing to train on synthetic placeholder data."
            )

        # Merge ERA5-derived features: true rainfall (tp) preferred, runoff proxy fallback
        if era5_mode == "precomputed":
            if f"{res_id}_rainfall" in era5_pre.columns:
                df["rainfall"] = era5_pre[f"{res_id}_rainfall"].reindex(df.index).values
                logger.info("%s: rainfall slot = ERA5 total precipitation (tp)", res_id)
            elif f"{res_id}_runoff" in era5_pre.columns:
                df["rainfall"] = era5_pre[f"{res_id}_runoff"].reindex(df.index).values
                logger.warning("%s: rainfall slot filled with ERA5 surface-runoff PROXY (tp unavailable)", res_id)
            else:
                logger.warning("%s: no ERA5 rainfall/runoff column — zero-filling", res_id)
                df["rainfall"] = 0.0
            for feat in ["evap", "soil_moisture"]:
                col = f"{res_id}_{feat}"
                if col in era5_pre.columns:
                    df[feat] = era5_pre[col].reindex(df.index).values
                else:
                    logger.warning("ERA5 CSV lacks column %s — zero-filling", col)
                    df[feat] = 0.0
        elif era5_mode == "netcdf" and 'latitude' in res and 'longitude' in res:
            try:
                lat, lon = res['latitude'], res['longitude']
                res_ds = era5_ds.sel(latitude=lat, longitude=lon, method="nearest")
                
                res_df = res_ds.to_dataframe().select_dtypes(include=[np.number]).resample('D').mean()
                
                if 'sro' in res_df.columns:
                    df['runoff'] = res_df['sro'] * 1000.0
                if 'e' in res_df.columns:
                    df['evap'] = res_df['e'] * 1000.0  # ERA5 evap is negative by convention
                if 'swvl1' in res_df.columns:
                    df['soil_moisture'] = res_df['swvl1']
            except Exception as e:
                logger.warning(f"Failed to extract ERA5 data for {res_id}: {e}")

        # Ensure all expected feature columns exist. The 'rainfall' slot carries
        # true ERA5 tp when the extraction provides it, else the runoff proxy.
        for col in ['inflow', 'storage', 'rainfall', 'evap', 'soil_moisture']:
            if col not in df.columns:
                df[col] = 0.0

        inflow_dict[res_id] = df['inflow']
        storage_dict[res_id] = df['storage']
        
        # We need to flatten features for all nodes to concatenate horizontally
        # Order MUST match node_feat_dim = 5
        feats = df[['inflow', 'storage', 'rainfall', 'evap', 'soil_moisture']]
        feats.columns = [f"{res_id}_{c}" for c in feats.columns]
        features_dict[res_id] = feats

    # Combine across reservoirs
    inflow_df = pd.DataFrame(inflow_dict).fillna(0)
    storage_df = pd.DataFrame(storage_dict).fillna(0)
    features_df = pd.concat(features_dict.values(), axis=1)
    # Interpolate missing dates to avoid zero-imputation artifacts
    features_df = features_df.interpolate(method='time').ffill().bfill()

    # --- Climatological graph edges: correlation of rainfall over TRAIN only ---
    from src.data.graph_builder import build_reservoir_graph as _build_graph
    _rain_cols = [c for c in features_df.columns if c.endswith("_rainfall")]
    if _rain_cols and config["graph"].get("climatological_edges", False):
        _rain = features_df[_rain_cols].copy()
        _rain.columns = [c[: -len("_rainfall")] for c in _rain_cols]
        _train_end_edges = config["data"].get("train_end")
        _rain_train = (
            _rain.loc[_rain.index <= pd.Timestamp(_train_end_edges)]
            if _train_end_edges else _rain
        )
        _g = _build_graph(
            reservoirs=reservoirs,
            correlation_threshold=config["graph"]["correlation_threshold"],
            block_cross_ghats=config["graph"]["block_cross_ghats"],
            use_physical=config["graph"]["physical_edges"],
            use_climatological=True,
            rainfall_data=_rain_train,
        )
        graph.edge_index = _g.edge_index
        graph.edge_type = _g.edge_type
        if (getattr(_g, "edge_weight", None) is not None
                and _g.edge_weight.numel() == _g.edge_index.shape[1]):
            graph.edge_attr = _g.edge_weight.view(-1, 1).float()
        else:
            graph.edge_attr = torch.ones(_g.edge_index.shape[1], 1)
        if getattr(_g, "edge_type", None) is not None and _g.edge_type.numel():
            _n_phys = int((_g.edge_type == 0).sum())
            _n_clim = int((_g.edge_type == 1).sum())
        else:
            _n_phys = _g.edge_index.shape[1]
            _n_clim = 0
        logger.info(
            "Graph edges with climatological: %d physical, %d climatological",
            _n_phys, _n_clim,
        )

    # Make sure they align
    common_idx = features_df.index.intersection(climate_df.index)
    if len(common_idx) == 0:
         raise ValueError("No overlapping dates between reservoir data and climate data!")

    features_df = features_df.loc[common_idx]
    climate_df = climate_df.loc[common_idx]
    inflow_df = inflow_df.loc[common_idx]
    storage_df = storage_df.loc[common_idx]

    # Observed daily releases (MCM): R(t) = S(t) + I(t)*0.0864 - S(t+1), clipped >= 0.
    # Negative daily values = reservoir filling faster than recorded inflow (gauge noise).
    releases_df = pd.DataFrame(index=storage_df.index)
    for c in storage_df.columns:
        s_mcm = storage_df[c].astype(float)
        i_mcm = inflow_df[c].astype(float) * 0.0864
        releases_df[c] = (s_mcm + i_mcm - s_mcm.shift(-1)).clip(lower=0.0)

    # --- Standardization: TRAIN-ONLY statistics (leakage-safe) --------------
    # Computing mean/std over the whole series lets val/test information leak into
    # the scaling. Restrict the statistics to the training window; fall back to
    # full-series stats only if the train window is empty.
    _train_end_std = config["data"].get("train_end")
    _train_mask = None
    if _train_end_std:
        _train_mask = features_df.index <= pd.Timestamp(_train_end_std)
        if not bool(_train_mask.any()):
            _train_mask = None

    def standardize(df):
        df = df.fillna(0.0)
        ref = df.loc[_train_mask] if _train_mask is not None else df
        mu = ref.mean()
        sd = ref.std().replace(0, 1) + 1e-8
        return (df - mu) / sd

    # Keep raw (unstandardized) climate for ENSO stratification: thresholds
    # like ONI >= 0.5 are defined in physical units, not z-scores.
    climate_raw = climate_df.copy()

    # Raw physical ONI as a daily series, used only for ENSO loss gating and
    # stratification (never z-scored).
    oni_raw_daily = (
        climate_raw["ONI"].astype(float).copy()
        if "ONI" in climate_raw.columns
        else pd.Series(0.0, index=climate_raw.index, dtype=float)
    )

    # Save target normalization constants for un-scaling during evaluation.
    # CRITICAL: these MUST be the same statistics used to standardize inflow_df
    # below (train-window only). Using full-series stats here while scaling with
    # train-window stats makes evaluate() un-scale with the wrong constants; the
    # error grows as the train window shrinks (it collapsed rolling fold 2016).
    storage_raw_dict = {c: storage_df[c].copy() for c in storage_df.columns}

    _ref_inflow = inflow_df.loc[_train_mask] if _train_mask is not None else inflow_df
    inflow_mean = _ref_inflow.mean().values
    inflow_std = _ref_inflow.std().replace(0, 1).values + 1e-8
    normalizer = {"mean": inflow_mean, "std": inflow_std}
    
    # Release target normalization uses the TRAIN window only (leakage-safe).
    _train_end_rel = config["data"].get("train_end")
    _rel_train_mask = (
        releases_df.index <= pd.Timestamp(_train_end_rel)
        if _train_end_rel else pd.Series(True, index=releases_df.index)
    )
    release_mean = releases_df[_rel_train_mask].mean().values
    release_std = releases_df[_rel_train_mask].std().replace(0, 1).values + 1e-8
    releases_norm = (releases_df - release_mean) / release_std
    normalizer["release_mean"] = release_mean
    normalizer["release_std"] = release_std
    normalizer["storage_raw"] = storage_raw_dict

    # Save raw statistics for API unnormalization
    normalizer["features_mean"] = (features_df.loc[_train_mask].mean().values 
                                   if _train_mask is not None else features_df.mean().values)
    normalizer["features_std"] = (features_df.loc[_train_mask].std().replace(0, 1).values + 1e-8 
                                  if _train_mask is not None else features_df.std().replace(0, 1).values + 1e-8)
    normalizer["climate_mean"] = (climate_df.loc[_train_mask].mean().values 
                                  if _train_mask is not None else climate_df.mean().values)
    normalizer["climate_std"] = (climate_df.loc[_train_mask].std().replace(0, 1).values + 1e-8 
                                 if _train_mask is not None else climate_df.std().replace(0, 1).values + 1e-8)

    features_df = standardize(features_df)
    climate_df = standardize(climate_df)
    inflow_df = standardize(inflow_df)
    storage_df = standardize(storage_df)

    dataset = ReservoirInflowDataset(
        features_df=features_df,
        climate_df=climate_df,
        inflow_df=inflow_df,
        storage_df=storage_df,
        releases_df=releases_norm,
        window_size=config["data"]["lookback_days"],
        target_weeks=config["model"]["quantile_head"]["forecast_steps"],
        num_nodes=num_nodes,
        node_feat_dim=node_feat_dim,
        climate_lags=config["model"]["climate"].get("lags_months", [1, 3, 6]),
        raw_oni=oni_raw_daily,
    )

    # Use specified validation/test years (keys live under `data:` in the config)
    val_years = config["data"].get("val_years", [2023])
    test_years = config["data"].get("test_years", [2024])
    
    # create_temporal_splits expects DatetimeIndex
    dataset_dates = dataset.dates[dataset.valid_indices]
    train_idx, val_idx, test_idx = create_temporal_splits(dataset_dates, val_years, test_years)

    val_sample_dates = dataset_dates[val_idx]
    test_sample_dates = dataset_dates[test_idx]
    oni_col = "ONI" if "ONI" in climate_raw.columns else None
    oni_raw_series = (
        climate_raw[oni_col].reindex(val_sample_dates).astype(float)
        if oni_col else pd.Series(dtype=float)
    )
    oni_raw_series_test = (
        climate_raw[oni_col].reindex(test_sample_dates).astype(float)
        if oni_col else pd.Series(dtype=float)
    )
    normalizer["val_sample_dates"] = val_sample_dates
    normalizer["oni_raw"] = oni_raw_series
    normalizer["test_sample_dates"] = test_sample_dates
    normalizer["oni_raw_test"] = oni_raw_series_test
    
    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)
    test_dataset = Subset(dataset, test_idx)
    
    batch_size = config["training"].get("finetune", {}).get("batch_size", 32)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, normalizer

def train(config: dict, model: ReservoirGNN, graph: object, output_dir: str = "runs") -> ReservoirGNN:
    """Run the training pipeline."""
    import torch
    from src.training.losses import CombinedLoss
    from src.training.trainer import Trainer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")

    loss_fn = CombinedLoss(
        quantiles=config["model"]["quantile_head"]["quantiles"],
        scaling_factor=config["training"]["loss"]["asymmetric_weight_base"],
        threshold=config["training"]["loss"]["oni_threshold"],
    )

    logger.info("Building datasets from raw WRIS/ENSO sources...")
    train_loader, val_loader, _, _ = build_datasets(config, graph)

    # build_datasets rebuilds the graph (it adds the climatological edges), so
    # the Trainer must be constructed AFTER it, otherwise training would use the
    # pre-rebuild physical-only edge_index while evaluation used the full graph.
    trainer = Trainer(
        model=model,
        criterion=loss_fn,
        edge_index=graph.edge_index,
        device=device,
        log_dir=output_dir
    )

    logger.info("=" * 60)
    logger.info("TRAINING on observed WRIS data (2005-Present)")
    logger.info("=" * 60)

    trainer.train(train_loader, val_loader, epochs=config["training"]["finetune"]["epochs"], 
                  lr=config["training"]["finetune"]["lr"], save_dir=output_dir, 
                  phase="finetune", patience=config["training"]["finetune"]["patience"],
                  weight_decay=config["training"].get("weight_decay", 0.05))

    return model


def evaluate(config: dict, model: ReservoirGNN, graph: object,
             checkpoint_path: str | None = None, split: str = "val", output_dir: str = "runs") -> dict:
    import numpy as np
    import pandas as pd
    from src.evaluation.evaluator import Evaluator
    from src.evaluation.unscale import unscale_weekly_sum
    import os
    
    assert split in ("val", "test"), f"split must be 'val' or 'test', got {split!r}"
    output_dir = output_dir
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if checkpoint_path:
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
    
    model.to(device)
    model.eval()

    _, val_loader, test_loader, normalizer = build_datasets(config, graph)
    loader = val_loader if split == "val" else test_loader
    
    # Load reservoir config to map names to basins
    reservoirs_path = config["data"]["reservoirs_file"]
    with open(reservoirs_path, "r") as f:
        reservoirs_config = yaml.safe_load(f)
    
    reservoir_names = [r["name"] for r in reservoirs_config["reservoirs"]]
    basin_mapping = {r["name"]: r["basin"] for r in reservoirs_config["reservoirs"]}

    all_targets = []
    all_preds = []
    all_oni = []

    val_sample_dates = normalizer.get("val_sample_dates") if split == "val" else normalizer.get("test_sample_dates")
    oni_raw_series = normalizer.get("oni_raw") if split == "val" else normalizer.get("oni_raw_test")
    sample_offset = 0
    all_rel = []
    all_s0 = []

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            # preds shape: (batch, num_nodes, forecast_steps, num_quantiles)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                model_out = model(batch['node_features'], batch['climate_indices'], graph.edge_index.to(device))
                if isinstance(model_out, tuple):
                    preds, rel_out = model_out
                else:
                    preds, rel_out = model_out, None
            
            # targets shape: (batch, num_nodes, forecast_steps)
            targets = batch['targets']
            oni = batch['oni']
            
            all_targets.append(targets.cpu().numpy())
            all_preds.append(preds.float().cpu().numpy())
            all_s0.append(batch['current_storage'].float().cpu().numpy())
            if isinstance(model_out, tuple):
                all_rel.append(rel_out.float().cpu().numpy())
            
            # Stratify ENSO on RAW physical ONI, not z-scores
            n_samples = preds.shape[0]
            if val_sample_dates is not None and len(oni_raw_series) > 0:
                dates_b = val_sample_dates[sample_offset:sample_offset + n_samples]
                all_oni.append(np.asarray(oni_raw_series.loc[dates_b].values, dtype=float))
            else:
                all_oni.append(oni.cpu().numpy())
            sample_offset += n_samples
            
    targets_full = np.concatenate(all_targets, axis=0)   # (S, N, 12) z-space weekly sums
    preds_full = np.concatenate(all_preds, axis=0)       # (S, N, 12, Q) z-space
    oni_values = np.concatenate(all_oni, axis=0)

    # Un-scale weekly sums of daily z-scores. The dataset target is
    # sum_i (x_i - mu) / sigma over 7 days, so the exact inverse is
    # sum_z * sigma + 7 * mu  (the old + 1 * mu under-counted 6 mu).
    mean = normalizer['mean']
    std = normalizer['std']
    targets_full = unscale_weekly_sum(targets_full, mean[:, None], std[:, None])
    preds_full = unscale_weekly_sum(preds_full, mean[:, None, None], std[:, None, None])

    # Week-1 arrays drive the existing per-reservoir / per-basin / ENSO reports
    observations = targets_full[:, :, 0]
    predictions_median = preds_full[:, :, 0, 1]  # quantile 1 is the median (0.1, 0.5, 0.9)
    predictions_ensemble = preds_full[:, :, 0, :]

    # ---- Stage-2: reservoir storage (LEVEL) forecast via mass balance ----
    # Releases: predicted by the release head (normalized space -> MCM) when
    # enabled; fall back to the operational mode (actual implied releases).
    storage_rows = []
    rel_norm_full = None
    if all_rel:
        rel_norm_full = np.concatenate(all_rel, axis=0)  # (S, N, 12) normalized releases
    release_mean = normalizer.get("release_mean")
    release_std = normalizer.get("release_std")
    storage_lookup = normalizer.get("storage_raw")
    dates_split = normalizer.get("val_sample_dates") if split == "val" else normalizer.get("test_sample_dates")
    n_samples, n_nodes, n_weeks = targets_full.shape
    for j, res in enumerate(reservoir_names):
        slug = res.lower().replace(" ", "_")
        s_series = storage_lookup.get(slug) if storage_lookup else None
        if s_series is None:
            continue
        mu_r = float(release_mean[j]) if release_mean is not None else 0.0
        sd_r = float(release_std[j]) if release_std is not None else 1.0
        for i in range(n_samples):
            t = dates_split[i] if dates_split is not None else None
            if t is None or (t + pd.Timedelta(days=84)) > s_series.index.max():
                continue
            s0 = float(np.clip(s_series.asof(t), 0, None))
            cap = float(s_series.max())
            cum_i = 0.0
            for w in range(1, n_weeks + 1):
                i_tmc = targets_full[i, j, w - 1] * TMC_PER_M3SDAY_TMC  # m3/s-days -> TMC
                i_mcm = i_tmc * 28.3168466
                if rel_norm_full is not None:
                    r_mcm = max(0.0, rel_norm_full[i, j, w - 1, 1] * sd_r + 7.0 * mu_r)  # weekly z-sum: +7*mu (median quantile)
                else:
                    win = s_series.loc[t + pd.Timedelta(days=7 * (w - 1) + 1): t + pd.Timedelta(days=7 * w)]
                    i_obs = float(win.sum()) * TMC_PER_M3SDAY_TMC * 28.3168466
                    r_mcm = max(0.0, s_series.asof(t + pd.Timedelta(days=7 * (w - 1))) + i_obs - float(s_series.asof(t + pd.Timedelta(days=7 * w))))
                cum_i += i_mcm
                s_pred = float(np.clip(s0 + cum_i - r_mcm, 0.0, cap))
                s_act = float(np.clip(s_series.asof(t + pd.Timedelta(days=7 * w)), 0, None))
                storage_rows.append({"Split": split, "Reservoir": res, "Week": w, "Date": str(t.date()),
                                     "Storage_actual_MCM": s_act, "Storage_pred_MCM": s_pred})
    storage_df_out = pd.DataFrame(storage_rows)
    storage_nse_rows = []
    if not storage_df_out.empty:
        for (sp, res, w), g in storage_df_out.groupby(["Split", "Reservoir", "Week"]):
            o, p = g["Storage_actual_MCM"].values, g["Storage_pred_MCM"].values
            d = ((o - o.mean()) ** 2).sum()
            nse_v = float(1 - ((p - o) ** 2).sum() / d) if d > 0 else float("nan")
            storage_nse_rows.append({"Split": sp, "Reservoir": res, "Week": int(w), "NSE_storage": round(nse_v, 3)})
    storage_nse = pd.DataFrame(storage_nse_rows)
    if not storage_nse.empty:
        storage_nse.to_csv(os.path.join(output_dir, f"evaluation_metrics_storage_{split}.csv"), index=False)

    evaluator = Evaluator(reservoir_names, basin_mapping)
    results = evaluator.evaluate(observations, predictions_median, predictions_ensemble, oni_values)
    
    suffix = "" if split == "val" else f"_{split}"
    results['per_reservoir'].to_csv(os.path.join(output_dir, f"evaluation_metrics_per_reservoir{suffix}.csv"), index=False)
    results['per_basin'].to_csv(os.path.join(output_dir, f"evaluation_metrics_per_basin{suffix}.csv"), index=False)

    # Pooled metrics (concatenate all reservoirs before scoring) -- the valid
    # summary across dams of differing variance.
    if 'pooled' in results:
        results['pooled'].to_csv(os.path.join(output_dir, f"evaluation_metrics_pooled{suffix}.csv"), index=False)

    if not results['enso_comparison'].empty:
        results['enso_comparison'].to_csv(os.path.join(output_dir, f"evaluation_metrics_enso{suffix}.csv"), index=False)
    if 'enso_comparison_pooled' in results and not results['enso_comparison_pooled'].empty:
        results['enso_comparison_pooled'].to_csv(
            os.path.join(output_dir, f"evaluation_metrics_enso_pooled{suffix}.csv"), index=False)

    # All-12-weeks evaluation: per-week, per-reservoir metrics (design horizon)
    per_week = []
    for w in range(targets_full.shape[2]):
        res_w = evaluator.evaluate(
            targets_full[:, :, w],
            preds_full[:, :, w, 1],
            preds_full[:, :, w, :],
            oni_values,
        )
        df_w = res_w['per_reservoir'].copy()
        df_w.insert(0, 'Week', w + 1)
        per_week.append(df_w)
    by_week = pd.concat(per_week, ignore_index=True)
    by_week.to_csv(os.path.join(output_dir, f"evaluation_metrics_by_week{suffix}.csv"), index=False)
    logger.info("Per-week metrics: %d weeks x %d reservoirs", targets_full.shape[2], len(evaluator.reservoir_names))

    # Save raw predictions for offline analysis (blending, diagnostics)
    dates_arr = np.array([str(d.date()) for d in (val_sample_dates if split == "val" else normalizer.get("test_sample_dates"))])
    np.savez_compressed(
        os.path.join(output_dir, f"predictions_{split}.npz"),
        targets=targets_full,
        preds_median=preds_full[:, :, :, 1],
        preds_all=preds_full,  # (S, N, 12, Q) -- keep P10/P50/P90 for the fan chart
        dates=dates_arr,
        reservoirs=np.array(evaluator.reservoir_names),
    )
    logger.info("Raw predictions saved: predictions_%s.npz", split)

    logger.info("=" * 60)
    logger.info("EVALUATION RESULTS SAVED TO runs/ (Week 1 Forecast, split=%s)", split)
    logger.info("=" * 60)
    return results

def explain(config: dict, model: ReservoirGNN, graph: object,
            checkpoint_path: str | None = None, output_dir: str = "runs") -> None:
    import json
    import os
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if checkpoint_path:
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    _, val_loader, _, _ = build_datasets(config, graph)
    
    # Grab a single batch
    batch = next(iter(val_loader))
    node_features = batch['node_features'].to(device)
    climate_indices = batch['climate_indices'].to(device)
    edge_index = graph.edge_index.to(device)

    # 1. Integrated Gradients
    ig_explainer = IGExplainer(model, edge_index=edge_index, target_idx=0) # Explaining Week 1 prediction
    attributions = ig_explainer.attribute(node_features, climate_indices)
    
    # Feature group mapping for node features (inflow, storage, runoff, evap, soil_moisture)
    node_groups = {
        "Hydrology": [0, 1],
        "Runoff & Land": [2, 3, 4]
    }
    
    node_importance = ig_explainer.aggregate_by_group(attributions['node_features'], node_groups)
    
    climate_feature_dim = attributions['climate_indices'].shape[1]
    if climate_feature_dim == 3:
        # Fallback climate indices [ONI, DMI, PDO]
        climate_groups = {
            "ONI": [0],
            "DMI": [1],
            "PDO": [2]
        }
    else:
        # Configured climate indices
        climate_groups = {name.upper(): [i] for i, name in enumerate(config["model"]["climate"]["enso_indices"][:climate_feature_dim])}
        
    climate_importance = ig_explainer.aggregate_by_group(attributions['climate_indices'], climate_groups)

    # 2. Attention Maps
    attn_extractor = AttentionMapExtractor(model)
    attention_map = attn_extractor.extract_attention(node_features, climate_indices, edge_index)
    
    # Format dict for JSON export (tuple keys are not valid JSON)
    attention_map_json = {f"{src}_{dst}": weight for (src, dst), weight in attention_map.items()}

    report = {
        "feature_importance": {
            "node_features": node_importance,
            "climate_features": climate_importance
        },
        "spatial_attention": attention_map_json
    }
    
    output_dir = output_dir
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "explainability_report.json"), "w") as f:
        json.dump(report, f, indent=4)
        
    logger.info("=" * 60)
    logger.info("EXPLAINABILITY REPORT SAVED TO runs/explainability_report.json")
    logger.info("=" * 60)
def export_onnx(config: dict, model: ReservoirGNN, graph: object,
                checkpoint_path: str, output_path: str = "runs/model.onnx") -> None:
    """Export trained model to ONNX format.

    Args:
        config: Full configuration dictionary.
        model: ReservoirGNN model instance.
        graph: PyTorch Geometric graph object.
        checkpoint_path: Path to the trained model checkpoint.
        output_path: Output path for the ONNX model.
    """
    device = torch.device("cpu")
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    num_nodes = graph.num_nodes
    lookback = config["data"]["lookback_days"]
    node_feat_dim = 5  # inflow, storage, rainfall(tp), evap(e), soil_moisture(swvl1)
    num_climate_indices = len(config["model"]["climate"]["enso_indices"])
    num_lags = len(config["model"]["climate"]["lags_months"])

    dummy_node_features = torch.randn(1, num_nodes, lookback, node_feat_dim)
    dummy_climate = torch.randn(1, num_climate_indices, num_lags)

    torch.onnx.export(
        model,
        (dummy_node_features, dummy_climate, graph.edge_index),
        output_path,
        input_names=["node_features", "climate_indices", "edge_index"],
        output_names=["quantile_inflows"],
        dynamic_axes={
            "node_features": {0: "batch_size"},
            "climate_indices": {0: "batch_size"},
            "quantile_inflows": {0: "batch_size"},
        },
        opset_version=17,
    )
    logger.info(f"Model exported to ONNX: {output_path}")


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="GNN-ReservoirNet: Spatiotemporal Reservoir Level Prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config", type=str, default="configs/default_config.yaml",
        help="Path to YAML configuration file",
    )

    parser.add_argument(
        "--evaluate", action="store_true",
        help="Run evaluation only (requires --checkpoint)",
    )
    parser.add_argument(
        "--explain", action="store_true",
        help="Generate explainability reports",
    )
    parser.add_argument(
        "--export-onnx", action="store_true",
        help="Export model to ONNX format (requires --checkpoint)",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to model checkpoint (.pt file)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="runs/",
        help="Directory for outputs (checkpoints, logs, exports)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (python/numpy/torch) for reproducible multi-seed runs",
    )

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Reproducibility: seed everything before model construction
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    logger.info("Random seed set to %d", args.seed)

    # Build reservoir graph
    graph = build_graph(config)

    # Create model
    model = create_model(config, graph)

    if args.evaluate:
        if not args.checkpoint:
            logger.error("--evaluate requires --checkpoint")
            sys.exit(1)
        evaluate(config, model, graph, args.checkpoint)

    elif args.export_onnx:
        if not args.checkpoint:
            logger.error("--export-onnx requires --checkpoint")
            sys.exit(1)
        export_onnx(config, model, graph, args.checkpoint,
                     output_path=str(Path(args.output_dir) / "model.onnx"))

    elif args.explain:
        explain(config, model, graph, args.checkpoint, output_dir=args.output_dir)

    else:
        # Full training pipeline
        model = train(config, model, graph, args.output_dir)
        # Evaluate the BEST validation checkpoint, not the final weights:
        # trainer.train() leaves the model at the last epoch, while the best
        # weights are saved to runs/best_model_finetune.pt on val improvement.
        best_ckpt = os.path.join(args.output_dir, "best_model_finetune.pt")
        if os.path.exists(best_ckpt):
            evaluate(config, model, graph, checkpoint_path=best_ckpt, split="val", output_dir=args.output_dir)
            # Held-out test split: the number compared against the baselines.
            evaluate(config, model, graph, checkpoint_path=best_ckpt, split="test", output_dir=args.output_dir)
        else:
            logger.warning("Best checkpoint %s not found; evaluating final weights (not recommended).", best_ckpt)
            evaluate(config, model, graph, output_dir=args.output_dir)
        if getattr(model, 'predict_releases', False):
            logger.info("Skipping explain(): explainability not yet supported with the release head enabled")
        else:
            explain(config, model, graph, output_dir=args.output_dir)

        logger.info("=" * 60)
        logger.info("Pipeline complete. Outputs saved to: %s", args.output_dir)
        logger.info("=" * 60)


if __name__ == "__main__":
    main()
