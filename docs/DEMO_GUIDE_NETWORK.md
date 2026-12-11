# GNN-ReservoirNet — Network Page Demo Script & Reference Guide

## 1. Live Demo Walkthrough Script (~60–90 seconds)

> *"Sir, this is our **Reservoir Network** view. Instead of treating each dam separately, our project models **10 major reservoirs across Peninsular India** as a connected river graph—because what happens upstream directly affects downstream dams.*
>
> *On this map, each colored dot is a reservoir at its real GPS coordinates, color-coded by river basin—cyan for **Krishna/Bhima**, green for **Cauvery**, amber for **Narmada/Tapi**, and purple for **Godavari**. The ring around each dot shows how full the dam is right now (`< 30%` Low Fill, `30–79%` Normal, `≥ 80%` High Fill).*
>
> *The glowing lines with moving particles show **physical river cascades**—for example, water flowing from **Almatti** and **Tungabhadra** into **Srisailam**, and then downstream to **Nagarjuna Sagar**. If I click **Trace Flow Connections**, it highlights that dam's full upstream/downstream path and its hidden GNN climate links. And if I scrub the **Val Window** slider at the bottom (`W-00` to `W-22`), you can see the storage levels and inflows change across seasons.*
>
> *On the right is our live **Inspector Drawer** connected to our PyTorch FastAPI backend. For **Srisailam**, it shows 2 upstream feeders, 1 downstream cascade, current fill %, and the **12-Week Probabilistic Outlook** in **m³/s**—where **`P50`** is the expected median forecast, **`P10`** is the dry/drought bound, and **`P90`** is the flood-risk bound. From here, clicking **View Full Forecast** takes us straight to the full 12-week chart."*

---

## 2. What Each Component & Number Represents

* **10 Reservoirs:** `Nagarjuna Sagar`, `Srisailam`, `Almatti`, `Tungabhadra`, `Mettur`, `Krishnaraja Sagara`, `Jayakwadi`, `Ujjani`, `Sardar Sarovar`, `Ukai`.
* **14 GNN Edges (Toggle: `River Cascade` / `+ Climate Edges`):**
  * **4 Physical Edges:** Real upstream → downstream river flow (`Almatti → Srisailam`, `Tungabhadra → Srisailam`, `Srisailam → Nagarjuna Sagar`, `KRS → Mettur`).
  * **10 Climatological Edges:** Connections between dams in similar weather/monsoon zones so the GNN can share patterns across basins.
* **Fill Level % (Ring around node & Drawer stat):**
  * Calculated as: `Current Storage (MCM) ÷ Gross Capacity (MCM) × 100`.
  * **High Fill (`≥ 80%`)** = coral red alert ring; **Normal (`30–79%`)** = basin color; **Low Fill (`< 30%`)** = amber badge.
* **`Val Window` (`W-00` to `W-22`):** Steps through different validation time windows (e.g., `W-00` = dry season, `W-12` = early monsoon, `W-18` = post-monsoon).
* **`m³/s` (e.g., `719 m³/s`):** Cubic meters per second (cumecs) — how much water is predicted to flow into the dam per second during Week 1.
* **`P10 | P50 | P90` Switcher:**
  * **`P50`** = Median / most likely forecast.
  * **`P10`** = Conservative / drought-risk bound (90% chance inflow is higher than this).
  * **`P90`** = High-flow / flood-risk bound (90% chance inflow stays below this).
  * **`P10 — P90 Band`** = The shaded 80% uncertainty range.

---

## 3. Likely Questions Sir Might Ask (Simple Answers)

* **Q: What model / algorithm are you using?**
  * **A:** Our model is **`ReservoirGNN`**, a spatio-temporal Graph Neural Network built in PyTorch. It combines:
    1. **GAT (Graph Attention Network)** — learns how much upstream dams influence downstream dams.
    2. **TCN (Temporal Convolutional Network)** — captures multi-week rainfall/inflow time patterns.
    3. **Climate Cross-Attention** — adjusts predictions using El Niño (ENSO) and Indian Ocean Dipole (IOD) signals.
    4. **Quantile Prediction Head** — trained with **Pinball (Quantile) Loss** to output `P10`, `P50`, and `P90` together.

* **Q: Where did the data come from?**
  * **A:** Real historical daily data from **2010 to 2024** (5,479 days per dam):
    * **Inflow & Storage:** India-WRIS / Central Water Commission (CWC) & Karnataka WRD gauges.
    * **Weather:** ERA5-Land reanalysis (precipitation, runoff, evaporation, soil moisture).
    * **Climate Indices:** ENSO (`ONI`, `SOI`, `Niño3.4`) and IOD (`DMI`).

* **Q: How is the map built? Which tool did you use?**
  * **A:** We used **Leaflet.js** for the interactive map (with **Esri World Imagery** for Satellite, **Esri Topo** for Terrain, and **Carto Dark** for Dark mode), overlaid with **India state GeoJSON boundaries** and a **D3.js SVG layer** for the river corridors, animated flow particles, and live storage rings.

* **Q: How is the backend connected to this page?**
  * **A:** A **FastAPI** server (`backend/api.py`) loads our trained PyTorch model and validation dataset, and serves live JSON endpoints (`/api/network/{batch}` and `/api/forecast/{batch}/{res_idx}`) whenever you click a dam or scrub the `Val Window` slider.

* **Q: Why do some dams like Srisailam show `Low Fill` in `W-18`?**
  * **A:** Our validation split is **2023**, which was an **El Niño year** in India—monsoon rainfall was weaker in several Krishna basin dams, so the real data accurately reflects lower storage levels there.

---

## 4. Codebase Map — Where Everything Is Coded

### A. Models & Neural Network Architecture (`src/models/`)
* **Main Model (`ReservoirGNN`):** `src/models/reservoir_gnn.py` — combines all 4 modules below into the forward pass.
* **Spatial Graph Attention (`SpatialGAT`):** `src/models/gat_spatial.py` — message passing across the 10-dam river & climate graph.
* **Temporal Convolutional Network (`TemporalTCN`):** `src/models/tcn_temporal.py` — multi-week time-series feature extraction.
* **Climate Cross-Attention (`ClimateCrossAttention`):** `src/models/climate_attention.py` — conditions predictions on ENSO/IOD climate indices.
* **Probabilistic Quantile Head (`QuantilePredictionHead`):** `src/models/quantile_head.py` — outputs `P10`, `P50`, and `P90` for all 12 weeks.
* **Mass Balance & Physics Variant:** `src/models/mass_balance.py` and `src/models/physics_constrained_gnn.py`.

### B. Calculations, Losses & Evaluation
* **Quantile (Pinball) & Physics Losses:** `src/training/losses.py` and `src/training/physics_loss.py`.
* **NSE & Forecast Metrics / Unscaling:** `src/evaluation/metrics.py`, `src/evaluation/evaluator.py`, `src/evaluation/unscale.py`, `src/evaluation/level_eval.py`.
* **Live Feature Unnormalization & Prediction Serving:** `backend/inference_service.py` — unnormalizes node features (`(feats * f_std) + f_mean` in `get_network_data`) and serves 12-week `P10/P50/P90` from `runs/predictions_val.npz` (`get_forecast`).
* **Fill % & Cascade Path Tracing Calculations (Frontend):** `frontend-new/network.js` — `getNodeMetrics()` computes `Fill % = storage_mcm / gross_capacity_mcm * 100`, `getTracedCascadeSet()` walks upstream/downstream edges, and `updateDrawerSparkline()` plots the `P10–P90` envelope.

### C. Datasets, Graph Topology & Configs
* **Reservoir Metadata & River Topology:** `configs/reservoirs.yaml` — coordinates (`lat`, `lon`), `gross_capacity_mcm`, `dead_storage_mcm`, and `upstream` links for all 10 dams.
* **Training & Model Hyperparameters:** `configs/default_config.yaml`.
* **Dataset Loaders & Graph Builder (`src/data/`):**
  * `src/data/wris_loader.py` — loads daily inflow & storage CSVs.
  * `src/data/enso_loader.py` — loads ENSO (`ONI`, `SOI`, `Niño3.4`) & IOD (`DMI`).
  * `src/data/graph_builder.py` — builds the 4 physical + 10 climatological edges.
  * `src/data/dataset.py`, `src/data/preprocessing.py`, and `main.py` (`build_datasets`).
* **Raw Data & Saved Outputs:**
  * `data/raw/wris_v2/` (10 reservoir daily CSVs, 2010–2024)
  * `data/raw/era5/reservoir_era5_daily.csv` (ERA5-Land weather)
  * `data/raw/enso/combined_climate_indices.csv` (ENSO & IOD)
  * `runs/best_model_finetune.pt` (trained weights) & `runs/predictions_val.npz` (saved validation predictions)

### D. Backend API & Network Page UI
* **FastAPI Server:** `backend/api.py`, `backend/model_service.py`, `backend/data_service.py`, `backend/schemas.py`.
* **Network Page & Map Overlay:** `frontend-new/network.html`, `frontend-new/network.js`, `frontend-new/api.js`, and `frontend-new/data/geo/india_states_simplified.geojson`.
