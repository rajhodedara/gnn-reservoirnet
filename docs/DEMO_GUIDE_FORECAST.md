# GNN-ReservoirNet — Forecasts Page Demo Script & Reference Guide

## 1. Live Demo Walkthrough Script (~60–90 seconds)

> *"Sir, this is our **Forecasts** page (`forecast.html`). At the top, we can select any of the **10 reservoirs**, choose a **Forecast Horizon (`1–12 Weeks`)**, pick a **Validation Window (`W-00` to `W-22`)** across different seasons, and click **RUN FORECAST**.*now 
>
> *The main hydrograph plots our model's **12-week probabilistic inflow forecast** in **m³/s**:*
> * *The glowing **cyan line** is **`P50`** — our expected median forecast.*
> * *The **shaded indigo band** between **`P10`** and **`P90`** is the **80% uncertainty envelope** — `P10` is the conservative drought bound and `P90` is the high-flow flood bound.*
> * *The **amber dashed line** is the **actual observed inflow** from real 2023 gauge data so we can visually compare our prediction against reality.*
>
> *On the right is the **Forecast Signal** panel, which computes **Confidence %**, **Dispersion Band (±%)**, **Peak Week**, and the **P10–P90 Range** live from the model's output. Below that are 4 summary cards for quick inspection.*
>
> *Scrolling down, we have the **Network Forecast Matrix** — a **10-reservoir × 12-week (`+1w` to `+12w`) heatmap** showing how inflow ratios (`Forecasted P50 ÷ Reservoir Mean`) evolve across the entire Peninsular India network from the selected validation window. Indigo cells are below normal (`< 0.90`), slate is normal (`0.90–1.09`), and amber/orange-red (`≥ 1.10 / ≥ 1.30`) highlight elevated inflow surges."*

---

## 2. What Each Component & Number Represents

* **Controls Bar:**
  * **`RESERVOIR` (`0–9`):** Selects any of the 10 Peninsular India dams (`Nagarjuna Sagar`, `Srisailam`, `Almatti`, `Tungabhadra`, `Mettur`, `Krishnaraja Sagara`, `Jayakwadi`, `Ujjani`, `Sardar Sarovar`, `Ukai`).
  * **`FORECAST HORIZON` (`1–12 Weeks`):** Adjusts how many future weeks (`+1w` to `+12w`) are plotted on the hydrograph.
  * **`VALIDATION WINDOW` (`W-00` to `W-22`):** Selects the starting date in the 2023 validation year (e.g., `W-00` = Jan dry season, `W-12` = July early monsoon, `W-18` = Oct post-monsoon).
  * **`RUN FORECAST`:** Fetches `GET /api/forecast/{batch}/{res_idx}` and updates the hydrograph, callout, Forecast Signal panel, summary cards, and 10×12 Matrix.
* **Hero Hydrograph & Hover Callout:**
  * **Y-Axis:** Auto-scales dynamically (`0` up to `yMax`) to fit each dam's flow magnitude without clipping.
  * **Pinned Callout (`Week 6` by default, updates when hovering any week dot):** Shows exact `P50`, `P10`, and `P90` in `m³/s` for that week.
* **Forecast Signal Panel (Right Side):**
  * **`CONFIDENCE (%)`:** Computed from the horizon-averaged normalized quantile spread: `94 - (avgSpread / (avgP50 + avgSpread)) × 44` (clamped `52%–93%`). Tighter `P10–P90` bands give higher confidence.
  * **`UNCERTAINTY`:** `±dispersion%` = `avgSpread / (avgP50 + 400) × 100`, categorized as `Low` (`≤ 45%`), `Moderate` (`46–95%`), or `High` (`> 95%`).
  * **`PEAK INFLOW` & `FORECAST RANGE`:** The week with the highest `P50` crest and its `P10 — P90` bounds.
* **Network Forecast Matrix (`10 × 12` Heatmap):**
  * **Columns (`+1w` .. `+12w`):** Lead weeks *ahead* from the selected Validation Window (the actual `PEAK WEEK` column highlights in amber).
  * **Cell Ratio (e.g., `0.85`, `1.31`):** `Forecasted P50[week] ÷ Reservoir 12-Week Mean`.
    * `< 0.90` (Indigo) = Below Normal
    * `0.90–1.09` (Slate) = Normal
    * `1.10–1.29` (Amber) = Elevated
    * `≥ 1.30` (Orange-Red) = High Surge

---

## 3. Likely Questions Sir Might Ask (Simple Answers)

* **Q: How does the model output 3 lines (`P10`, `P50`, `P90`) instead of 1?**
  * **A:** Our `QuantilePredictionHead` outputs 3 values per week (`quantiles = [0.1, 0.5, 0.9]`) trained with **Pinball (Quantile) Loss**. This gives an 80% uncertainty interval (`P10` drought bound, `P50` median forecast, `P90` flood bound) rather than a single overconfident number.

* **Q: Why does the uncertainty band (`P10–P90`) widen in later weeks or during monsoon?**
  * **A:** Weather predictability drops as you look further ahead (`+6w` to `+12w`), and monsoon rainfall has higher variance than dry-season baseflow—so the GNN naturally widens the `P10–P90` band when monsoon uncertainty is high.

* **Q: Where does the orange `Observed Baseline` line come from?**
  * **A:** It’s the real measured historical inflow (`targets` in `runs/predictions_val.npz` from India-WRIS / CWC gauges for 2023) for those exact same 12 weeks, so you can verify how well the `P50` curve and `P10–P90` band capture real inflows.

* **Q: What happens when you change `VALIDATION WINDOW` (`W-12` vs `W-18`)?**
  * **A:** You’re moving the forecast start date across the 2023 validation year—`W-12` starts in early July monsoon (high inflows), while `W-18` starts post-monsoon, and both the hero hydrograph and the 10×12 Network Matrix recompute for the next 12 weeks from that window.

---

## 4. Codebase Map — Where Everything Is Coded

* **Forecasts Page UI, Hydrograph, Signal Panel & Matrix Logic:** `frontend-new/forecast.html` (`drawChart()`, `renderNetworkMatrix()`, `loadForecast()`).
* **API Client:** `frontend-new/api.js` (`APIService.getForecast(batchNum, resIdx)`).
* **FastAPI Endpoint & Prediction Serving:** `backend/api.py` (`@app.get("/api/forecast/{batch_num}/{res_idx}")`) and `backend/inference_service.py` (`get_forecast()`, reading `runs/predictions_val.npz`).
* **Quantile Model Head & Loss Function:** `src/models/quantile_head.py` (`QuantilePredictionHead`) and `src/training/losses.py` (`PinballLoss` / quantile loss).
* **Evaluation & Unscaling:** `src/evaluation/metrics.py` (NSE), `src/evaluation/unscale.py`, and `main.py`.
