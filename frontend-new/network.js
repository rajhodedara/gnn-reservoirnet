(function () {
  const BASIN_COLORS = {
    krishna: "#4dd0e1",
    cauvery: "#34d399",
    narmada: "#f59e0b",
    tapi: "#f59e0b",
    godavari: "#a78bfa"
  };

  const RESERVOIRS = [
    { idx: 0, id: "nagarjuna_sagar", code: "NS", name: "Nagarjuna Sagar", basin: "krishna", river: "Krishna", state: "Telangana / AP", lat: 16.57, lon: 79.31, capacity: 11560, labelDx: 18, labelDy: -4, anchor: "start", upstream: ["srisailam"], downstream: [], defaultFill: 79, defaultInflow: 1420 },
    { idx: 1, id: "srisailam", code: "SR", name: "Srisailam", basin: "krishna", river: "Krishna", state: "Andhra Pradesh", lat: 16.08, lon: 78.86, capacity: 8560, labelDx: -14, labelDy: -22, anchor: "end", upstream: ["almatti", "tungabhadra"], downstream: ["nagarjuna_sagar"], defaultFill: 84, defaultInflow: 1860 },
    { idx: 2, id: "almatti", code: "AL", name: "Almatti", basin: "krishna", river: "Krishna", state: "Karnataka", lat: 16.33, lon: 75.89, capacity: 3440, labelDx: -16, labelDy: -4, anchor: "end", upstream: [], downstream: ["srisailam"], defaultFill: 76, defaultInflow: 940 },
    { idx: 3, id: "tungabhadra", code: "TB", name: "Tungabhadra", basin: "krishna", river: "Tungabhadra", state: "Karnataka", lat: 15.24, lon: 76.32, capacity: 3760, labelDx: -16, labelDy: 6, anchor: "end", upstream: [], downstream: ["srisailam"], defaultFill: 64, defaultInflow: 620 },
    { idx: 4, id: "mettur", code: "MT", name: "Mettur", basin: "cauvery", river: "Cauvery", state: "Tamil Nadu", lat: 11.80, lon: 77.80, capacity: 2646, labelDx: 16, labelDy: 4, anchor: "start", upstream: ["krishnaraja_sagara"], downstream: [], defaultFill: 68, defaultInflow: 480 },
    { idx: 5, id: "krishnaraja_sagara", code: "KRS", name: "Krishnaraja Sagara", basin: "cauvery", river: "Cauvery", state: "Karnataka", lat: 12.43, lon: 76.57, capacity: 1400, labelDx: -16, labelDy: 2, anchor: "end", upstream: [], downstream: ["mettur"], defaultFill: 71, defaultInflow: 390 },
    { idx: 6, id: "jayakwadi", code: "JW", name: "Jayakwadi", basin: "godavari", river: "Godavari", state: "Maharashtra", lat: 19.48, lon: 75.31, capacity: 2909, labelDx: 16, labelDy: 2, anchor: "start", upstream: [], downstream: [], defaultFill: 58, defaultInflow: 310 },
    { idx: 7, id: "ujjani", code: "UJ", name: "Ujjani", basin: "krishna", river: "Bhima", state: "Maharashtra", lat: 18.07, lon: 75.12, capacity: 3140, labelDx: -16, labelDy: -2, anchor: "end", upstream: [], downstream: [], defaultFill: 54, defaultInflow: 275 },
    { idx: 8, id: "sardar_sarovar", code: "SS", name: "Sardar Sarovar", basin: "narmada", river: "Narmada", state: "Gujarat", lat: 21.83, lon: 73.74, capacity: 9500, labelDx: 16, labelDy: -6, anchor: "start", upstream: [], downstream: [], defaultFill: 86, defaultInflow: 2150 },
    { idx: 9, id: "ukai", code: "UK", name: "Ukai", basin: "tapi", river: "Tapi", state: "Gujarat", lat: 21.24, lon: 73.58, capacity: 7414, labelDx: 16, labelDy: 10, anchor: "start", upstream: [], downstream: [], defaultFill: 72, defaultInflow: 890 }
  ];

  const RESERVOIR_MAP = Object.fromEntries(RESERVOIRS.map(r => [r.id, r]));

  const PHYSICAL_EDGES = [
    { source: "almatti", target: "srisailam" },
    { source: "tungabhadra", target: "srisailam" },
    { source: "srisailam", target: "nagarjuna_sagar" },
    { source: "krishnaraja_sagara", target: "mettur" }
  ];

  // Geographic river corridors [lon, lat]
  const RIVER_CORRIDORS = [
    { name: "Krishna", basin: "krishna", coords: [[73.66, 17.92], [74.55, 16.85], [75.89, 16.33], [77.15, 16.18], [78.86, 16.08], [79.31, 16.57], [80.62, 16.51], [81.05, 15.80]] },
    { name: "Bhima", basin: "krishna", coords: [[73.54, 19.07], [74.45, 18.45], [75.12, 18.07], [76.35, 17.20], [77.30, 16.40]] },
    { name: "Tungabhadra", basin: "krishna", coords: [[75.55, 13.93], [76.32, 15.24], [77.40, 15.78], [78.30, 15.95], [78.86, 16.08]] },
    { name: "Cauvery", basin: "cauvery", coords: [[75.52, 12.39], [76.57, 12.43], [77.35, 12.18], [77.80, 11.80], [78.70, 10.85], [79.85, 11.12]] },
    { name: "Godavari", basin: "godavari", coords: [[73.53, 19.93], [75.31, 19.48], [77.30, 19.15], [79.55, 18.75], [81.78, 17.00], [82.30, 16.72]] },
    { name: "Narmada", basin: "narmada", coords: [[81.75, 22.67], [79.93, 23.16], [77.72, 22.75], [75.85, 22.15], [73.74, 21.83], [72.62, 21.65]] },
    { name: "Tapi", basin: "tapi", coords: [[78.25, 21.77], [76.22, 21.30], [74.80, 21.38], [73.58, 21.24], [72.68, 21.12]] }
  ];

  const PENINSULAR_BOUNDS = [[10.6, 72.2], [22.8, 82.8]];

  const state = {
    selectedId: "srisailam",
    batchNum: 18,
    maxBatches: 22,
    activeQuantile: "p50",
    lastForecast: null,
    showClimateEdges: false,
    traceActive: false,
    liveNodes: {},
    climateEdges: [],
    map: null,
    tileLayers: {},
    activeBasemap: "satellite",
    svgOverlay: null,
    svgG: null
  };

  function getBasinColor(basin) {
    return BASIN_COLORS[basin] || "#4dd0e1";
  }

  function getNodeMetrics(res) {
    const live = state.liveNodes[res.id];
    if (!live || !Array.isArray(live.features)) {
      return { inflow: res.defaultInflow, fillPct: res.defaultFill, isLive: false };
    }
    const rawInflow = Math.max(0, Number(live.features[0] || 0));
    const rawStorageMcm = Math.max(0, Number(live.features[1] || 0));
    const fillPct = Math.min(100, Math.max(2, Math.round((rawStorageMcm / (res.capacity || 3000)) * 100)));
    return {
      inflow: Math.round(rawInflow),
      fillPct: Number.isFinite(fillPct) ? fillPct : res.defaultFill,
      isLive: true
    };
  }

  function projectPoint(lon, lat) {
    const pt = state.map.latLngToLayerPoint([lat, lon]);
    return [pt.x, pt.y];
  }

  function buildCurvePath(p1, p2, curvature = 0.18) {
    const dx = p2[0] - p1[0];
    const dy = p2[1] - p1[1];
    const mx = (p1[0] + p2[0]) / 2 - dy * curvature;
    const my = (p1[1] + p2[1]) / 2 + dx * curvature;
    return `M ${p1[0].toFixed(1)},${p1[1].toFixed(1)} Q ${mx.toFixed(1)},${my.toFixed(1)} ${p2[0].toFixed(1)},${p2[1].toFixed(1)}`;
  }

  function fitPeninsularBounds() {
    if (!state.map) return;
    const drawerPad = window.innerWidth >= 640 ? 372 : 20;
    state.map.fitBounds(PENINSULAR_BOUNDS, {
      paddingTopLeft: [24, 56],
      paddingBottomRight: [drawerPad, 32]
    });
  }

  async function initMap() {
    state.map = L.map("leaflet-map", {
      zoomControl: false,
      attributionControl: true,
      minZoom: 4,
      maxZoom: 12
    });

    // Rich Satellite, Terrain & Dark basemaps
    state.tileLayers.satellite = L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      { attribution: "Esri World Imagery", maxZoom: 18 }
    );
    state.tileLayers.terrain = L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
      { attribution: "Esri World Topo", maxZoom: 18 }
    );
    state.tileLayers.dark = L.tileLayer(
      "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
      { attribution: "CartoDB DarkMatter", maxZoom: 19 }
    );

    state.tileLayers.satellite.addTo(state.map);
    fitPeninsularBounds();

    // Load subtle state borders from local GeoJSON
    try {
      const statesGeo = await fetch("data/geo/india_states_simplified.geojson").then(r => r.json());
      L.geoJSON(statesGeo, {
        style: {
          color: "rgba(255, 255, 255, 0.28)",
          weight: 1,
          fillOpacity: 0,
          interactive: false
        }
      }).addTo(state.map);
    } catch (err) {
      console.warn("State GeoJSON load skipped:", err);
    }

    // Add SVG overlay pane for D3 rivers, edges, particles, and nodes
    L.svg({ padding: 0.6 }).addTo(state.map);
    const svgEl = d3.select("#leaflet-map").select("svg")
      .style("pointer-events", "auto");

    const defs = svgEl.append("defs");
    const glow = defs.append("filter").attr("id", "node-glow").attr("x", "-50%").attr("y", "-50%").attr("width", "200%").attr("height", "200%");
    glow.append("feGaussianBlur").attr("stdDeviation", "4").attr("result", "blur");
    const merge = glow.append("feMerge");
    merge.append("feMergeNode").attr("in", "blur");
    merge.append("feMergeNode").attr("in", "SourceGraphic");

    Object.entries(BASIN_COLORS).forEach(([basin, color]) => {
      defs.append("marker")
        .attr("id", `arrow-${basin}`)
        .attr("viewBox", "0 0 10 10")
        .attr("refX", 18)
        .attr("refY", 5)
        .attr("markerWidth", 5.5)
        .attr("markerHeight", 5.5)
        .attr("orient", "auto")
        .append("path")
        .attr("d", "M 0 1.5 L 8.5 5 L 0 8.5 z")
        .attr("fill", color)
        .attr("opacity", 0.95);
    });

    state.svgG = svgEl.select("g");
    state.svgG.append("g").attr("id", "layer-rivers").attr("pointer-events", "none");
    state.svgG.append("g").attr("id", "layer-climate-edges").style("display", "none");
    state.svgG.append("g").attr("id", "layer-physical-edges");
    state.svgG.append("g").attr("id", "layer-flow-particles").attr("pointer-events", "none");
    state.svgG.append("g").attr("id", "layer-nodes");

    state.map.on("zoomend moveend", redrawOverlay);

    redrawOverlay();
    selectReservoir(state.selectedId);
  }

  function redrawOverlay() {
    if (!state.map || !state.svgG) return;

    // 1. Colored River Corridors
    const layerRivers = state.svgG.select("#layer-rivers");
    layerRivers.selectAll("*").remove();
    const lineGen = d3.line()
      .x(d => projectPoint(d[0], d[1])[0])
      .y(d => projectPoint(d[0], d[1])[1])
      .curve(d3.curveCatmullRom.alpha(0.5));

    RIVER_CORRIDORS.forEach(river => {
      const color = getBasinColor(river.basin);
      const selectedRes = RESERVOIR_MAP[state.selectedId];
      const isTracedRiver = state.traceActive && selectedRes && (
        selectedRes.river.toLowerCase() === river.name.toLowerCase() ||
        selectedRes.basin === river.basin
      );
      const riverOpacity = state.traceActive ? (isTracedRiver ? 0.95 : 0.18) : 0.7;
      const riverWidth = isTracedRiver ? 3.2 : 2.2;

      layerRivers.append("path")
        .datum(river.coords)
        .attr("d", lineGen)
        .attr("fill", "none")
        .attr("stroke", "rgba(14, 14, 14, 0.6)")
        .attr("stroke-width", riverWidth + 2.4)
        .attr("stroke-opacity", riverOpacity)
        .attr("stroke-linecap", "round");

      layerRivers.append("path")
        .datum(river.coords)
        .attr("d", lineGen)
        .attr("fill", "none")
        .attr("stroke", color)
        .attr("stroke-width", riverWidth)
        .attr("stroke-opacity", riverOpacity)
        .attr("stroke-linecap", "round");
    });

    renderEdges();
    renderNodes();
  }

  function getTracedCascadeSet(startId) {
    const tracedEdges = new Set();
    const tracedNodes = new Set([startId]);
    // Walk upstream
    const upQueue = [startId];
    while (upQueue.length) {
      const cur = upQueue.shift();
      PHYSICAL_EDGES.forEach(e => {
        if (e.target === cur && !tracedEdges.has(`${e.source}->${e.target}`)) {
          tracedEdges.add(`${e.source}->${e.target}`);
          tracedNodes.add(e.source);
          upQueue.push(e.source);
        }
      });
    }
    // Walk downstream
    const downQueue = [startId];
    while (downQueue.length) {
      const cur = downQueue.shift();
      PHYSICAL_EDGES.forEach(e => {
        if (e.source === cur && !tracedEdges.has(`${e.source}->${e.target}`)) {
          tracedEdges.add(`${e.source}->${e.target}`);
          tracedNodes.add(e.target);
          downQueue.push(e.target);
        }
      });
    }
    return { tracedEdges, tracedNodes };
  }

  function renderEdges() {
    if (!state.map || !state.svgG) return;
    const physGroup = state.svgG.select("#layer-physical-edges");
    const particleGroup = state.svgG.select("#layer-flow-particles");
    const climGroup = state.svgG.select("#layer-climate-edges");

    physGroup.selectAll("*").remove();
    particleGroup.selectAll("*").remove();

    const { tracedEdges } = getTracedCascadeSet(state.selectedId);

    PHYSICAL_EDGES.forEach((edge, idx) => {
      const src = RESERVOIR_MAP[edge.source];
      const dst = RESERVOIR_MAP[edge.target];
      if (!src || !dst) return;
      const p1 = projectPoint(src.lon, src.lat);
      const p2 = projectPoint(dst.lon, dst.lat);
      const pathD = buildCurvePath(p1, p2, 0.16);
      const color = getBasinColor(dst.basin);
      const key = `${edge.source}->${edge.target}`;
      const isTraced = tracedEdges.has(key);
      const opacity = state.traceActive ? (isTraced ? 1.0 : 0.15) : (isTraced ? 0.95 : 0.78);

      const pathId = `phys-edge-${idx}`;
      physGroup.append("path")
        .attr("d", pathD)
        .attr("fill", "none")
        .attr("stroke", "rgba(14, 14, 14, 0.65)")
        .attr("stroke-width", isTraced && state.traceActive ? 6 : 4)
        .attr("stroke-opacity", opacity);

      physGroup.append("path")
        .attr("id", pathId)
        .attr("d", pathD)
        .attr("fill", "none")
        .attr("stroke", color)
        .attr("stroke-width", isTraced && state.traceActive ? 3.5 : (isTraced ? 2.8 : 2.2))
        .attr("stroke-opacity", opacity)
        .attr("filter", isTraced && state.traceActive ? "url(#node-glow)" : null)
        .attr("marker-end", `url(#arrow-${dst.basin})`);

      const particle = particleGroup.append("circle")
        .attr("r", isTraced && state.traceActive ? 4 : (isTraced ? 3.2 : 2.5))
        .attr("fill", "#ffffff")
        .attr("opacity", opacity);

      particle.append("animateMotion")
        .attr("dur", `${isTraced && state.traceActive ? 1.3 : 2.1 + idx * 0.35}s`)
        .attr("repeatCount", "indefinite")
        .append("mpath")
        .attr("href", `#${pathId}`);
    });

    // Climatological GNN edges (auto-show connected ones when Trace Flow is active!)
    climGroup.selectAll("*").remove();
    const physSet = new Set(PHYSICAL_EDGES.map(e => `${e.source}->${e.target}`));
    const extraEdges = state.climateEdges.filter(e => !physSet.has(`${e.source}->${e.target}`) && e.source !== e.target);

    climGroup.style("display", (state.showClimateEdges || state.traceActive) ? "block" : "none");

    extraEdges.forEach((edge, idx) => {
      const src = RESERVOIR_MAP[edge.source];
      const dst = RESERVOIR_MAP[edge.target];
      if (!src || !dst) return;
      const p1 = projectPoint(src.lon, src.lat);
      const p2 = projectPoint(dst.lon, dst.lat);
      const isConnected = state.selectedId === edge.source || state.selectedId === edge.target;
      if (state.traceActive && !state.showClimateEdges && !isConnected) return;

      const climColor = getBasinColor(src.basin);
      const pathD = buildCurvePath(p1, p2, -0.22);
      const climId = `clim-edge-${idx}`;
      climGroup.append("path")
        .attr("id", climId)
        .attr("d", pathD)
        .attr("fill", "none")
        .attr("stroke", isConnected ? climColor : "#7bd0ff")
        .attr("stroke-width", isConnected ? (state.traceActive ? 2.4 : 1.8) : 1.1)
        .attr("stroke-dasharray", "5 4")
        .attr("stroke-opacity", isConnected ? 0.92 : 0.3);

      if (state.traceActive && isConnected) {
        const p = particleGroup.append("circle").attr("r", 3).attr("fill", climColor);
        p.append("animateMotion").attr("dur", "1.8s").attr("repeatCount", "indefinite").append("mpath").attr("href", `#${climId}`);
      }
    });
  }

  function renderNodes() {
    if (!state.map || !state.svgG) return;
    const nodeGroup = state.svgG.select("#layer-nodes");
    nodeGroup.selectAll("*").remove();

    const tooltip = document.getElementById("graph-tooltip");
    const stage = document.getElementById("network-stage");

    RESERVOIRS.forEach(res => {
      const [x, y] = projectPoint(res.lon, res.lat);
      const metrics = getNodeMetrics(res);
      const basinColor = getBasinColor(res.basin);
      const isSelected = state.selectedId === res.id;
      const isHighFill = metrics.fillPct >= 80;
      const ringColor = isHighFill ? "#fb7185" : basinColor;

      const g = nodeGroup.append("g")
        .attr("class", "cursor-pointer")
        .style("pointer-events", "auto")
        .attr("transform", `translate(${x.toFixed(1)}, ${y.toFixed(1)})`);

      if (isSelected) {
        g.append("circle")
          .attr("r", 22)
          .attr("fill", basinColor)
          .attr("fill-opacity", 0.22);
      }

      g.append("circle")
        .attr("r", isSelected ? 13 : 10.5)
        .attr("fill", "#141313")
        .attr("stroke", ringColor)
        .attr("stroke-width", isSelected ? 2.5 : 1.8)
        .attr("filter", isSelected ? "url(#node-glow)" : null);

      const arcRadius = isSelected ? 13 : 10.5;
      const arcGen = d3.arc()
        .innerRadius(arcRadius - 2.5)
        .outerRadius(arcRadius)
        .startAngle(0)
        .endAngle((metrics.fillPct / 100) * Math.PI * 2);

      g.append("path")
        .attr("d", arcGen())
        .attr("fill", isHighFill ? "#fb7185" : basinColor)
        .attr("opacity", 0.95);

      g.append("circle")
        .attr("r", isSelected ? 4 : 3)
        .attr("fill", basinColor);

      g.append("text")
        .attr("x", res.labelDx)
        .attr("y", res.labelDy)
        .attr("text-anchor", res.anchor)
        .attr("fill", "#ffffff")
        .attr("font-family", "Manrope, sans-serif")
        .attr("font-size", isSelected ? "12.5px" : "11.5px")
        .attr("font-weight", "700")
        .style("text-shadow", "0 1px 4px #000, 0 0 8px #000, 0 0 12px #000")
        .text(res.name);

      g.append("text")
        .attr("x", res.labelDx)
        .attr("y", res.labelDy + 13)
        .attr("text-anchor", res.anchor)
        .attr("fill", isHighFill ? "#fb7185" : basinColor)
        .attr("font-family", "ui-monospace, monospace")
        .attr("font-size", "9.5px")
        .attr("font-weight", "700")
        .style("text-shadow", "0 1px 4px #000, 0 0 8px #000")
        .text(`${res.basin.toUpperCase()} · ${metrics.fillPct}%`);

      g.on("click", (event) => {
        L.DomEvent.stopPropagation(event);
        selectReservoir(res.id);
      });
      g.on("mousemove", (event) => {
        const rect = stage.getBoundingClientRect();
        document.getElementById("tt-title").textContent = res.name;
        document.getElementById("tt-basin").textContent = `${res.river} Basin`;
        document.getElementById("tt-inflow").textContent = `${metrics.inflow.toLocaleString()} m³/s`;
        document.getElementById("tt-storage").textContent = `${metrics.fillPct}%`;
        document.getElementById("tt-up").textContent = res.upstream.length ? res.upstream.map(u => RESERVOIR_MAP[u]?.name || u).join(", ") : "Headwater";
        document.getElementById("tt-down").textContent = res.downstream.length ? res.downstream.map(d => RESERVOIR_MAP[d]?.name || d).join(", ") : "Terminal";
        tooltip.classList.remove("hidden");
        tooltip.style.left = `${Math.min(event.clientX - rect.left + 16, rect.width - 250)}px`;
        tooltip.style.top = `${Math.min(event.clientY - rect.top + 16, rect.height - 150)}px`;
      });
      g.on("mouseleave", () => tooltip.classList.add("hidden"));
    });
  }

  function updateDrawerSparkline(fc, accentColor, activeQ = "p50") {
    const svg = document.getElementById("drawer-sparkline-svg");
    if (!svg || !fc || !Array.isArray(fc.p50) || fc.p50.length < 2) return;
    const n = fc.p50.length;
    const p10 = (fc.p10 || fc.p50).map(Number);
    const p50 = fc.p50.map(Number);
    const p90 = (fc.p90 || fc.p50).map(Number);
    const allVals = [...p10, ...p50, ...p90];
    const minV = Math.min(...allVals);
    const maxV = Math.max(...allVals);
    const span = Math.max(1, maxV - minV);

    const xOf = (_, i) => (i / (n - 1)) * 100;
    const yOf = (v) => 90 - ((v - minV) / span) * 76;

    const lineGen = d3.line().x(xOf).y(yOf).curve(d3.curveMonotoneX);
    const areaGen = d3.area()
      .x(xOf)
      .y0((_, i) => yOf(p10[i]))
      .y1((_, i) => yOf(p90[i]))
      .curve(d3.curveMonotoneX);

    const y90 = Math.max(12, Math.min(88, yOf(p90[n - 1])));
    const y50 = Math.max(12, Math.min(88, yOf(p50[n - 1])));
    const y10 = Math.max(12, Math.min(88, yOf(p10[n - 1])));
    const lbl50 = Math.abs(y50 - y10) < 12 ? Math.max(12, y10 - 13) : y50;
    const lbl90 = Math.abs(y90 - lbl50) < 12 ? Math.max(10, lbl50 - 13) : y90;

    const hi = accentColor || "#4dd0e1";
    const s90 = activeQ === "p90" ? `stroke="${hi}" stroke-width="2.3"` : `stroke="rgba(255, 255, 255, 0.35)" stroke-width="1.2" stroke-dasharray="2 2"`;
    const s50 = activeQ === "p50" ? `stroke="${hi}" stroke-width="2.3"` : `stroke="rgba(255, 255, 255, 0.35)" stroke-width="1.2" stroke-dasharray="2 2"`;
    const s10 = activeQ === "p10" ? `stroke="${hi}" stroke-width="2.3"` : `stroke="rgba(255, 255, 255, 0.25)" stroke-width="1.2" stroke-dasharray="2 2"`;

    svg.innerHTML = `
      <path d="${areaGen(p50)}" fill="rgba(77, 208, 225, 0.14)" />
      <path d="${lineGen(p90)}" fill="none" ${s90} stroke-linecap="round" />
      <path d="${lineGen(p10)}" fill="none" ${s10} stroke-linecap="round" />
      <path d="${lineGen(p50)}" fill="none" ${s50} stroke-linecap="round" />
      <text x="98" y="${lbl90.toFixed(1)}" text-anchor="end" fill="${activeQ === "p90" ? hi : "#8e9192"}" font-family="ui-monospace, monospace" font-size="9" font-weight="${activeQ === "p90" ? "700" : "400"}">P90</text>
      <text x="98" y="${lbl50.toFixed(1)}" text-anchor="end" fill="${activeQ === "p50" ? hi : "#8e9192"}" font-family="ui-monospace, monospace" font-size="9" font-weight="${activeQ === "p50" ? "700" : "400"}">P50</text>
      <text x="98" y="${y10.toFixed(1)}" text-anchor="end" fill="${activeQ === "p10" ? hi : "#8e9192"}" font-family="ui-monospace, monospace" font-size="9" font-weight="${activeQ === "p10" ? "700" : "400"}">P10</text>
    `;
  }

  function renderForecastOutlook() {
    const fc = state.lastForecast;
    const res = RESERVOIR_MAP[state.selectedId];
    if (!fc || !res) return;
    const q = state.activeQuantile;
    const qLabel = q.toUpperCase();
    const titleEl = document.getElementById("drawer-outlook-title");
    if (titleEl) titleEl.textContent = `12-WEEK OUTLOOK (${qLabel})`;

    const arr = fc[q] || fc.p50 || [];
    const valW1 = Math.round(arr[0] || 0);
    const p10w1 = Math.round((fc.p10 && fc.p10[0]) || 0);
    const p90w1 = Math.round((fc.p90 && fc.p90[0]) || 0);
    document.getElementById("drawer-p50").textContent = valW1.toLocaleString();
    document.getElementById("drawer-band").textContent = `${p10w1.toLocaleString()} — ${p90w1.toLocaleString()} m³/s`;
    updateDrawerSparkline(fc, getBasinColor(res.basin), q);
  }

  async function selectReservoir(id) {
    const res = RESERVOIR_MAP[id];
    if (!res) return;
    state.selectedId = id;
    if (window.AppState) window.AppState.currentReservoirIdx = res.idx;

    const drawer = document.getElementById("reservoir-drawer");
    drawer.classList.remove("translate-x-full");
    document.getElementById("canvas-tools")?.classList.add("sm:right-[388px]");

    const metrics = getNodeMetrics(res);
    document.getElementById("drawer-title").textContent = res.name.toUpperCase();
    document.getElementById("drawer-subtitle").textContent = `${res.river} Basin · ${res.state} · ${res.lat.toFixed(2)}°N, ${res.lon.toFixed(2)}°E`;
    document.getElementById("drawer-up-count").textContent = res.upstream.length;
    document.getElementById("drawer-down-count").textContent = res.downstream.length;
    document.getElementById("drawer-gnn-weight").textContent = `${metrics.fillPct}%`;

    const statusEl = document.getElementById("drawer-status");
    if (statusEl) {
      if (metrics.fillPct >= 80) {
        statusEl.textContent = "High Fill";
        statusEl.className = "px-2 py-0.5 rounded-full text-[10px] font-mono-data font-semibold bg-[#fb7185]/20 text-[#fb7185] border border-[#fb7185]/40 uppercase tracking-wider";
      } else if (metrics.fillPct < 30) {
        statusEl.textContent = "Low Fill";
        statusEl.className = "px-2 py-0.5 rounded-full text-[10px] font-mono-data font-semibold bg-[#f59e0b]/20 text-[#f59e0b] border border-[#f59e0b]/40 uppercase tracking-wider";
      } else {
        statusEl.textContent = "Normal";
        statusEl.className = "px-2 py-0.5 rounded-full text-[10px] font-mono-data font-semibold bg-accent/15 text-accent border border-accent/30 uppercase tracking-wider";
      }
    }

    const forecastLink = document.getElementById("drawer-forecast-link");
    if (forecastLink) {
      forecastLink.href = `forecast.html?res=${res.id}&batch=${state.batchNum}`;
    }

    const connList = document.getElementById("drawer-connected-list");
    connList.innerHTML = "";
    const links = [
      ...res.upstream.map(u => ({ id: u, role: "UPSTREAM", icon: "arrow_upward", cls: "text-accent-secondary bg-accent-secondary/15" })),
      ...res.downstream.map(d => ({ id: d, role: "DOWNSTREAM", icon: "arrow_downward", cls: "text-accent bg-accent/15" }))
    ];
    if (links.length === 0) {
      connList.innerHTML = `<div class="py-2 px-3 rounded bg-surface-container-low text-outline text-xs">Independent headwater / coastal-basin node (linked via climatological attention).</div>`;
    } else {
      links.forEach(item => {
        const target = RESERVOIR_MAP[item.id];
        if (!target) return;
        const tm = getNodeMetrics(target);
        const row = document.createElement("div");
        row.className = "py-1.5 px-3 rounded bg-surface-container-low hover:bg-surface-container-high transition-colors cursor-pointer flex items-center justify-between";
        row.innerHTML = `
          <div class="flex items-center gap-2 text-primary">
            <span class="material-symbols-outlined text-accent text-[16px]">${item.icon}</span>
            <span class="font-medium font-sans text-xs">${target.name}</span>
          </div>
          <div class="flex items-center gap-2">
            <span class="text-outline text-[11px]">${tm.fillPct}%</span>
            <span class="px-1.5 py-0.5 rounded text-[10px] ${item.cls}">${item.role}</span>
          </div>
        `;
        row.addEventListener("click", () => selectReservoir(target.id));
        connList.appendChild(row);
      });
    }

    renderEdges();
    renderNodes();

    if (window.APIService) {
      const fc = await APIService.getForecast(state.batchNum, res.idx);
      if (fc && fc.p50 && fc.p50.length) {
        state.lastForecast = fc;
        renderForecastOutlook();
      }
    }
  }

  async function loadNetworkBatch(batchNum) {
    state.batchNum = Math.max(0, Math.min(state.maxBatches, batchNum));
    document.getElementById("batch-slider").value = state.batchNum;
    document.getElementById("batch-label").textContent = `W-${String(state.batchNum).padStart(2, "0")}`;

    if (!window.APIService) return;
    const data = await APIService.getNetwork(state.batchNum);
    const dot = document.getElementById("api-status-dot");
    if (data && Array.isArray(data.nodes)) {
      data.nodes.forEach(n => { state.liveNodes[n.id] = n; });
      state.climateEdges = Array.isArray(data.edges) ? data.edges : [];
      if (dot) dot.className = "w-2 h-2 rounded-full bg-success animate-pulse";
      renderEdges();
      renderNodes();
      selectReservoir(state.selectedId);
    } else if (dot) {
      dot.className = "w-2 h-2 rounded-full bg-[#f59e0b]";
    }
  }

  function switchBasemap(mode) {
    if (!state.map || !state.tileLayers[mode]) return;
    Object.values(state.tileLayers).forEach(layer => {
      if (state.map.hasLayer(layer)) state.map.removeLayer(layer);
    });
    state.tileLayers[mode].addTo(state.map);
    state.activeBasemap = mode;

    const activeCls = "px-3 py-1.5 rounded font-sans text-[11px] uppercase tracking-wider bg-surface-container-highest text-accent font-semibold transition-all shadow-sm";
    const idleCls = "px-3 py-1.5 rounded font-sans text-[11px] uppercase tracking-wider text-outline hover:text-primary hover:bg-surface-container-high transition-all";
    document.getElementById("basemap-satellite").className = mode === "satellite" ? activeCls : idleCls;
    document.getElementById("basemap-terrain").className = mode === "terrain" ? activeCls : idleCls;
    document.getElementById("basemap-dark").className = mode === "dark" ? activeCls : idleCls;
  }

  function setupSearch() {
    const input = document.getElementById("hero-search-input");
    const dropdown = document.getElementById("hero-search-dropdown");
    const arrow = document.getElementById("hero-search-arrow");
    if (!input || !dropdown) return;

    function renderDropdown(filter = "") {
      const q = filter.trim().toLowerCase();
      const matches = RESERVOIRS.filter(r =>
        r.name.toLowerCase().includes(q) || r.basin.toLowerCase().includes(q) || r.state.toLowerCase().includes(q)
      );
      dropdown.innerHTML = "";
      matches.forEach(r => {
        const item = document.createElement("button");
        item.type = "button";
        item.className = "w-full px-3.5 py-2.5 text-left hover:bg-surface-container-high flex items-center justify-between border-b border-outline-variant/20 last:border-0 transition-colors";
        item.innerHTML = `
          <div>
            <div class="text-primary font-medium text-xs">${r.name}</div>
            <div class="text-outline text-[10px] uppercase tracking-wider">${r.river} Basin · ${r.state}</div>
          </div>
          <span class="w-2.5 h-2.5 rounded-full" style="background:${getBasinColor(r.basin)}"></span>
        `;
        item.addEventListener("click", () => {
          input.value = r.name;
          dropdown.classList.add("hidden");
          dropdown.classList.remove("flex");
          if (arrow) arrow.style.transform = "rotate(0deg)";
          selectReservoir(r.id);
        });
        dropdown.appendChild(item);
      });
    }

    input.addEventListener("focus", () => {
      renderDropdown(input.value);
      dropdown.classList.remove("hidden");
      dropdown.classList.add("flex");
      if (arrow) arrow.style.transform = "rotate(180deg)";
    });
    input.addEventListener("input", () => {
      renderDropdown(input.value);
      dropdown.classList.remove("hidden");
      dropdown.classList.add("flex");
    });
    document.addEventListener("click", (e) => {
      if (!input.contains(e.target) && !dropdown.contains(e.target)) {
        dropdown.classList.add("hidden");
        dropdown.classList.remove("flex");
        if (arrow) arrow.style.transform = "rotate(0deg)";
      }
    });
  }

  function setupControls() {
    document.getElementById("basemap-satellite")?.addEventListener("click", () => switchBasemap("satellite"));
    document.getElementById("basemap-terrain")?.addEventListener("click", () => switchBasemap("terrain"));
    document.getElementById("basemap-dark")?.addEventListener("click", () => switchBasemap("dark"));

    document.getElementById("btn-close-drawer")?.addEventListener("click", () => {
      document.getElementById("reservoir-drawer").classList.add("translate-x-full");
      document.getElementById("canvas-tools")?.classList.remove("sm:right-[388px]");
    });
    document.getElementById("btn-reopen-drawer")?.addEventListener("click", () => {
      const drawer = document.getElementById("reservoir-drawer");
      const tools = document.getElementById("canvas-tools");
      const isHidden = drawer.classList.toggle("translate-x-full");
      if (isHidden) tools?.classList.remove("sm:right-[388px]");
      else tools?.classList.add("sm:right-[388px]");
    });

    document.getElementById("btn-zoom-in")?.addEventListener("click", () => state.map?.zoomIn());
    document.getElementById("btn-zoom-out")?.addEventListener("click", () => state.map?.zoomOut());
    document.getElementById("btn-reset-view")?.addEventListener("click", () => {
      state.traceActive = false;
      const traceBtn = document.getElementById("btn-trace-flow");
      if (traceBtn) {
        traceBtn.className = "w-full py-2 px-4 rounded-full bg-surface-container hover:bg-surface-container-high text-primary font-medium font-sans text-xs uppercase tracking-wider flex items-center justify-center gap-1.5 transition-all border border-outline-variant/60";
        traceBtn.querySelector("span:last-child").textContent = "Trace Flow Connections";
      }
      fitPeninsularBounds();
      selectReservoir("srisailam");
      redrawOverlay();
    });
    document.getElementById("btn-fullscreen-toggle")?.addEventListener("click", () => {
      const stage = document.getElementById("network-stage");
      if (!document.fullscreenElement) stage?.requestFullscreen?.();
      else document.exitFullscreen?.();
    });

    document.getElementById("btn-trace-flow")?.addEventListener("click", () => {
      state.traceActive = !state.traceActive;
      const traceBtn = document.getElementById("btn-trace-flow");
      if (traceBtn) {
        traceBtn.className = state.traceActive
          ? "w-full py-2 px-4 rounded-full bg-accent/15 text-accent font-semibold font-sans text-xs uppercase tracking-wider flex items-center justify-center gap-1.5 transition-all border border-accent/60 shadow-[0_0_16px_rgba(77,208,225,0.2)]"
          : "w-full py-2 px-4 rounded-full bg-surface-container hover:bg-surface-container-high text-primary font-medium font-sans text-xs uppercase tracking-wider flex items-center justify-center gap-1.5 transition-all border border-outline-variant/60";
        traceBtn.querySelector("span:last-child").textContent = state.traceActive ? "Tracing Flow (Active)" : "Trace Flow Connections";
      }
      redrawOverlay();
    });

    const btnGraph = document.getElementById("view-mode-graph");
    const btnClimate = document.getElementById("view-mode-climate");
    btnGraph?.addEventListener("click", () => {
      state.showClimateEdges = false;
      state.svgG?.select("#layer-climate-edges").style("display", "none");
      btnGraph.className = "px-3 py-1.5 rounded font-sans text-[11px] uppercase tracking-wider bg-surface-container-highest text-accent font-semibold transition-all shadow-sm";
      btnClimate.className = "px-3 py-1.5 rounded font-sans text-[11px] uppercase tracking-wider text-outline hover:text-primary hover:bg-surface-container-high transition-all";
    });
    btnClimate?.addEventListener("click", () => {
      state.showClimateEdges = !state.showClimateEdges;
      state.svgG?.select("#layer-climate-edges").style("display", state.showClimateEdges ? "block" : "none");
      if (state.showClimateEdges) {
        btnClimate.className = "px-3 py-1.5 rounded font-sans text-[11px] uppercase tracking-wider bg-surface-container-highest text-accent-secondary font-semibold transition-all shadow-sm";
      } else {
        btnClimate.className = "px-3 py-1.5 rounded font-sans text-[11px] uppercase tracking-wider text-outline hover:text-primary hover:bg-surface-container-high transition-all";
      }
    });

    ["p10", "p50", "p90"].forEach(q => {
      document.getElementById(`q-btn-${q}`)?.addEventListener("click", () => {
        state.activeQuantile = q;
        ["p10", "p50", "p90"].forEach(k => {
          const btn = document.getElementById(`q-btn-${k}`);
          if (!btn) return;
          btn.className = k === q
            ? "px-1.5 py-0.5 rounded font-mono-data text-[10px] bg-surface-container-highest text-accent font-semibold transition-colors"
            : "px-1.5 py-0.5 rounded font-mono-data text-[10px] text-outline hover:text-primary transition-colors";
        });
        renderForecastOutlook();
      });
    });

    const slider = document.getElementById("batch-slider");
    slider?.addEventListener("input", (e) => loadNetworkBatch(Number(e.target.value)));
    document.getElementById("btn-batch-prev")?.addEventListener("click", () => loadNetworkBatch(state.batchNum - 1));
    document.getElementById("btn-batch-next")?.addEventListener("click", () => loadNetworkBatch(state.batchNum + 1));

    window.addEventListener("metadataLoaded", (e) => {
      if (e.detail && typeof e.detail.max_batches === "number") {
        state.maxBatches = e.detail.max_batches;
        if (slider) slider.max = state.maxBatches;
      }
      loadNetworkBatch(Math.min(state.batchNum, state.maxBatches));
    });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    setupSearch();
    setupControls();
    await initMap();
    loadNetworkBatch(state.batchNum);
  });
})();
