"""
Interactive Curved Bezier Node-Graph Architecture Explorer (Streamlit 1.60 CCv2).
Directly modeled on Reference Image 1 (Control AI Policy Platform):
  - Glowing violet root orb with telemetry ring
  - Curved Bezier branches to 5 interactive architectural stage cards
  - Fan-out curves from active stage to every exact PyTorch layer/block node
  - Floating right-hand detail inspector with dot-matrix parameter share visualizer
  - Zoom, Pan, Reset, Stage Filtering, and full keyboard accessibility (Tab/Enter/Escape).
"""
from __future__ import annotations

import streamlit as st

from app.ui.charts import get_theme, themed_dataframe
from app.ui.registry import arch_tree_to_dataframe, build_arch_tree_spec

_TREE_HTML = """
<div class="at-shell" role="region" aria-label="Eksplorasi Pohon Arsitektur Neural Interaktif">
  <div class="at-topbar">
    <div class="at-brand-pill">
      <span class="at-code" id="atCode">E3</span>
      <span class="at-name" id="atName">SMP SegFormer MiT-B2</span>
      <span class="at-bands" id="atBands">all14 (14ch)</span>
    </div>
    <div class="at-tools" role="toolbar" aria-label="Kontrol grafik arsitektur">
      <button type="button" class="at-btn" id="btnZoomOut" aria-label="Perkecil">-</button>
      <button type="button" class="at-btn" id="btnZoomReset" aria-label="Reset zoom dan posisi">100%</button>
      <button type="button" class="at-btn" id="btnZoomIn" aria-label="Perbesar">+</button>
      <span class="at-sep" aria-hidden="true"></span>
      <button type="button" class="at-btn active" id="btnShowFlow">Forward Flow</button>
      <button type="button" class="at-btn" id="btnShowTree">Stage Tree</button>
    </div>
  </div>

  <div class="at-main">
    <div class="at-canvas-wrap" id="atCanvasWrap" tabindex="0" aria-label="Area grafik Forward Flow arsitektur interaktif. Seret untuk menggeser, gunakan tombol plus/minus untuk zoom, klik blok layer untuk inspeksi.">
      <svg id="atSvg" viewBox="0 0 860 520" preserveAspectRatio="xMidYMid meet"></svg>
      <div class="at-hint">Alur sekuensial kiri->kanan (U-Pyramid / All-MLP) + Skip Connections · Klik blok layer untuk inspeksi · Esc reset</div>
    </div>

    <aside class="at-inspector" aria-live="polite" aria-label="Selected layer inspector">
      <div class="ins-kicker" id="insRole">ARCHITECTURE STAGE</div>
      <h3 class="ins-title" id="insTitle">MiT-B2 Transformer</h3>
      <div class="ins-sub" id="insModule">src/models/transfer.py</div>

      <div class="ins-eq-card">
        <div class="ins-eq-top">
          <span class="ins-eq-lbl">Relative Parameter Share</span>
          <span class="ins-eq-tag" id="insParamsTag">24.76M total</span>
        </div>
        <div class="ins-eq-row">
          <div class="ins-eq-pct" id="insShareVal">76%</div>
          <div class="ins-eq-bars" id="insEqBars" aria-hidden="true"></div>
        </div>
      </div>

      <div class="ins-grid">
        <div class="ins-tile">
          <div class="ins-tk">Input Tensor</div>
          <div class="ins-tv" id="insInShape">(B, 14, 128, 128)</div>
        </div>
        <div class="ins-tile">
          <div class="ins-tk">Output Tensor</div>
          <div class="ins-tv accent" id="insOutShape">(B, 512, 4, 4)</div>
        </div>
        <div class="ins-tile">
          <div class="ins-tk">Norm / Activation</div>
          <div class="ins-tv" id="insAct">GELU + LN</div>
        </div>
        <div class="ins-tile">
          <div class="ins-tk">3-Seed Mean F1</div>
          <div class="ins-tv peach" id="insModelF1">0.6637</div>
        </div>
      </div>

      <div class="ins-note-box">
        <div class="ins-nk">Design Analysis</div>
        <p class="ins-nt" id="insNote"></p>
      </div>

      <div class="ins-foot">
        <span id="insPretrain"></span>
        <span id="insSchedule"></span>
      </div>
    </aside>
  </div>
</div>
"""

_TREE_CSS = """
* { box-sizing: border-box; }
.at-shell {
  width: 100%;
  background: #0B0F17;
  border: 1px solid #263147;
  border-radius: 14px;
  overflow: hidden;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  color: #F1F5F9;
}
.at-topbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  padding: 10px 14px;
  background: #101624;
  border-bottom: 1px solid #263147;
}
.at-brand-pill {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.at-code {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  font-weight: 700;
  color: #05070B;
  background: #FB855B;
  padding: 2px 8px;
  border-radius: 6px;
}
.at-name {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 14.5px;
  font-weight: 700;
  color: #F1F5F9;
}
.at-bands {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  color: #A78BFA;
  background: #1B2335;
  border: 1px solid #364563;
  padding: 2px 8px;
  border-radius: 6px;
}
.at-tools {
  display: flex;
  align-items: center;
  gap: 6px;
  background: #131926;
  border: 1px solid #263147;
  border-radius: 10px;
  padding: 4px 6px;
}
.at-sep {
  width: 1px;
  height: 18px;
  background: #2C3042;
  margin: 0 2px;
}
.at-btn {
  cursor: pointer;
  background: transparent;
  color: #B4B6C7;
  border: 1px solid transparent;
  border-radius: 7px;
  padding: 4px 10px;
  min-height: 30px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  font-weight: 500;
  white-space: nowrap;
  flex-shrink: 0;
  transition: background-color 120ms ease, color 120ms ease, border-color 120ms ease;
}
.at-btn:hover {
  background: #1F2333;
  color: #F5F5F7;
}
.at-btn.active {
  background: #211D38;
  border-color: #8B5CF6;
  color: #F5F5F7;
}
.at-btn:focus-visible,
.at-canvas-wrap:focus-visible {
  outline: 2px solid #A78BFA;
  outline-offset: 2px;
}

.at-main {
  display: grid;
  grid-template-columns: minmax(0, 1.72fr) minmax(275px, 1fr);
  min-height: 530px;
}
.at-canvas-wrap {
  position: relative;
  background: radial-gradient(circle at 22% 48%, rgba(139, 92, 246, 0.13) 0%, rgba(19, 25, 38, 0.25) 48%, #0B0F17 82%);
  overflow: hidden;
  cursor: grab;
  user-select: none;
}
.at-canvas-wrap:active { cursor: grabbing; }
#atSvg {
  width: 100%;
  height: 525px;
  display: block;
}
.at-hint {
  position: absolute;
  left: 12px;
  bottom: 9px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 10px;
  color: #94A3B8;
  background: rgba(11, 15, 23, 0.88);
  border: 1px solid #263147;
  padding: 4px 9px;
  border-radius: 6px;
  pointer-events: none;
}

/* SVG interactive nodes */
.stage-card-g, .leaf-node-g { cursor: pointer; }
.stage-card-g:focus-visible rect,
.leaf-node-g:focus-visible rect {
  stroke: #A78BFA;
  stroke-width: 2;
}

/* Floating Right Inspector (Obsidian Geo-AI) */
.at-inspector {
  background: linear-gradient(180deg, #131926 0%, #0F1522 100%);
  border-left: 1px solid #263147;
  padding: 18px 16px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.ins-kicker {
  font-family: 'JetBrains Mono', monospace;
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #A78BFA;
}
.ins-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 18px;
  font-weight: 700;
  color: #F1F5F9;
  margin: -6px 0 0 0;
  line-height: 1.22;
}
.ins-sub {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  color: #94A3B8;
  margin-top: -6px;
}
.ins-eq-card {
  background: #0B0F17;
  border: 1px solid #263147;
  border-radius: 10px;
  padding: 11px 12px;
}
.ins-eq-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
}
.ins-eq-lbl {
  font-size: 11.5px;
  color: #B6B8C8;
}
.ins-eq-tag {
  font-family: 'JetBrains Mono', monospace;
  font-size: 10px;
  color: #FF8A65;
  border: 1px solid rgba(255, 138, 101, 0.35);
  background: rgba(255, 138, 101, 0.08);
  padding: 2px 7px;
  border-radius: 6px;
}
.ins-eq-row {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 12px;
}
.ins-eq-pct {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 26px;
  font-weight: 700;
  color: #F5F5F7;
  line-height: 1;
}
.ins-eq-bars {
  display: flex;
  align-items: flex-end;
  gap: 3px;
  height: 30px;
}
.eq-col {
  display: flex;
  flex-direction: column-reverse;
  gap: 2px;
}
.eq-dot {
  width: 3.5px;
  height: 3.5px;
  border-radius: 50%;
  background: #252A3A;
}
.eq-dot.on { background: #A78BFA; }
.eq-dot.peak { background: #FF8A65; }

.ins-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}
.ins-tile {
  background: #171F2F;
  border: 1px solid #263147;
  border-radius: 9px;
  padding: 9px 10px;
  min-width: 0;
}
.ins-tk {
  font-family: 'JetBrains Mono', monospace;
  font-size: 9.5px;
  color: #94A3B8;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  margin-bottom: 4px;
}
.ins-tv {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  font-weight: 600;
  color: #F1F5F9;
  overflow-wrap: anywhere;
}
.ins-tv.accent { color: #A78BFA; }
.ins-tv.peach { color: #FB855B; }

.ins-note-box {
  background: #171F2F;
  border: 1px solid #263147;
  border-radius: 9px;
  padding: 10px 12px;
}
.ins-nk {
  font-family: 'JetBrains Mono', monospace;
  font-size: 10px;
  color: #34D399;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  margin-bottom: 4px;
}
.ins-nt {
  margin: 0;
  font-size: 12px;
  color: #CBD5E1;
  line-height: 1.5;
}
.ins-foot {
  margin-top: auto;
  padding-top: 10px;
  border-top: 1px solid #263147;
  display: flex;
  flex-direction: column;
  gap: 3px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 10px;
  color: #94A3B8;
}

@media (max-width: 880px) {
  .at-main {
    grid-template-columns: 1fr;
  }
  #atSvg { height: 420px; }
  .at-inspector {
    border-left: none;
    border-top: 1px solid #242938;
  }
}
@media (max-width: 540px) {
  .at-toolbar {
    flex-wrap: wrap;
    width: 100%;
    justify-content: space-between;
  }
  .at-btn {
    padding: 4px 7px;
    font-size: 10px;
  }
}

/* Light Mode ("White Studio") overrides for Interactive Architecture Tree */
.at-shell.at-light {
  background: #FFFFFF;
  border-color: #E2E5EE;
  color: #0F1117;
  box-shadow: 0 2px 10px rgba(15, 17, 23, 0.05);
}
.at-shell.at-light .at-topbar {
  background: #F8F9FC;
  border-bottom-color: #E2E5EE;
}
.at-shell.at-light .at-name { color: #0F1117; }
.at-shell.at-light .at-code { color: #FFFFFF; background: #C2410C; }
.at-shell.at-light .at-bands {
  color: #6D28D9;
  background: #F3F0FF;
  border-color: #DDD6FE;
}
.at-shell.at-light .at-tools {
  background: #ECEFF5;
  border-color: #D7DCE8;
}
.at-shell.at-light .at-sep { background: #CBD2E0; }
.at-shell.at-light .at-btn { color: #52586A; }
.at-shell.at-light .at-btn:hover { background: #E1E6F0; color: #0F1117; }
.at-shell.at-light .at-btn.active {
  background: #FFFFFF;
  border-color: #7C3AED;
  color: #5B21B6;
}
.at-shell.at-light .at-canvas-wrap {
  background: radial-gradient(circle at 18% 50%, rgba(124, 58, 237, 0.09) 0%, rgba(248, 250, 252, 0.9) 48%, #FFFFFF 82%);
}
.at-shell.at-light .at-hint {
  color: #52586A;
  background: rgba(255, 255, 255, 0.92);
  border-color: #E2E5EE;
}
.at-shell.at-light .at-inspector {
  background: linear-gradient(180deg, #F8F9FC 0%, #FFFFFF 100%);
  border-left-color: #E2E5EE;
  border-top-color: #E2E5EE;
}
.at-shell.at-light .ins-kicker { color: #6D28D9; }
.at-shell.at-light .ins-title { color: #0F1117; }
.at-shell.at-light .ins-sub { color: #52586A; }
.at-shell.at-light .ins-eq-card { background: #FFFFFF; border-color: #E2E5EE; }
.at-shell.at-light .ins-eq-lbl { color: #52586A; }
.at-shell.at-light .ins-eq-tag {
  color: #C2410C;
  border-color: rgba(194, 65, 12, 0.35);
  background: rgba(234, 88, 12, 0.08);
}
.at-shell.at-light .ins-eq-pct { color: #0F1117; }
.at-shell.at-light .eq-dot { background: #E2E5EE; }
.at-shell.at-light .eq-dot.on { background: #7C3AED; }
.at-shell.at-light .eq-dot.peak { background: #EA580C; }
.at-shell.at-light .ins-tile { background: #FFFFFF; border-color: #E2E5EE; }
.at-shell.at-light .ins-tk { color: #52586A; }
.at-shell.at-light .ins-tv { color: #0F1117; }
.at-shell.at-light .ins-tv.accent { color: #6D28D9; }
.at-shell.at-light .ins-tv.peach { color: #C2410C; }
.at-shell.at-light .ins-note-box { background: #F6F3FF; border-color: #DDD6FE; }
.at-shell.at-light .ins-nk { color: #047857; }
.at-shell.at-light .ins-nt { color: #1F2430; }
.at-shell.at-light .ins-foot { border-top-color: #E2E5EE; color: #52586A; }
"""

_TREE_JS = r"""
const SVG_NS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, text = null) {
  const n = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    n.setAttribute(k, String(v));
  }
  if (text !== null) n.textContent = text;
  return n;
}

const stateStore = new WeakMap();

export default function (component) {
  const { data, parentElement } = component;
  if (!data || !data.stages) return;

  const shell = parentElement.querySelector(".at-shell");
  const svg = parentElement.querySelector("#atSvg");
  const wrap = parentElement.querySelector("#atCanvasWrap");
  const btnIn = parentElement.querySelector("#btnZoomIn");
  const btnOut = parentElement.querySelector("#btnZoomOut");
  const btnReset = parentElement.querySelector("#btnZoomReset");
  const btnFocus = parentElement.querySelector("#btnShowFlow");
  const btnAll = parentElement.querySelector("#btnShowTree");
  if (!svg || !wrap) return;

  const isLight = data.theme === "light";
  if (shell) shell.classList.toggle("at-light", isLight);

  // Hydrate header
  parentElement.querySelector("#atCode").textContent = data.code;
  parentElement.querySelector("#atName").textContent = data.model;
  parentElement.querySelector("#atBands").textContent = data.band_mode;
  parentElement.querySelector("#insPretrain").textContent = "PRETRAIN: " + data.pretrain;
  parentElement.querySelector("#insSchedule").textContent = "TRAIN: " + data.schedule;

  let st = stateStore.get(parentElement);
  if (!st || st.expKey !== data.exp_key) {
    const defStage = data.stages[2] || data.stages[1] || data.stages[0];
    const defNode = defStage.nodes[0];
    st = {
      expKey: data.exp_key,
      activeStageId: defStage.id,
      activeNodeId: defNode ? defNode.id : null,
      viewMode: "flow",
      zoom: 1.0,
      tx: 0,
      ty: 0,
      dragging: false,
      sx: 0,
      sy: 0,
    };
    stateStore.set(parentElement, st);
  }

  const renderEq = (pct) => {
    const host = parentElement.querySelector("#insEqBars");
    host.textContent = "";
    const cols = 14;
    const maxDots = 7;
    const activeLevel = Math.max(1, Math.round((pct / 100) * maxDots));
    for (let c = 0; c < cols; c++) {
      const colEl = document.createElement("div");
      colEl.className = "eq-col";
      const wave = Math.max(1, Math.round(activeLevel * (0.45 + 0.55 * Math.sin(((c + 1) / (cols + 1)) * Math.PI))));
      for (let d = 0; d < maxDots; d++) {
        const dot = document.createElement("span");
        if (d < wave) {
          dot.className = d >= maxDots - 2 ? "eq-dot peak" : "eq-dot on";
        } else {
          dot.className = "eq-dot";
        }
        colEl.appendChild(dot);
      }
      host.appendChild(colEl);
    }
  };

  const updateInspector = () => {
    const stage = data.stages.find((s) => s.id === st.activeStageId) || data.stages[0];
    const node = stage.nodes.find((n) => n.id === st.activeNodeId) || stage.nodes[0];
    parentElement.querySelector("#insRole").textContent = `${stage.role.toUpperCase()} STAGE · ${stage.title.toUpperCase()}`;
    parentElement.querySelector("#insTitle").textContent = node ? node.name : stage.title;
    parentElement.querySelector("#insModule").textContent = node ? node.module : data.model;
    parentElement.querySelector("#insParamsTag").textContent = node ? `${node.params} params` : `${data.params_m} total`;
    const share = node ? Number(node.share || 15) : 50;
    parentElement.querySelector("#insShareVal").textContent = `${share}%`;
    renderEq(share);
    parentElement.querySelector("#insInShape").textContent = node ? node.in_shape : "(B, C, 128, 128)";
    parentElement.querySelector("#insOutShape").textContent = node ? node.out_shape : "(B, 1, 128, 128)";
    parentElement.querySelector("#insAct").textContent = node ? node.act : data.loss;
    parentElement.querySelector("#insModelF1").textContent = `${data.mean_f1} (+/-${data.std_f1})`;
    parentElement.querySelector("#insNote").textContent = node ? `${node.note}  ${stage.summary}` : stage.summary;
  };

  const renderGraph = () => {
    svg.textContent = "";
    const defs = el("defs");

    // Soft violet orb gradient (focal glow accent #2)
    const orbGrad = el("radialGradient", { id: "atOrbGrad", cx: "36%", cy: "32%", r: "68%" });
    orbGrad.appendChild(el("stop", { offset: "0%", "stop-color": "#E9D5FF" }));
    orbGrad.appendChild(el("stop", { offset: "45%", "stop-color": "#8B5CF6" }));
    orbGrad.appendChild(el("stop", { offset: "100%", "stop-color": "#3B0764" }));
    defs.appendChild(orbGrad);

    const haloGrad = el("radialGradient", { id: "atHaloGrad", cx: "50%", cy: "50%", r: "50%" });
    haloGrad.appendChild(el("stop", { offset: "0%", "stop-color": "#8B5CF6", "stop-opacity": "0.38" }));
    haloGrad.appendChild(el("stop", { offset: "65%", "stop-color": "#6D28D9", "stop-opacity": "0.08" }));
    haloGrad.appendChild(el("stop", { offset: "100%", "stop-color": "#07090D", "stop-opacity": "0" }));
    defs.appendChild(haloGrad);

    const activeCurve = el("linearGradient", { id: "atActiveCurve", x1: "0%", y1: "0%", x2: "100%", y2: "0%" });
    activeCurve.appendChild(el("stop", { offset: "0%", "stop-color": "#FF8A65" }));
    activeCurve.appendChild(el("stop", { offset: "100%", "stop-color": "#A78BFA" }));
    defs.appendChild(activeCurve);

    const arrowCol = isLight ? "#6D28D9" : "#A78BFA";
    const arrowSkip = isLight ? "#EA580C" : "#FF8A65";
    const arrowDim = isLight ? "#94A3B8" : "#4B5563";
    const mkArrow = (id, color) => {
      const m = el("marker", { id, viewBox: "0 0 10 10", refX: "8.5", refY: "5", markerWidth: "6", markerHeight: "6", orient: "auto-start-reverse" });
      m.appendChild(el("path", { d: "M 0 1.5 L 9 5 L 0 8.5 z", fill: color }));
      defs.appendChild(m);
    };
    mkArrow("atArrFwd", arrowCol);
    mkArrow("atArrSkip", arrowSkip);
    mkArrow("atArrDim", arrowDim);
    mkArrow("atArrIn", isLight ? "#0284C7" : "#38BDF8");
    mkArrow("atArrOut", isLight ? "#047857" : "#34D399");

    svg.appendChild(defs);

    const rootG = el("g", { transform: `translate(${st.tx}, ${st.ty}) scale(${st.zoom})` });
    svg.appendChild(rootG);

    const stages = data.stages;
    const nStages = stages.length;

    if (st.viewMode === "flow") {
      // ==================== TRUE LEFT-TO-RIGHT SEQUENTIAL U-PYRAMID / ALL-MLP FLOW ====================
      const parseRes = (shp) => {
        const m = String(shp || "").match(/,\s*(\d+),\s*(\d+)\)/);
        return m ? parseInt(m[1], 10) : null;
      };
      const parseCh = (shp, fallback) => {
        const m = String(shp || "").match(/\(B,\s*(\d+),/);
        return m ? m[1] : fallback;
      };
      const shortNodeName = (nd, stage) => {
        const id = nd.id || "";
        const map = {
          in_raw: "Input",
          patch_embed1: "Patch Stem",
          s2_conv1: "S2 conv1",
          enc1: "enc1", enc2: "enc2", enc3: "enc3", enc4: "enc4",
          bn_conv: "Bottleneck", bn_res: "Bottleneck",
          dec4: "dec4", dec3: "dec3", dec2: "dec2", dec1: "dec1",
          out_conv: "Output", seg_head: "SegHead",
          mit_s1: "Stage 1", mit_s2: "Stage 2", mit_s3: "Stage 3", mit_s4: "Stage 4",
          mlp_proj: "4x All-MLP", mlp_fuse: "Fuse 1x1",
          r_l1: "layer1 (c2)", r_l2: "layer2 (c3)", r_l3: "layer3 (c4)", r_l4: "layer4 (c5)",
          t_d1: "dec1", t_d2: "dec2", t_d3: "dec3", t_d4: "dec4", t_d5: "final_up", t_up: "final_up",
        };
        if (map[id]) return map[id];
        const raw = String(nd.name || stage.role);
        return raw.length > 13 ? raw.slice(0, 12) + "…" : raw;
      };

      // Separate main sequential tensor blocks from auxiliary info/regularization chips
      const auxIds = new Set(["in_math", "bn_drop"]);
      const seqItems = [];
      const auxItems = [];
      stages.forEach((s, si) => {
        s.nodes.forEach((nd, ni) => {
          const res = parseRes(nd.out_shape);
          if (auxIds.has(nd.id)) {
            auxItems.push({ stage: s, node: nd, parentId: nd.id === "in_math" ? "in_raw" : "bn_conv" });
          } else {
            seqItems.push({ stage: s, node: nd, si, ni, res: res || 128 });
          }
        });
      });

      // Dynamic spatial resolution tiers (highest resolution at top, deepest bottleneck at bottom)
      const uniqueRes = Array.from(new Set(seqItems.map((it) => it.res))).sort((a, b) => b - a);
      const yMin = 92;
      const yMax = 368;
      const resToY = {};
      uniqueRes.forEach((rVal, idx) => {
        resToY[rVal] = uniqueRes.length > 1 ? yMin + (idx / (uniqueRes.length - 1)) * (yMax - yMin) : (yMin + yMax) / 2;
      });

      // Top color-coded legend strip
      const legY = 25;
      const legTxtCol = isLight ? "#475569" : "#9CA0B8";
      rootG.appendChild(el("line", { x1: 58, y1: legY - 3, x2: 86, y2: legY - 3, stroke: arrowCol, "stroke-width": 2.0, "marker-end": "url(#atArrFwd)" }));
      rootG.appendChild(el("text", { x: 93, y: legY, fill: legTxtCol, "font-size": 10, "font-family": "JetBrains Mono, monospace" }, "Forward Pass (Left -> Right)"));
      rootG.appendChild(el("line", { x1: 318, y1: legY - 3, x2: 348, y2: legY - 3, stroke: arrowSkip, "stroke-width": 1.8, "stroke-dasharray": "5 3", "marker-end": "url(#atArrSkip)" }));
      rootG.appendChild(el("text", { x: 356, y: legY, fill: legTxtCol, "font-size": 10, "font-family": "JetBrains Mono, monospace" }, "Skip Connection (Same-Scale Fusion)"));
      rootG.appendChild(el("circle", { cx: 642, cy: legY - 3, r: 5, fill: isLight ? "#EA580C" : "#FF8A65" }));
      rootG.appendChild(el("text", { x: 653, y: legY, fill: legTxtCol, "font-size": 10, "font-family": "JetBrains Mono, monospace" }, "Selected Block (Click Any)"));

      // Subtle horizontal spatial-scale guide lines on background
      uniqueRes.forEach((rVal) => {
        const gy = resToY[rVal];
        rootG.appendChild(el("line", {
          x1: 52, y1: gy, x2: 842, y2: gy,
          stroke: isLight ? "#E2E8F0" : "#1A1E2E", "stroke-width": 1, "stroke-dasharray": "3 5",
        }));
        rootG.appendChild(el("text", {
          x: 44, y: gy + 3.5, "text-anchor": "end",
          fill: isLight ? "#64748B" : "#6A6F89", "font-size": 9.2, "font-family": "JetBrains Mono, monospace",
        }, `${rVal}²`));
      });

      // Compute strictly Left-to-Right X coordinates for every sequential block
      const xStart = 84;
      const xEnd = 796;
      const nSeq = seqItems.length;
      const stepX = nSeq > 1 ? (xEnd - xStart) / (nSeq - 1) : 0;
      const nodePos = {};

      seqItems.forEach((it, idx) => {
        const cx = xStart + idx * stepX;
        const cy = resToY[it.res];
        const isBottle = it.stage.id === "bottleneck";
        const r = isBottle ? 21 : 15.5;
        nodePos[it.node.id] = { x: cx, y: cy, r, stage: it.stage, node: it.node, res: it.res, idx };
      });

      // 1. Incoming cyan feature arrow (left) & outgoing emerald prediction arrow (right)
      if (nSeq > 0) {
        const firstP = nodePos[seqItems[0].node.id];
        rootG.appendChild(el("line", {
          x1: Math.max(48, firstP.x - 42), y1: firstP.y, x2: firstP.x - firstP.r - 5, y2: firstP.y,
          stroke: isLight ? "#0284C7" : "#38BDF8", "stroke-width": 2.2, "marker-end": "url(#atArrIn)",
        }));
        const lastP = nodePos[seqItems[nSeq - 1].node.id];
        rootG.appendChild(el("line", {
          x1: lastP.x + lastP.r + 3, y1: lastP.y, x2: Math.min(848, lastP.x + 48), y2: lastP.y,
          stroke: isLight ? "#047857" : "#34D399", "stroke-width": 2.2, "marker-end": "url(#atArrOut)",
        }));
      }

      // 2. Skip connections (strictly horizontal same-resolution concat for U-Net/ResU-Net/SSL4EO; multi-scale fan-in for SegFormer All-MLP)
      const isSegformer = Boolean(nodePos["mlp_proj"]);
      if (isSegformer) {
        const targetP = nodePos["mlp_proj"];
        ["mit_s1", "mit_s2", "mit_s3"].forEach((sid, idx) => {
          const srcP = nodePos[sid];
          if (!srcP || !targetP) return;
          const isHi = srcP.node.id === st.activeNodeId || targetP.node.id === st.activeNodeId;
          const midX = (srcP.x + targetP.x) / 2;
          const ctrlY = idx === 0 ? srcP.y - 34 : Math.min(srcP.y, targetP.y) + (idx - 1) * 14;
          const d = `M ${srcP.x + srcP.r + 2} ${srcP.y - 4} Q ${midX} ${ctrlY}, ${targetP.x - targetP.r - 6} ${targetP.y + (idx - 1) * 6}`;
          rootG.appendChild(el("path", {
            d, fill: "none",
            stroke: isHi ? arrowSkip : (isLight ? "#D97706" : "#FF8A65"),
            "stroke-width": isHi ? 2.2 : 1.45,
            "stroke-dasharray": "5 4",
            opacity: isHi ? 0.98 : 0.72,
            "marker-end": "url(#atArrSkip)",
          }));
        });
        const s1P = nodePos["mit_s1"];
        if (s1P && targetP) {
          rootG.appendChild(el("text", {
            x: (s1P.x + targetP.x) / 2, y: s1P.y - 24, "text-anchor": "middle",
            fill: isLight ? "#C2410C" : "#FF8A65", "font-size": 9.2, "font-weight": 600, "font-family": "JetBrains Mono, monospace",
          }, "ALL-MLP MULTI-SCALE FUSION (4 SCALES -> 32²)"));
        }
      } else {
        // Match each encoder (or S2 conv1) block to the decoder block with identical spatial resolution
        const decByRes = {};
        seqItems.forEach((it) => {
          if (it.stage.id === "decoder" && !decByRes[it.res]) {
            decByRes[it.res] = nodePos[it.node.id];
          }
        });
        const encCandidates = seqItems.filter((it) => it.stage.id === "encoder" || it.node.id === "s2_conv1");
        encCandidates.forEach((it) => {
          const srcP = nodePos[it.node.id];
          const dstP = decByRes[it.res];
          if (!srcP || !dstP || dstP.idx <= srcP.idx + 1) return;
          const isHi = srcP.node.id === st.activeNodeId || dstP.node.id === st.activeNodeId;
          rootG.appendChild(el("line", {
            x1: srcP.x + srcP.r + 3, y1: srcP.y, x2: dstP.x - dstP.r - 6, y2: dstP.y,
            stroke: isHi ? arrowSkip : (isLight ? "#D97706" : "#FF8A65"),
            "stroke-width": isHi ? 2.2 : 1.4,
            "stroke-dasharray": "5 4",
            opacity: isHi ? 0.98 : 0.7,
            "marker-end": "url(#atArrSkip)",
          }));
          const midX = (srcP.x + dstP.x) / 2;
          rootG.appendChild(el("rect", {
            x: midX - 28, y: srcP.y - 8, width: 56, height: 15, rx: 4,
            fill: isLight ? "#FFF7ED" : "#18131B",
            stroke: isLight ? "#FDBA74" : "#5C3629", "stroke-width": 0.8,
          }));
          rootG.appendChild(el("text", {
            x: midX, y: srcP.y + 3, "text-anchor": "middle",
            fill: isLight ? "#C2410C" : "#FFAB91", "font-size": 8.4, "font-weight": 600, "font-family": "JetBrains Mono, monospace",
          }, `skip ${it.res}²`));
        });
      }

      // 3. Sequential solid Forward Pass arrows (col k -> col k+1)
      for (let k = 0; k < nSeq - 1; k++) {
        const a = nodePos[seqItems[k].node.id];
        const b = nodePos[seqItems[k + 1].node.id];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.hypot(dx, dy) || 1;
        const ux = dx / dist;
        const uy = dy / dist;
        const isHi = a.node.id === st.activeNodeId || b.node.id === st.activeNodeId;
        rootG.appendChild(el("line", {
          x1: (a.x + ux * (a.r + 2)).toFixed(1),
          y1: (a.y + uy * (a.r + 2)).toFixed(1),
          x2: (b.x - ux * (b.r + 6)).toFixed(1),
          y2: (b.y - uy * (b.r + 6)).toFixed(1),
          stroke: isHi ? arrowSkip : arrowCol,
          "stroke-width": isHi ? 2.4 : 1.85,
          opacity: isHi ? 0.98 : 0.88,
          "marker-end": isHi ? "url(#atArrSkip)" : "url(#atArrFwd)",
        }));
      }

      // 4. Render Interactive Sequential Layer Nodes (glowing circle + channel depth + clean non-overlapping label)
      seqItems.forEach((it) => {
        const p = nodePos[it.node.id];
        const isSel = p.node.id === st.activeNodeId;
        const isBottle = p.stage.id === "bottleneck";
        const g = el("g", { class: "leaf-node-g", tabindex: "0", role: "button", "aria-label": `${p.node.name}, output ${p.node.out_shape}` });

        if (isBottle) {
          g.appendChild(el("circle", { cx: p.x, cy: p.y, r: 46, fill: "url(#atHaloGrad)" }));
          g.appendChild(el("circle", { cx: p.x, cy: p.y, r: 30, fill: "none", stroke: isLight ? "#CBD5E1" : "#2D2A45", "stroke-width": 1, "stroke-dasharray": "2 4" }));
        }
        if (isSel) {
          g.appendChild(el("circle", {
            cx: p.x, cy: p.y, r: p.r + 5.5, fill: "none",
            stroke: isLight ? "#EA580C" : "#FF8A65", "stroke-width": 2.0, opacity: 0.92,
          }));
        }

        g.appendChild(el("circle", {
          cx: p.x, cy: p.y, r: p.r,
          fill: isSel
            ? (isLight ? "#EA580C" : "#FF8A65")
            : (isBottle ? "url(#atOrbGrad)" : (isLight ? "#FFFFFF" : "#141826")),
          stroke: isSel ? (isLight ? "#9A3412" : "#FED7AA") : p.stage.color,
          "stroke-width": isSel ? 2.2 : (isBottle ? 1.8 : 1.75),
        }));

        const chTxt = parseCh(p.node.out_shape, p.stage.role.slice(0, 2));
        g.appendChild(el("text", {
          x: p.x, y: p.y + 3.5, "text-anchor": "middle",
          fill: isSel || isBottle ? "#FFFFFF" : (isLight ? "#0F1117" : "#F5F5F7"),
          "font-size": chTxt.length >= 4 ? 8.5 : (isBottle ? 10.5 : 9.5),
          "font-weight": 700, "font-family": "JetBrains Mono, monospace",
        }, chTxt));

        const lbl = shortNodeName(p.node, p.stage);
        const lblY = p.y + p.r + 13;
        const pillW = Math.max(44, Math.min(72, lbl.length * 6.0 + 10));
        g.appendChild(el("rect", {
          x: p.x - pillW / 2, y: lblY - 9, width: pillW, height: 22, rx: 4,
          fill: isLight ? "rgba(255,255,255,0.88)" : "rgba(7,9,13,0.84)",
        }));
        g.appendChild(el("text", {
          x: p.x, y: lblY, "text-anchor": "middle",
          fill: isSel ? (isLight ? "#C2410C" : "#FFAB91") : (isLight ? "#0F1117" : "#E8EAF2"),
          "font-size": 9.3, "font-weight": isSel ? 700 : 600, "font-family": "Inter, sans-serif",
        }, lbl));
        g.appendChild(el("text", {
          x: p.x, y: lblY + 10.5, "text-anchor": "middle",
          fill: isLight ? "#6D28D9" : "#A78BFA", "font-size": 8.0, "font-family": "JetBrains Mono, monospace",
        }, `${p.res}x${p.res}`));

        const pickNode = () => {
          st.activeStageId = p.stage.id;
          st.activeNodeId = p.node.id;
          renderGraph();
          updateInspector();
        };
        g.addEventListener("click", pickNode);
        g.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pickNode(); }
        });
        rootG.appendChild(g);
      });

      // 5. Render clickable auxiliary sub-chips (e.g. Dropout2d under E1 Bottleneck, Channel Math under ResU-Net Input)
      auxItems.forEach((ax) => {
        const parentP = nodePos[ax.parentId];
        if (!parentP) return;
        const cx = parentP.x;
        const cy = ax.node.id === "bn_drop" ? parentP.y + 62 : parentP.y + 66;
        const isSel = ax.node.id === st.activeNodeId;
        const label = ax.node.id === "bn_drop" ? "Dropout2d(0.1)" : "320p/ch Math";
        const w = 86;
        rootG.appendChild(el("line", {
          x1: cx, y1: parentP.y + parentP.r + 25, x2: cx, y2: cy - 10,
          stroke: isLight ? "#CBD5E1" : "#30364D", "stroke-width": 1, "stroke-dasharray": "2 2",
        }));
        const g = el("g", { class: "leaf-node-g", tabindex: "0", role: "button", "aria-label": ax.node.name });
        g.appendChild(el("rect", {
          x: cx - w / 2, y: cy - 10, width: w, height: 20, rx: 6,
          fill: isSel ? (isLight ? "#EA580C" : "#FF8A65") : (isLight ? "#F8FAFC" : "#141826"),
          stroke: isSel ? (isLight ? "#9A3412" : "#FED7AA") : ax.stage.color,
          "stroke-width": isSel ? 1.8 : 1.1,
        }));
        g.appendChild(el("text", {
          x: cx, y: cy + 3, "text-anchor": "middle",
          fill: isSel ? "#FFFFFF" : (isLight ? "#334155" : "#C9CDE0"),
          "font-size": 8.6, "font-weight": 600, "font-family": "JetBrains Mono, monospace",
        }, label));
        const pickAux = () => {
          st.activeStageId = ax.stage.id;
          st.activeNodeId = ax.node.id;
          renderGraph();
          updateInspector();
        };
        g.addEventListener("click", pickAux);
        g.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pickAux(); }
        });
        rootG.appendChild(g);
      });

      // 6. Dynamic bottom architectural brackets per stage (Input | Encoder | Bottleneck | Decoder | Output)
      const brCol = isLight ? "#CBD5E1" : "#2D3248";
      const brTxt = isLight ? "#334155" : "#A2A6BC";
      const by = 456;
      stages.forEach((s) => {
        const pts = seqItems.filter((it) => it.stage.id === s.id).map((it) => nodePos[it.node.id]);
        if (!pts.length) return;
        const x1 = Math.min(...pts.map((p) => p.x)) - 22;
        const x2 = Math.max(...pts.map((p) => p.x)) + 22;
        const mx = (x1 + x2) / 2;
        rootG.appendChild(el("path", {
          d: `M ${x1} ${by - 6} L ${x1} ${by} L ${x2} ${by} L ${x2} ${by - 6}`,
          fill: "none", stroke: s.id === st.activeStageId ? s.color : brCol,
          "stroke-width": s.id === st.activeStageId ? 1.6 : 1.15,
        }));
        rootG.appendChild(el("text", {
          x: mx, y: by + 15, "text-anchor": "middle",
          fill: s.id === st.activeStageId ? s.color : brTxt,
          "font-size": 9.8, "font-weight": 700, "font-family": "Inter, sans-serif",
        }, s.role));
        rootG.appendChild(el("text", {
          x: mx, y: by + 27, "text-anchor": "middle",
          fill: isLight ? "#64748B" : "#70758E", "font-size": 8.3, "font-family": "JetBrains Mono, monospace",
        }, s.count));
      });

      btnReset.textContent = `${Math.round(st.zoom * 100)}%`;
      btnFocus.classList.toggle("active", true);
      btnAll.classList.toggle("active", false);
      return;
    }

    // ==================== SECONDARY VIEW: MODULE HIERARCHY STAGE TREE ====================
    const orbX = 112;
    const orbY = 260;
    const stageX = 248;
    const stageW = 166;
    const stageH = 58;
    const startY = 72;
    const stepY = nStages > 1 ? 376 / (nStages - 1) : 0;

    rootG.appendChild(el("circle", { cx: orbX, cy: orbY, r: 92, fill: "url(#atHaloGrad)" }));
    rootG.appendChild(el("circle", { cx: orbX, cy: orbY, r: 66, fill: "none", stroke: isLight ? "#CBD5E1" : "#28263F", "stroke-width": 1, "stroke-dasharray": "2 4" }));
    for (let a = 0; a < 36; a++) {
      const ang = (a / 36) * Math.PI * 2;
      const r1 = 36;
      const r2 = a % 3 === 0 ? 45 : 41;
      rootG.appendChild(el("line", {
        x1: (orbX + Math.cos(ang) * r1).toFixed(1),
        y1: (orbY + Math.sin(ang) * r1).toFixed(1),
        x2: (orbX + Math.cos(ang) * r2).toFixed(1),
        y2: (orbY + Math.sin(ang) * r2).toFixed(1),
        stroke: a % 6 === 0 ? (isLight ? "#EA580C" : "#FF8A65") : (isLight ? "#7C3AED" : "#6D5CAE"),
        "stroke-width": a % 3 === 0 ? 1.3 : 0.8,
        opacity: isLight ? 0.82 : 0.72,
      }));
    }
    rootG.appendChild(el("circle", { cx: orbX, cy: orbY, r: 28, fill: "url(#atOrbGrad)", stroke: isLight ? "#6D28D9" : "#C4B5FD", "stroke-width": 1.2 }));
    rootG.appendChild(el("text", { x: orbX, y: orbY - 58, "text-anchor": "middle", fill: isLight ? "#0F1117" : "#F5F5F7", "font-size": 12.5, "font-weight": 700, "font-family": "Space Grotesk, sans-serif" }, `${data.code} Core`));
    rootG.appendChild(el("text", { x: orbX, y: orbY + 62, "text-anchor": "middle", fill: isLight ? "#6D28D9" : "#A78BFA", "font-size": 10.5, "font-family": "JetBrains Mono, monospace" }, data.params_m));
    rootG.appendChild(el("text", { x: orbX, y: orbY + 78, "text-anchor": "middle", fill: isLight ? "#52586A" : "#9696A8", "font-size": 9.5, "font-family": "JetBrains Mono, monospace" }, `${data.latency} · t*=${data.threshold}`));

    const visibleLeaves = [];
    const activeSi = Math.max(0, stages.findIndex((s) => s.id === st.activeStageId));
    const activeS = stages[activeSi];
    activeS.nodes.forEach((n) => visibleLeaves.push({ stage: activeS, stageIdx: activeSi, node: n }));

    stages.forEach((s, si) => {
      const sy = startY + si * stepY;
      const active = s.id === st.activeStageId;
      const d = `M ${orbX + 28} ${orbY} C ${orbX + 86} ${orbY}, ${stageX - 58} ${sy}, ${stageX} ${sy}`;
      rootG.appendChild(el("path", {
        d, fill: "none",
        stroke: active ? "url(#atActiveCurve)" : (isLight ? "#CBD5E1" : "#2B3042"),
        "stroke-width": active ? 2.1 : 1.25,
        opacity: active ? 0.98 : (isLight ? 0.85 : 0.7),
      }));
    });

    const leafX = 528;
    const leafW = 266;
    const nLeaves = visibleLeaves.length;
    const leafSpan = Math.min(440, Math.max(110, (nLeaves - 1) * 82));
    const leafStartY = 260 - leafSpan / 2;
    const leafStep = nLeaves > 1 ? leafSpan / (nLeaves - 1) : 0;

    visibleLeaves.forEach((item, li) => {
      const sy = startY + item.stageIdx * stepY;
      const ly = nLeaves === 1 ? 260 : leafStartY + li * leafStep;
      const isSel = item.node.id === st.activeNodeId;
      const d = `M ${stageX + stageW} ${sy} C ${stageX + stageW + 56} ${sy}, ${leafX - 64} ${ly}, ${leafX} ${ly}`;
      rootG.appendChild(el("path", {
        d, fill: "none",
        stroke: isSel ? (isLight ? "#EA580C" : "#FF8A65") : (isLight ? "#7C3AED" : "#7C6FB0"),
        "stroke-width": isSel ? 2.1 : 1.2,
        opacity: isSel ? 0.98 : 0.8,
      }));
      rootG.appendChild(el("circle", { cx: leafX, cy: ly, r: isSel ? 4.2 : 2.8, fill: isSel ? (isLight ? "#EA580C" : "#FF8A65") : item.stage.color }));
    });

    stages.forEach((s, si) => {
      const sy = startY + si * stepY;
      const active = s.id === st.activeStageId;
      const g = el("g", { class: "stage-card-g", tabindex: "0", role: "button", "aria-label": `${s.title} stage, ${s.count}` });
      g.appendChild(el("rect", {
        x: stageX, y: sy - stageH / 2, width: stageW, height: stageH, rx: 10,
        fill: isLight ? (active ? "#F5F3FF" : "#FFFFFF") : (active ? "#1B192C" : "#11141E"),
        stroke: active ? (isLight ? "#EA580C" : "#FF8A65") : (isLight ? "#CBD5E1" : "#292E40"),
        "stroke-width": active ? 1.8 : 1.1,
      }));
      g.appendChild(el("circle", { cx: stageX + 16, cy: sy - 9, r: 4, fill: s.color }));
      g.appendChild(el("text", { x: stageX + 27, y: sy - 5, fill: isLight ? "#0F1117" : "#F5F5F7", "font-size": 12.5, "font-weight": 700, "font-family": "Space Grotesk, sans-serif" }, s.count));
      g.appendChild(el("text", { x: stageX + 14, y: sy + 15, fill: isLight ? (active ? "#0F1117" : "#52586A") : (active ? "#F5F5F7" : "#9FA2B4"), "font-size": 11.2, "font-family": "Inter, sans-serif" }, s.title));
      g.appendChild(el("text", { x: stageX + stageW - 12, y: sy - 5, "text-anchor": "end", fill: isLight ? "#646A7D" : "#8E91A6", "font-size": 9.5, "font-family": "JetBrains Mono, monospace" }, `${s.nodes.length} blk`));
      const pickStage = () => {
        st.activeStageId = s.id;
        st.activeNodeId = s.nodes[0] ? s.nodes[0].id : null;
        renderGraph();
        updateInspector();
      };
      g.addEventListener("click", pickStage);
      g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pickStage(); } });
      rootG.appendChild(g);
    });

    const boxH = 48;
    visibleLeaves.forEach((item, li) => {
      const ly = nLeaves === 1 ? 260 : leafStartY + li * leafStep;
      const isSel = item.node.id === st.activeNodeId;
      const g = el("g", { class: "leaf-node-g", tabindex: "0", role: "button", "aria-label": `${item.node.name}, output ${item.node.out_shape}` });
      g.appendChild(el("rect", {
        x: leafX + 9, y: ly - boxH / 2, width: leafW, height: boxH, rx: 8,
        fill: isLight ? (isSel ? "#F5F3FF" : "#FFFFFF") : (isSel ? "#1C182D" : "#10131C"),
        stroke: isSel ? (isLight ? "#EA580C" : "#FF8A65") : (isLight ? "#CBD5E1" : "#25293A"),
        "stroke-width": isSel ? 1.6 : 1.0,
      }));
      g.appendChild(el("text", { x: leafX + 20, y: ly - 5, fill: isLight ? "#0F1117" : (isSel ? "#FFFFFF" : "#E5E7F0"), "font-size": 11.5, "font-weight": 600, "font-family": "Inter, sans-serif" }, item.node.name));
      g.appendChild(el("text", { x: leafX + 20, y: ly + 13, fill: isLight ? "#6D28D9" : "#A78BFA", "font-size": 10, "font-family": "JetBrains Mono, monospace" }, item.node.out_shape));
      g.appendChild(el("text", { x: leafX + leafW - 2, y: ly + 13, "text-anchor": "end", fill: isLight ? "#52586A" : "#9696A8", "font-size": 9.5, "font-family": "JetBrains Mono, monospace" }, item.node.params));
      const pickNode = () => {
        st.activeStageId = item.stage.id;
        st.activeNodeId = item.node.id;
        renderGraph();
        updateInspector();
      };
      g.addEventListener("click", pickNode);
      g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pickNode(); } });
      rootG.appendChild(g);
    });

    btnReset.textContent = `${Math.round(st.zoom * 100)}%`;
    btnFocus.classList.toggle("active", false);
    btnAll.classList.toggle("active", true);
  };

  // Controls
  const onIn = () => { st.zoom = Math.min(1.6, +(st.zoom + 0.15).toFixed(2)); renderGraph(); };
  const onOut = () => { st.zoom = Math.max(0.65, +(st.zoom - 0.15).toFixed(2)); renderGraph(); };
  const onReset = () => { st.zoom = 1.0; st.tx = 0; st.ty = 0; renderGraph(); };
  const onFocus = () => { st.viewMode = "flow"; renderGraph(); };
  const onAll = () => { st.viewMode = "tree"; renderGraph(); };

  const onDown = (e) => {
    if (e.target.closest(".stage-card-g") || e.target.closest(".leaf-node-g")) return;
    st.dragging = true;
    st.sx = e.clientX - st.tx;
    st.sy = e.clientY - st.ty;
  };
  const onMove = (e) => {
    if (!st.dragging) return;
    st.tx = e.clientX - st.sx;
    st.ty = e.clientY - st.sy;
    renderGraph();
  };
  const onUp = () => { st.dragging = false; };
  const onKey = (e) => {
    if (e.key === "Escape") onReset();
    if (e.key === "+" || e.key === "=") onIn();
    if (e.key === "-") onOut();
  };

  btnIn.addEventListener("click", onIn);
  btnOut.addEventListener("click", onOut);
  btnReset.addEventListener("click", onReset);
  btnFocus.addEventListener("click", onFocus);
  btnAll.addEventListener("click", onAll);
  wrap.addEventListener("pointerdown", onDown);
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
  wrap.addEventListener("keydown", onKey);

  renderGraph();
  updateInspector();

  return () => {
    btnIn.removeEventListener("click", onIn);
    btnOut.removeEventListener("click", onOut);
    btnReset.removeEventListener("click", onReset);
    btnFocus.removeEventListener("click", onFocus);
    btnAll.removeEventListener("click", onAll);
    wrap.removeEventListener("pointerdown", onDown);
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
    wrap.removeEventListener("keydown", onKey);
  };
}
"""

_ARCH_TREE_COMPONENT = (
    st.components.v2.component(
        "landslide4sense_arch_tree",
        html=_TREE_HTML,
        css=_TREE_CSS,
        js=_TREE_JS,
    )
    if hasattr(st, "components") and hasattr(st.components, "v2")
    else None
)


def render_architecture_tree(exp_key: str, *, key_suffix: str = "main", show_table: bool = True) -> None:
    """Renders the interactive Curved Bezier Architecture Tree + collapsible layer table."""
    theme = get_theme()
    spec = build_arch_tree_spec(exp_key)
    spec["theme"] = theme
    if _ARCH_TREE_COMPONENT is not None:
        _ARCH_TREE_COMPONENT(
            key=f"arch_tree_{key_suffix}_{exp_key}_{theme}",
            data=spec,
        )
    else:
        st.info("Tampilan node-graph interaktif membutuhkan Streamlit >= 1.57. Gunakan tabel layer lengkap di bawah ini.")
    if show_table:
        with st.expander(f"Layer & Tensor Shape Table ({spec['code']}: {spec['exact_params']} params)", expanded=(_ARCH_TREE_COMPONENT is None)):
            df_layers = arch_tree_to_dataframe(spec)
            themed_dataframe(df_layers, width="stretch", hide_index=True)
