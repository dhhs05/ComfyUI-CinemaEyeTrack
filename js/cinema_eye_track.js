import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const STYLE_ID = "cet-ausboss-eyetrack-style";
const SCRUB_DEAD_ZONE = 3;

const CSS = `
/* ---------- Void Carbon & Smoked Crimson CinemaEyeTrack Node Cards ---------- */
.cet-root {
  box-sizing: border-box;
  width: 100%;
  border-top: 1px solid #42222b;
  padding: 6px 2px 4px 2px;
  display: flex;
  flex-direction: column;
  gap: 7px;
  font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  color: #e8dfe2;
  user-select: none;
  -webkit-user-select: none;
}
.cet-card {
  background: #0b0a0c;
  border: 1px solid #291c20;
  border-radius: 8px;
  padding: 8px 9px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.cet-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}
.cet-label {
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #948389;
}
.cet-badge {
  font-size: 10px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  padding: 1.5px 7px;
  border-radius: 999px;
  background: #261419;
  color: #d97b8b;
  border: 1px solid #42222b;
  white-space: nowrap;
}
.cet-badge.warn {
  background: #3d2c10;
  color: #fde047;
  border-color: #eab308;
}
.cet-badge.fail {
  background: #45151d;
  color: #fca5a5;
  border-color: #f87171;
}
.cet-pills {
  display: flex;
  gap: 4px;
  width: 100%;
}
.cet-pill {
  flex: 1;
  border: 1px solid #291c20;
  background: #100f11;
  color: #948389;
  font-size: 10.5px;
  font-weight: 600;
  padding: 5px 5px;
  border-radius: 6px;
  cursor: pointer;
  text-align: center;
  white-space: nowrap;
  transition: all 0.12s;
  overflow: hidden;
  text-overflow: ellipsis;
}
.cet-pill:hover {
  border-color: #42222b;
  color: #e8dfe2;
}
.cet-pill.active {
  background: rgba(184, 83, 100, 0.20);
  border-color: #b85364;
  color: #faf4f5;
  box-shadow: inset 0 0 0 1px rgba(184, 83, 100, 0.25);
}
.cet-pill.nc-active {
  background: #422a10;
  border-color: #f59e0b;
  color: #fef3c7;
}
.cet-grid2 {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 5px;
}
.cet-grid3 {
  display: grid;
  grid-template-columns: 1fr 1fr 1fr;
  gap: 5px;
}
.cet-chip {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  border: 1px solid #291c20;
  background: #070608;
  color: #827278;
  font-size: 10.5px;
  font-weight: 600;
  padding: 4px 7px;
  border-radius: 999px;
  cursor: pointer;
  white-space: nowrap;
  transition: all 0.12s;
}
.cet-chip .dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #362229;
}
.cet-chip.on {
  background: rgba(184, 83, 100, 0.20);
  border-color: #b85364;
  color: #faf4f5;
}
.cet-chip.on .dot {
  background: #d97b8b;
  box-shadow: 0 0 6px #d97b8b;
}
.cet-scrub {
  position: relative;
  height: 23px;
  border-radius: 6px;
  background: #070608;
  border: 1px solid #291c20;
  cursor: ew-resize;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 7px;
  transition: border-color 0.12s;
}
.cet-scrub:hover { border-color: #42222b; }
.cet-scrub.editing { cursor: text; border-color: #b85364; }
.cet-scrub-fill {
  position: absolute;
  left: 0; top: 0; bottom: 0;
  background: linear-gradient(90deg, #261419 0%, #42222b 100%);
  pointer-events: none;
}
.cet-scrub-edge {
  position: absolute;
  top: 2px; bottom: 2px; width: 2px;
  background: #d97b8b;
  border-radius: 2px;
  pointer-events: none;
}
.cet-scrub-txt {
  position: relative; z-index: 1;
  font-size: 10.5px; font-weight: 600;
  color: #e8dfe2; pointer-events: none;
}
.cet-scrub-num {
  position: relative; z-index: 1;
  font-size: 10.5px; font-weight: 700;
  font-variant-numeric: tabular-nums;
  color: #ffffff; cursor: text;
  padding: 1px 4px; border-radius: 4px;
}
.cet-num-input {
  position: relative; z-index: 2; width: 58px;
  background: #070608; color: #d97b8b;
  border: 1px solid #b85364; border-radius: 4px;
  font-size: 10.5px; font-weight: 700; padding: 1px 4px;
  outline: none; text-align: right;
  font-variant-numeric: tabular-nums;
  user-select: text; -webkit-user-select: text;
}
.cet-drawer-head {
  display: flex; align-items: center; justify-content: space-between;
  gap: 8px; padding: 5px 8px;
  background: #0b0a0c; border: 1px solid #291c20; border-radius: 7px;
  cursor: pointer; color: #d97b8b;
  font-size: 10px; font-weight: 700;
  letter-spacing: 0.06em; text-transform: uppercase;
}
.cet-drawer-head:hover { border-color: #b85364; }
.cet-drawer-body {
  display: flex; flex-direction: column; gap: 6px; padding-top: 4px;
}
.cet-drawer-body.hidden { display: none; }
.cet-btn {
  height: 27px; padding: 0 10px;
  background: #100f11; color: #e8dfe2;
  border: 1px solid #291c20; border-radius: 6px;
  font-size: 11px; font-weight: 600;
  cursor: pointer; white-space: nowrap; transition: all 0.12s;
}
.cet-btn:hover { border-color: #b85364; color: #ffffff; background: #291c20; }
.cet-btn.primary {
  background: #261419; border-color: #b85364; color: #faf4f5; font-weight: 700;
}
.cet-btn.primary:hover { background: #381c24; }
.cet-btn.danger { background: #36151c; border-color: #f87171; color: #fecaca; }
.cet-btn.danger:hover { background: #4c1b24; }
.cet-banner {
  background: #261419; border: 1px solid #42222b; border-radius: 6px;
  padding: 4px 6px 4px 8px; font-size: 10.5px; color: #d97b8b;
  display: flex; align-items: center; justify-content: space-between; gap: 6px;
}
.cet-banner-txt {
  min-width: 0; overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap; font-weight: 600; font-variant-numeric: tabular-nums;
}
.cet-refresh-btn {
  flex-shrink: 0; height: 21px; padding: 0 7px; border-radius: 5px;
  border: 1px solid #b85364; background: #261419; color: #faf4f5;
  font-size: 10px; font-weight: 700; cursor: pointer;
}
.cet-refresh-btn:hover { background: #381c24; }
.cet-preview-box {
  position: relative; width: 100%; height: 158px;
  background: #070608; border: 1px solid #291c20; border-radius: 7px;
  overflow: hidden; display: flex; align-items: center; justify-content: center;
  cursor: pointer;
}
.cet-preview-box:hover { border-color: #b85364; }
.cet-preview-box canvas { max-width: 100%; max-height: 100%; display: block; }
.cet-preview-hint {
  position: absolute; bottom: 5px; right: 6px;
  background: rgba(11, 10, 12, 0.82); border: 1px solid rgba(184, 83, 100, 0.4);
  color: #e5a3af; font-size: 9.5px; font-weight: 600;
  padding: 2px 6px; border-radius: 4px; pointer-events: none;
}
.cet-hero-row {
  display: flex; align-items: center; gap: 8px;
}
.cet-svg-radar {
  width: 68px; height: 54px; flex-shrink: 0;
  background: #070608; border: 1px solid #291c20; border-radius: 6px;
  display: flex; align-items: center; justify-content: center;
}
.cet-gazepad {
  position: relative; width: 76px; height: 64px; flex-shrink: 0;
  background: radial-gradient(circle at center, #261419 0%, #070608 75%);
  border: 1px solid #291c20; border-radius: 7px; cursor: crosshair;
  overflow: hidden;
}
.cet-gazepad:hover { border-color: #b85364; }
.cet-gazepad-axis-h {
  position: absolute; left: 4px; right: 4px; top: 50%; height: 1px;
  background: rgba(184, 83, 100, 0.22); pointer-events: none;
}
.cet-gazepad-axis-v {
  position: absolute; top: 4px; bottom: 4px; left: 50%; width: 1px;
  background: rgba(184, 83, 100, 0.22); pointer-events: none;
}
.cet-gazepad-dot {
  position: absolute; width: 10px; height: 10px; border-radius: 50%;
  background: #b85364; border: 2px solid #ffffff;
  box-shadow: 0 0 8px rgba(184, 83, 100, 0.85);
  transform: translate(-50%, -50%); pointer-events: none;
}
.cet-dim { opacity: 0.42; pointer-events: none; }

/* ---------- Full-Screen Gaze Editor & Swap Critic Modal ---------- */
.cet-modal-bg {
  position: fixed; inset: 0; z-index: 99999;
  background: #070608; color: #e8dfe2;
  display: flex; flex-direction: column;
  font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  user-select: none; -webkit-user-select: none;
}
.cet-m-top {
  height: 46px; background: #100f11; border-bottom: 1px solid #42222b;
  padding: 0 12px; display: flex; align-items: center; justify-content: space-between;
  gap: 10px; flex-shrink: 0;
}
.cet-m-group { display: flex; align-items: center; gap: 6px; }
.cet-m-title { font-size: 13px; font-weight: 700; color: #d97b8b; letter-spacing: 0.02em; }
.cet-m-body {
  flex: 1; min-height: 0; display: flex; overflow: hidden;
}
.cet-m-stage {
  flex: 1; min-width: 0; position: relative;
  background: #070608; display: flex; align-items: center; justify-content: center;
  overflow: hidden; cursor: crosshair;
}
.cet-m-stage canvas {
  max-width: 100%; max-height: 100%; object-fit: contain; display: block;
}
.cet-m-hud {
  position: absolute; top: 10px; left: 12px;
  background: rgba(11, 10, 12, 0.86); border: 1px solid #291c20;
  border-radius: 6px; padding: 5px 9px; font-size: 11px; font-weight: 600;
  color: #e8dfe2; font-variant-numeric: tabular-nums; pointer-events: none;
}
.cet-m-side {
  width: 310px; flex-shrink: 0; background: #0b0a0c;
  border-left: 1px solid #291c20; padding: 10px;
  display: flex; flex-direction: column; gap: 8px; overflow-y: auto;
}
.cet-m-prompt {
  background: #070608; border: 1px solid #291c20; border-radius: 6px;
  padding: 6px 8px; font-size: 10.5px; line-height: 1.4; color: #b5a4aa;
  user-select: text; -webkit-user-select: text;
}
.cet-m-chips { display: flex; flex-wrap: wrap; gap: 4px; }
.cet-m-bad-chip {
  background: #3d151d; border: 1px solid #f87171; color: #fecaca;
  font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 4px;
  cursor: pointer; font-variant-numeric: tabular-nums;
}
.cet-m-bad-chip:hover { background: #5a1d28; }
.cet-m-timeline {
  height: 104px; flex-shrink: 0; background: #0b0a0c;
  border-top: 1px solid #291c20; padding: 6px 12px;
  display: flex; flex-direction: column; gap: 4px;
}
.cet-m-tl-canvas {
  width: 100%; flex: 1; background: #070608;
  border: 1px solid #291c20; border-radius: 6px; cursor: ew-resize;
}
`;

function ensureStyles() {
  if (document.getElementById(STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = STYLE_ID;
  style.textContent = CSS;
  document.head.appendChild(style);
}

function safeWidgets(node) {
  return Array.isArray(node?.widgets) ? node.widgets : [];
}

function findWidget(node, name) {
  return safeWidgets(node).find((item) => item && item.name === name) || null;
}

function getNodeBoundingSize(node, fallbackW = 385, fallbackH = 260) {
  try {
    if (typeof node?.getBounding === "function") {
      const b = node.getBounding();
      if (b && b.length >= 4 && Number.isFinite(b[2]) && b[2] > 0) {
        return [b[2], b[3]];
      }
    }
  } catch (_) {}
  const w = Number(node?.size?.[0]);
  const h = Number(node?.size?.[1]);
  return [
    Number.isFinite(w) && w > 0 ? w : fallbackW,
    Number.isFinite(h) && h > 0 ? h : fallbackH,
  ];
}

function removeAusBossWidget(node, widget) {
  if (!node || !widget) return;
  try {
    if (typeof node.removeWidget === "function") {
      node.removeWidget(widget);
    }
  } catch (_) {}
}

function mountAusBossDOMWidget(node, name, element, options = {}) {
  const existing = findWidget(node, name);
  if (existing) removeAusBossWidget(node, existing);
  const opts = { serialize: false, hideOnZoom: false, ...options };
  let domW = null;
  if (typeof node.addDOMWidget === "function") {
    domW = node.addDOMWidget(name, "custom", element, opts);
  } else if (typeof node.addCustomWidget === "function") {
    domW = node.addCustomWidget({
      name,
      type: "custom",
      element,
      serialize: false,
      options: opts,
      computeSize: (width) => [Math.max(360, width || 385), Number(opts.getMinHeight?.() || 240)],
      draw: () => {},
    });
  }
  if (domW) {
    domW.serialize = false;
    if (domW.options && typeof domW.options === "object") domW.options.serialize = false;
  }
  return domW;
}

function hideRealWidget(w) {
  if (!w) return;
  w._cetHidden = true;
  w.hidden = true;
  w.computeSize = () => [0, -4];
  w.draw = () => {};
  if (w.inputEl) w.inputEl.style.display = "none";
  if (w.element) w.element.style.display = "none";
  if (w.options && typeof w.options === "object") w.options.hidden = true;
}

function widgetTooltip(node, name, widget = null) {
  const own = widget?.options?.tooltip ?? widget?.tooltip;
  if (typeof own === "string" && own) return own;
  const inputs = node?.constructor?.nodeData?.input;
  const spec = inputs?.required?.[name] ?? inputs?.optional?.[name];
  const text = Array.isArray(spec) ? spec[1]?.tooltip : undefined;
  return typeof text === "string" ? text : "";
}

function setWidgetValue(node, widget, val, notifyGraph = true) {
  if (!widget) return;
  const prev = widget.value;
  if (node) node._cetInternalWidgetSet = true;
  try {
    let usedSetValue = false;
    if (typeof widget.setValue === "function") {
      try {
        widget.setValue(val, { e: null, node, canvas: app.canvas });
        usedSetValue = true;
      } catch (_) {
        try {
          widget.setValue(val);
          usedSetValue = true;
        } catch (_) {}
      }
    }
    if (!usedSetValue || widget.value !== val) {
      widget.value = val;
    }
    if (!usedSetValue && typeof widget.callback === "function") {
      try { widget.callback(val, app.canvas, node, [0, 0], null); } catch (_) {}
    }
    try { node?.onWidgetChanged?.(widget.name, val, prev, widget); } catch (_) {}
  } finally {
    if (node) node._cetInternalWidgetSet = false;
  }
  if (notifyGraph) {
    try { node?.graph?.change?.(); } catch (_) {}
    try { app.graph?.change?.(); } catch (_) {}
  }
  try { node?.setDirtyCanvas?.(true, true); } catch (_) {}
  try { app.graph?.setDirtyCanvas?.(true, true); } catch (_) {}
}

function bindSubgraphWidgetSync(node, onExternalSync) {
  if (!node || typeof onExternalSync !== "function") return;
  for (const w of safeWidgets(node)) {
    if (!w || w.name === "ausboss_eyetrack_panel" || w._cetN2SyncBound) continue;
    w._cetN2SyncBound = true;
    const origCb = w.callback;
    w.callback = function (...args) {
      const r = typeof origCb === "function" ? origCb.apply(this, args) : undefined;
      if (!node._cetInternalWidgetSet) {
        try { onExternalSync(); } catch (_) {}
      }
      return r;
    };
  }
}

function sanitizeWidgets(node, fallbacks) {
  const widgets = safeWidgets(node);
  if (!widgets.length) return;
  for (const [name, fallback] of Object.entries(fallbacks)) {
    const w = findWidget(node, name);
    if (!w) continue;
    const vals = typeof w.options?.values === "function" ? w.options.values(w) : w.options?.values;
    if (Array.isArray(vals)) {
      if (!vals.includes(w.value)) setWidgetValue(node, w, fallback, false);
    } else if (typeof fallback === "boolean") {
      if (typeof w.value !== "boolean") setWidgetValue(node, w, fallback, false);
    } else if (typeof fallback === "number") {
      if (w.value === "" || w.value === null || w.value === undefined || !Number.isFinite(Number(w.value))) {
        setWidgetValue(node, w, fallback, false);
      }
    } else if (w.value === null || w.value === undefined) {
      setWidgetValue(node, w, fallback, false);
    }
  }
}

function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}

function makeScrubSlider({
  label, min, max, hardMin = min, hardMax = max, step, isInt,
  formatVal, getVal, onChange, tooltip = "",
}) {
  const wrap = document.createElement("div");
  wrap.className = "cet-scrub";
  const rangeHint = `Drag to scrub (${min}–${max}, Shift = fine). Double-click to type an exact value.`;
  wrap.title = tooltip ? `${tooltip}\n\n${rangeHint}` : rangeHint;

  const fill = document.createElement("div");
  fill.className = "cet-scrub-fill";
  const edge = document.createElement("div");
  edge.className = "cet-scrub-edge";
  const txt = document.createElement("span");
  txt.className = "cet-scrub-txt";
  txt.textContent = label;
  const num = document.createElement("span");
  num.className = "cet-scrub-num";

  wrap.append(fill, edge, txt, num);
  let editing = false;

  const render = (v) => {
    const val = Number.isFinite(Number(v)) ? Number(v) : min;
    const pct = clamp(((val - min) / Math.max(1e-6, max - min)) * 100, 0, 100);
    fill.style.width = `${pct}%`;
    edge.style.left = `calc(${pct}% - 2px)`;
    edge.style.display = pct > 1 ? "block" : "none";
    if (!editing) num.textContent = formatVal(val);
  };

  const applyClientX = (clientX, shiftKey, startX, startVal) => {
    let raw;
    if (shiftKey) {
      const steps = Math.round((clientX - startX) / 6);
      raw = clamp(startVal + steps * step, hardMin, hardMax);
    } else {
      const rect = wrap.getBoundingClientRect();
      const t = clamp((clientX - rect.left) / Math.max(1, rect.width), 0, 1);
      raw = clamp(Math.round((min + t * (max - min)) / step) * step, min, max);
    }
    raw = isInt ? Math.round(raw) : Number(raw.toFixed(3));
    onChange(raw);
    render(raw);
  };

  const openEditor = () => {
    if (editing) return;
    editing = true;
    wrap.classList.add("editing");
    const cur = getVal();
    const inp = document.createElement("input");
    inp.type = "text";
    inp.inputMode = "decimal";
    inp.value = isInt ? String(Math.round(cur)) : String(Number(cur).toFixed(2));
    inp.className = "cet-num-input";
    num.replaceWith(inp);
    inp.focus();
    inp.select();

    let done = false;
    const close = (save) => {
      if (done) return;
      done = true;
      editing = false;
      wrap.classList.remove("editing");
      if (save) {
        const cleaned = String(inp.value ?? "").replace(/[×x%fpx°\s]/gi, "");
        const parsed = isInt ? parseInt(cleaned, 10) : parseFloat(cleaned);
        if (Number.isFinite(parsed)) {
          const val = clamp(isInt ? Math.round(parsed) : Number(parsed.toFixed(3)), hardMin, hardMax);
          onChange(val);
        }
      }
      inp.replaceWith(num);
      render(getVal());
    };
    inp.addEventListener("pointerdown", (e) => e.stopPropagation());
    inp.addEventListener("blur", () => close(true));
    inp.addEventListener("keydown", (e) => {
      e.stopPropagation();
      if (e.key === "Enter") { e.preventDefault(); close(true); }
      else if (e.key === "Escape") { e.preventDefault(); close(false); }
    });
  };

  let pid = null;
  let sx = 0;
  let sval = 0;
  let dragged = false;

  wrap.addEventListener("pointerdown", (e) => {
    if (editing || e.button !== 0) return;
    e.stopPropagation();
    pid = e.pointerId;
    sx = e.clientX;
    sval = getVal();
    dragged = false;
  });
  wrap.addEventListener("pointermove", (e) => {
    if (editing || pid === null || e.pointerId !== pid) return;
    if (!dragged) {
      if (Math.abs(e.clientX - sx) <= SCRUB_DEAD_ZONE) return;
      dragged = true;
      try { wrap.setPointerCapture(e.pointerId); } catch {}
    }
    e.stopPropagation();
    applyClientX(e.clientX, e.shiftKey, sx, sval);
  });
  const endDrag = (e) => {
    if (pid === null || e.pointerId !== pid) return;
    if (dragged) { try { wrap.releasePointerCapture(e.pointerId); } catch {} }
    pid = null;
    dragged = false;
  };
  wrap.addEventListener("pointerup", endDrag);
  wrap.addEventListener("pointercancel", endDrag);
  wrap.addEventListener("dblclick", (e) => {
    e.stopPropagation(); e.preventDefault();
    pid = null; dragged = false;
    openEditor();
  });

  return { el: wrap, render };
}

function makeToggleChip(label, onToggle, tooltip = "") {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "cet-chip";
  b.innerHTML = `<span class="dot"></span><span>${label}</span>`;
  if (tooltip) b.title = tooltip;
  b.addEventListener("pointerdown", (e) => e.stopPropagation());
  b.onclick = (e) => { e.stopPropagation(); onToggle(); };
  return b;
}

function makeGazePad({ maxYaw = 35, maxPitch = 25, getXY, onChange, tooltip = "" }) {
  const pad = document.createElement("div");
  pad.className = "cet-gazepad";
  pad.title = tooltip || "Drag crosshair to adjust Gaze Yaw (X) & Pitch (Y). Double-click to reset to 0°, 0°.";
  const axH = document.createElement("div"); axH.className = "cet-gazepad-axis-h";
  const axV = document.createElement("div"); axV.className = "cet-gazepad-axis-v";
  const dot = document.createElement("div"); dot.className = "cet-gazepad-dot";
  pad.append(axH, axV, dot);

  const render = (yawDeg, pitchDeg) => {
    // Viewer perspective: yaw > 0 -> viewer's left (-X on pad); pitch > 0 -> up (-Y on pad)
    const nx = clamp(-yawDeg / maxYaw, -1, 1);
    const ny = clamp(-pitchDeg / maxPitch, -1, 1);
    dot.style.left = `${(50 + nx * 42).toFixed(1)}%`;
    dot.style.top = `${(50 + ny * 42).toFixed(1)}%`;
  };

  let active = false;
  const applyPt = (clientX, clientY) => {
    const r = pad.getBoundingClientRect();
    const nx = clamp(((clientX - r.left) / Math.max(1, r.width) - 0.5) / 0.42, -1, 1);
    const ny = clamp(((clientY - r.top) / Math.max(1, r.height) - 0.5) / 0.42, -1, 1);
    const yaw = Number((-nx * maxYaw).toFixed(1));
    const pitch = Number((-ny * maxPitch).toFixed(1));
    onChange(yaw, pitch);
    render(yaw, pitch);
  };

  pad.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    active = true;
    try { pad.setPointerCapture(e.pointerId); } catch {}
    applyPt(e.clientX, e.clientY);
  });
  pad.addEventListener("pointermove", (e) => {
    if (!active) return;
    e.stopPropagation();
    applyPt(e.clientX, e.clientY);
  });
  const end = (e) => {
    if (!active) return;
    active = false;
    try { pad.releasePointerCapture(e.pointerId); } catch {}
  };
  pad.addEventListener("pointerup", end);
  pad.addEventListener("pointercancel", end);
  pad.addEventListener("dblclick", (e) => {
    e.stopPropagation(); e.preventDefault();
    onChange(0, 0);
    render(0, 0);
  });

  return { el: pad, render };
}

function buildEyeRadarSVG() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 68 54");
  svg.setAttribute("width", "68");
  svg.setAttribute("height", "54");

  const mk = (tag, attrs) => {
    const el = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    return el;
  };

  // Stylized bilateral eye orbits + irises + conjugate link bridge
  const lOrbit = mk("path", { d: "M6 27 Q18 16 30 27 Q18 38 6 27 Z", fill: "#261419", stroke: "#b85364", "stroke-width": "1.6" });
  const rOrbit = mk("path", { d: "M38 27 Q50 16 62 27 Q50 38 38 27 Z", fill: "#261419", stroke: "#b85364", "stroke-width": "1.6" });
  const link = mk("line", { x1: "30", y1: "27", x2: "38", y2: "27", stroke: "#d97b8b", "stroke-width": "1.2", "stroke-dasharray": "2 2" });
  const lIris = mk("circle", { cx: "18", cy: "27", r: "5.2", fill: "#b85364", stroke: "#d97b8b", "stroke-width": "1" });
  const rIris = mk("circle", { cx: "50", cy: "27", r: "5.2", fill: "#b85364", stroke: "#d97b8b", "stroke-width": "1" });
  const lPupil = mk("circle", { cx: "18", cy: "27", r: "2.2", fill: "#070608" });
  const rPupil = mk("circle", { cx: "50", cy: "27", r: "2.2", fill: "#070608" });
  const lGlint = mk("circle", { cx: "16.8", cy: "25.8", r: "0.9", fill: "#ffffff" });
  const rGlint = mk("circle", { cx: "48.8", cy: "25.8", r: "0.9", fill: "#ffffff" });
  svg.append(lOrbit, rOrbit, link, lIris, rIris, lPupil, rPupil, lGlint, rGlint);

  const update = ({ vaeScale = 1.6, conjugate = true, isNC = false }) => {
    const r = clamp(3.6 + (vaeScale - 0.5) * 0.9, 3.4, 6.8);
    const pr = r * 0.44;
    lIris.setAttribute("r", r.toFixed(1));
    rIris.setAttribute("r", r.toFixed(1));
    lPupil.setAttribute("r", pr.toFixed(1));
    rPupil.setAttribute("r", pr.toFixed(1));
    link.setAttribute("opacity", conjugate ? "0.9" : "0.18");
    const col = isNC ? "#f59e0b" : "#b85364";
    lOrbit.setAttribute("stroke", col);
    rOrbit.setAttribute("stroke", col);
  };
  return { svg, update };
}

function computeActiveWiredOutputs(node) {
  const outs = node?.outputs;
  const graph = node?.graph || app?.graph;
  if (!Array.isArray(outs) || !outs.length || !graph) return "";
  const linksMap = graph.links || {};
  const allNodes = graph._nodes || graph.nodes || [];
  const getLink = (lid) => {
    if (lid === null || lid === undefined) return null;
    if (typeof linksMap.get === "function") return linksMap.get(lid) || null;
    return linksMap[lid] || linksMap[String(lid)] || null;
  };
  const getNodeById = (nid) => {
    if (typeof graph.getNodeById === "function") return graph.getNodeById(nid);
    return allNodes.find((n) => String(n?.id) === String(nid)) || null;
  };
  const hasActiveConsumerFromNode = (startNode, visited) => {
    if (!startNode) return false;
    const key = String(startNode.id);
    if (visited.has(key)) return false;
    visited.add(key);
    if (startNode.mode === 2) return false;
    const nType = String(startNode.type || startNode.comfyClass || "");
    if (nType === "SetNode") {
      const varName = String(startNode.widgets?.[0]?.value ?? startNode.widgets_values?.[0] ?? "");
      if (!varName) return true;
      for (const cand of allNodes) {
        if (!cand || cand.mode === 2) continue;
        const cType = String(cand.type || cand.comfyClass || "");
        if (cType !== "GetNode") continue;
        const cVar = String(cand.widgets?.[0]?.value ?? cand.widgets_values?.[0] ?? "");
        if (cVar !== varName) continue;
        if (hasActiveConsumerFromOutputs(cand, visited)) return true;
      }
      return false;
    }
    if (nType === "Reroute" || nType === "RerouteNode" || startNode.mode === 4) {
      return hasActiveConsumerFromOutputs(startNode, visited);
    }
    return true;
  };
  const hasActiveConsumerFromOutputs = (srcNode, visited) => {
    const srcOuts = srcNode?.outputs;
    if (!Array.isArray(srcOuts)) return false;
    for (const o of srcOuts) {
      const oLinks = o?.links;
      if (!Array.isArray(oLinks) || !oLinks.length) continue;
      for (const lid of oLinks) {
        const lk = getLink(lid);
        if (!lk) continue;
        if (hasActiveConsumerFromNode(getNodeById(lk.target_id), visited)) return true;
      }
    }
    return false;
  };
  const activeSlots = [];
  for (let slotIdx = 0; slotIdx < outs.length; slotIdx++) {
    const oLinks = outs[slotIdx]?.links;
    if (!Array.isArray(oLinks) || !oLinks.length) continue;
    const visited = new Set([String(node.id)]);
    for (const lid of oLinks) {
      const lk = getLink(lid);
      if (!lk) continue;
      if (hasActiveConsumerFromNode(getNodeById(lk.target_id), visited)) {
        activeSlots.push(slotIdx);
        break;
      }
    }
  }
  return activeSlots.length ? activeSlots.join(",") : "none";
}

function syncWiredOutputsWidget(node) {
  const w = findWidget(node, "wired_outputs");
  if (!w) return;
  hideRealWidget(w);
  const next = computeActiveWiredOutputs(node);
  if (typeof next === "string" && w.value !== next) {
    setWidgetValue(node, w, next, false);
  }
}

function attachAusBossTheme(nodeType, buildPanelFn, defaultSize) {
  const origCreated = nodeType.prototype.onNodeCreated;
  nodeType.prototype.onNodeCreated = function () {
    const res = origCreated?.apply(this, arguments);
    ensureStyles();
    this.color = "#261419";
    this.bgcolor = "#100f11";

    const { root, syncUI, minHeight } = buildPanelFn(this);
    this._cetSyncUI = syncUI;

    const domW = mountAusBossDOMWidget(this, "ausboss_eyetrack_panel", root, {
      getMinHeight: () => minHeight,
    });
    this._cetDomW = domW;
    bindSubgraphWidgetSync(this, () => {
      this._cetSyncUI?.();
      this._cetAutoResize?.update(false);
    });

    // Live DOM-measured interactive auto-resize (Nodes 2.0 getBounding() safe)
    const minW = Math.max(360, Number(defaultSize?.[0] || 385));
    let lastAutoH = 0;
    let autoRaf = 0;
    const syncDomHeight = (force = false) => {
      if (!root || !root.isConnected) return;
      const measured = Math.ceil(root.scrollHeight || root.getBoundingClientRect().height || 0);
      if (measured < 60) return;
      if (!force && Math.abs(measured - lastAutoH) <= 2) return;
      lastAutoH = measured;
      const [boundW] = getNodeBoundingSize(this, minW, measured + 54);
      const curW = Math.max(boundW, minW);
      if (domW) domW.computeSize = (width) => [Math.max(minW, width || curW), measured + 8];
      const slotsH = Math.max(this.inputs?.length || 0, this.outputs?.length || 0) * 20 + 36;
      this.setSize([curW, Math.max(measured + 54, slotsH)]);
      this.setDirtyCanvas?.(true, true);
      app.graph?.setDirtyCanvas?.(true, true);
      app.canvas?.setDirty?.(true, true);
    };
    const scheduleAutoH = (force = false) => {
      if (autoRaf) cancelAnimationFrame(autoRaf);
      autoRaf = requestAnimationFrame(() => { autoRaf = 0; syncDomHeight(force); });
    };
    const ro = new ResizeObserver(() => scheduleAutoH(false));
    ro.observe(root);
    this._cetAutoResize = { update: scheduleAutoH, disconnect: () => { if (autoRaf) cancelAnimationFrame(autoRaf); ro.disconnect(); } };

    syncUI();
    syncWiredOutputsWidget(this);
    this.setSize(defaultSize);
    scheduleAutoH(true);
    return res;
  };

  const origConfigure = nodeType.prototype.onConfigure;
  nodeType.prototype.onConfigure = function () {
    const res = origConfigure?.apply(this, arguments);
    this.color = "#261419";
    this.bgcolor = "#100f11";
    bindSubgraphWidgetSync(this, () => {
      this._cetSyncUI?.();
      this._cetAutoResize?.update(false);
    });
    this._cetSyncUI?.();
    syncWiredOutputsWidget(this);
    this._cetAutoResize?.update(true);
    return res;
  };

  const origConn = nodeType.prototype.onConnectionsChange;
  nodeType.prototype.onConnectionsChange = function () {
    const res = origConn?.apply(this, arguments);
    syncWiredOutputsWidget(this);
    this._cetAutoResize?.update(false);
    return res;
  };

  const origRemoved = nodeType.prototype.onRemoved;
  nodeType.prototype.onRemoved = function () {
    this._cetAutoResize?.disconnect?.();
    return origRemoved ? origRemoved.apply(this, arguments) : undefined;
  };
}

// ---------------------------------------------------------------------------
// Selective Upstream Refresh Helper (Queues ONLY upstream nodes feeding Node 2)
// ---------------------------------------------------------------------------
async function queueUpstreamEyeRefresh(node, statusEl) {
  try {
    if (statusEl) statusEl.textContent = "Refreshing upstream video & tracks...";
    await api.fetchApi("/cinema_eyetrack/prepare_refresh", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ node_id: String(node.id) }),
    });
    const full = await app.graphToPrompt();
    const fullOutput = full?.output || {};
    const targetId = String(node.id);
    if (!fullOutput[targetId]) {
      throw new Error("Node not found in prompt graph.");
    }
    // Extract strictly ancestor subgraph feeding this node
    const keep = new Set();
    const walk = (nid) => {
      const k = String(nid);
      if (keep.has(k) || !fullOutput[k]) return;
      keep.add(k);
      const ins = fullOutput[k].inputs || {};
      for (const v of Object.values(ins)) {
        if (Array.isArray(v) && v.length >= 2) walk(v[0]);
      }
    };
    walk(targetId);
    const subOutput = {};
    for (const k of keep) subOutput[k] = fullOutput[k];
    await api.queuePrompt(0, { output: subOutput, workflow: full.workflow });
    if (statusEl) statusEl.textContent = `Queued ${keep.size} upstream node(s)...`;
  } catch (err) {
    if (statusEl) statusEl.textContent = `Refresh error: ${err?.message || err}`;
  }
}

// ---------------------------------------------------------------------------
// NODE 1 UI: CinemaEyeGazeTracker
// ---------------------------------------------------------------------------
function buildTrackerPanel(node) {
  const getW = (name) => findWidget(node, name);
  const wEngine = getW("engine_mode");
  const wPreset = getW("render_preset");
  const wVae = getW("vae_patch_scale");
  const wCalib = getW("gaze_calibration_frame");
  const wConj = getW("conjugate_eye_lock");
  const wEar = getW("blink_ear_threshold");
  const wAmp = getW("expression_amplify");
  const wKq = getW("kalman_process_std");
  const wKr = getW("kalman_meas_std");
  const wRetarget = getW("retarget_mode");
  const wExp = getW("mask_expand_px");
  const wFea = getW("mask_feather_px");
  const wFps = getW("fps");
  const wProfGuard = getW("profile_occlusion_guard");
  const wGapFill = getW("silhouette_gap_fill");

  [wEngine, wPreset, wVae, wCalib, wConj, wEar, wAmp, wKq, wKr, wRetarget, wExp, wFea, wFps, wProfGuard, wGapFill]
    .forEach(hideRealWidget);

  const root = document.createElement("div");
  root.className = "cet-root";

  // Card 1: Tracking Engine + License Badge + Radar SVG
  const c1 = document.createElement("div");
  c1.className = "cet-card";
  const c1Top = document.createElement("div");
  c1Top.className = "cet-row";
  const c1Lbl = document.createElement("span");
  c1Lbl.className = "cet-label";
  c1Lbl.textContent = "Tracking Engine";
  const licBadge = document.createElement("span");
  licBadge.className = "cet-badge";
  c1Top.append(c1Lbl, licBadge);

  const heroRow = document.createElement("div");
  heroRow.className = "cet-hero-row";
  const radarBox = document.createElement("div");
  radarBox.className = "cet-svg-radar";
  const radar = buildEyeRadarSVG();
  radarBox.appendChild(radar.svg);

  const engCol = document.createElement("div");
  engCol.style.cssText = "flex:1; display:flex; flex-direction:column; gap:5px; min-width:0;";
  const engRow = document.createElement("div");
  engRow.className = "cet-pills";
  const engBtns = [
    { val: "mediapipe_hybrid_apache2", label: "MP Hybrid", tip: "Commercial-safe Apache-2.0 MediaPipe FaceLandmarker (478 pts + 52 ARKit blendshapes + EPNP solvePnP)." },
    { val: "mediapipe_plus_l2cs", label: "MP + L2CS", tip: "Commercial-safe Apache-2.0 + MIT L2CS-Net Gaze360 fusion for steep yaw & shadowed profiles." },
    { val: "facepoints_gnm_nc", label: "FP (NC)", tip: "OPT-IN NON-COMMERCIAL (CC BY-NC 4.0) 620-pt HRNet-W48 FacePoints fallback." },
  ].map((o) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "cet-pill";
    b.textContent = o.label;
    b.title = o.tip;
    b.addEventListener("pointerdown", (e) => e.stopPropagation());
    b.onclick = (e) => { e.stopPropagation(); setWidgetValue(node, wEngine, o.val); syncUI(); };
    engRow.appendChild(b);
    return { ...o, btn: b };
  });

  const conjChip = makeToggleChip("Conjugate Eye Lock", () => {
    setWidgetValue(node, wConj, !Boolean(wConj?.value));
    syncUI();
  }, widgetTooltip(node, "conjugate_eye_lock", wConj));
  engCol.append(engRow, conjChip);
  heroRow.append(radarBox, engCol);
  c1.append(c1Top, heroRow);

  // Card 2: VAE-Legible Driving Preset & Reference Retarget
  const c2 = document.createElement("div");
  c2.className = "cet-card";
  const c2Lbl = document.createElement("span");
  c2Lbl.className = "cet-label";
  c2Lbl.textContent = "H3 / FLUX Driving Video & Ref Retarget";
  const presRow = document.createElement("div");
  presRow.className = "cet-pills";
  const presBtns = [
    { val: "h3_vae_bold", label: "H3 Bold" },
    { val: "mediapipe_enhanced", label: "MP+" },
    { val: "iris_gaze_rays", label: "Gaze Rays" },
    { val: "crease_plus_eyes", label: "Crease" },
  ].map((o) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "cet-pill"; b.textContent = o.label;
    b.title = widgetTooltip(node, "render_preset", wPreset);
    b.addEventListener("pointerdown", (e) => e.stopPropagation());
    b.onclick = (e) => { e.stopPropagation(); setWidgetValue(node, wPreset, o.val); syncUI(); };
    presRow.appendChild(b);
    return { ...o, btn: b };
  });

  const gScale = document.createElement("div");
  gScale.className = "cet-grid2";
  const sVae = makeScrubSlider({
    label: "VAE Scale", min: 0.5, max: 3.5, hardMin: 0.5, hardMax: 4.0, step: 0.1, isInt: false,
    formatVal: (v) => `${Number(v).toFixed(1)}×`,
    getVal: () => Number(wVae?.value ?? 1.6),
    onChange: (v) => { setWidgetValue(node, wVae, v); syncUI(); },
    tooltip: widgetTooltip(node, "vae_patch_scale", wVae),
  });
  const sAmp = makeScrubSlider({
    label: "Expr Amp", min: 0.0, max: 2.5, step: 0.05, isInt: false,
    formatVal: (v) => `${Number(v).toFixed(2)}×`,
    getVal: () => Number(wAmp?.value ?? 1.0),
    onChange: (v) => setWidgetValue(node, wAmp, v),
    tooltip: widgetTooltip(node, "expression_amplify", wAmp),
  });
  gScale.append(sVae.el, sAmp.el);

  const rtRow = document.createElement("div");
  rtRow.className = "cet-pills";
  const rtBtns = [
    { val: "delaunay_iris_warp", label: "Ref Warp: Full" },
    { val: "eye_strip_only", label: "Eye Strip" },
    { val: "off", label: "Off" },
  ].map((o) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "cet-pill"; b.textContent = o.label;
    b.title = widgetTooltip(node, "retarget_mode", wRetarget);
    b.addEventListener("pointerdown", (e) => e.stopPropagation());
    b.onclick = (e) => { e.stopPropagation(); setWidgetValue(node, wRetarget, o.val); syncUI(); };
    rtRow.appendChild(b);
    return { ...o, btn: b };
  });
  c2.append(c2Lbl, presRow, gScale, rtRow);

  // Card 3: Calibration, Blink Gate & Collapsible Advanced Drawer
  const c3 = document.createElement("div");
  c3.className = "cet-card";
  const c3Lbl = document.createElement("span");
  c3Lbl.className = "cet-label";
  c3Lbl.textContent = "Calibration, Blink & Side-Profile Guard";
  const gCal = document.createElement("div");
  gCal.className = "cet-grid3";
  const sCalib = makeScrubSlider({
    label: "Calib F", min: -1, max: 200, hardMin: -1, hardMax: 99999, step: 1, isInt: true,
    formatVal: (v) => (Math.round(v) < 0 ? "Off" : `#${Math.round(v)}`),
    getVal: () => Number(wCalib?.value ?? -1),
    onChange: (v) => setWidgetValue(node, wCalib, v),
    tooltip: widgetTooltip(node, "gaze_calibration_frame", wCalib),
  });
  const sEar = makeScrubSlider({
    label: "EAR", min: 0.08, max: 0.35, hardMin: 0.08, hardMax: 0.38, step: 0.01, isInt: false,
    formatVal: (v) => Number(v).toFixed(2),
    getVal: () => Number(wEar?.value ?? 0.19),
    onChange: (v) => setWidgetValue(node, wEar, v),
    tooltip: widgetTooltip(node, "blink_ear_threshold", wEar),
  });
  const sFps = makeScrubSlider({
    label: "FPS", min: 12, max: 60, hardMin: 1, hardMax: 120, step: 1, isInt: false,
    formatVal: (v) => `${Number(v).toFixed(0)}`,
    getVal: () => Number(wFps?.value ?? 24),
    onChange: (v) => setWidgetValue(node, wFps, v),
    tooltip: widgetTooltip(node, "fps", wFps),
  });
  gCal.append(sCalib.el, sEar.el, sFps.el);

  const profRow = document.createElement("div");
  profRow.className = "cet-grid2";
  const profGuardChip = makeToggleChip("Profile Guard", () => {
    setWidgetValue(node, wProfGuard, !Boolean(wProfGuard?.value));
    syncUI();
  }, widgetTooltip(node, "profile_occlusion_guard", wProfGuard));
  const gapFillChip = makeToggleChip("Silhouette Fill", () => {
    setWidgetValue(node, wGapFill, !Boolean(wGapFill?.value));
    syncUI();
  }, widgetTooltip(node, "silhouette_gap_fill", wGapFill));
  profRow.append(profGuardChip, gapFillChip);
  c3.append(c3Lbl, gCal, profRow);

  // Collapsible Advanced Drawer: Kalman + Mask Expand/Feather
  let advOpen = false;
  const advHead = document.createElement("div");
  advHead.className = "cet-drawer-head";
  advHead.innerHTML = `<span>▸ Kalman Smoother & Eye Mask Feather</span><span style="opacity:0.7">Q · R · Px</span>`;
  const advBody = document.createElement("div");
  advBody.className = "cet-drawer-body hidden";

  const gK = document.createElement("div"); gK.className = "cet-grid2";
  const sKq = makeScrubSlider({
    label: "Kalman Q", min: 0.05, max: 3.0, hardMin: 0.05, hardMax: 4.0, step: 0.05, isInt: false,
    formatVal: (v) => Number(v).toFixed(2),
    getVal: () => Number(wKq?.value ?? 0.85),
    onChange: (v) => setWidgetValue(node, wKq, v),
    tooltip: widgetTooltip(node, "kalman_process_std", wKq),
  });
  const sKr = makeScrubSlider({
    label: "Kalman R", min: 0.005, max: 0.25, hardMin: 0.005, hardMax: 0.40, step: 0.005, isInt: false,
    formatVal: (v) => Number(v).toFixed(3),
    getVal: () => Number(wKr?.value ?? 0.05),
    onChange: (v) => setWidgetValue(node, wKr, v),
    tooltip: widgetTooltip(node, "kalman_meas_std", wKr),
  });
  gK.append(sKq.el, sKr.el);

  const gM = document.createElement("div"); gM.className = "cet-grid2";
  const sExp = makeScrubSlider({
    label: "Expand", min: 0, max: 32, hardMin: 0, hardMax: 64, step: 1, isInt: true,
    formatVal: (v) => `${Math.round(v)}px`,
    getVal: () => Number(wExp?.value ?? 6),
    onChange: (v) => setWidgetValue(node, wExp, v),
    tooltip: widgetTooltip(node, "mask_expand_px", wExp),
  });
  const sFea = makeScrubSlider({
    label: "Feather", min: 0, max: 32, hardMin: 0, hardMax: 64, step: 1, isInt: true,
    formatVal: (v) => `${Math.round(v)}px`,
    getVal: () => Number(wFea?.value ?? 8),
    onChange: (v) => setWidgetValue(node, wFea, v),
    tooltip: widgetTooltip(node, "mask_feather_px", wFea),
  });
  gM.append(sExp.el, sFea.el);
  advBody.append(gK, gM);

  advHead.addEventListener("pointerdown", (e) => e.stopPropagation());
  advHead.onclick = (e) => {
    e.stopPropagation();
    advOpen = !advOpen;
    advBody.classList.toggle("hidden", !advOpen);
    advHead.firstElementChild.textContent = `${advOpen ? "▾" : "▸"} Kalman Smoother & Eye Mask Feather`;
    node.setSize([node.size[0], advOpen ? 495 : 425]);
  };

  root.append(c1, c2, c3, advHead, advBody);

  const DEFAULTS = {
    engine_mode: "mediapipe_hybrid_apache2",
    render_preset: "h3_vae_bold",
    vae_patch_scale: 1.6,
    gaze_calibration_frame: -1,
    conjugate_eye_lock: true,
    blink_ear_threshold: 0.19,
    expression_amplify: 1.0,
    kalman_process_std: 0.85,
    kalman_meas_std: 0.05,
    retarget_mode: "delaunay_iris_warp",
    mask_expand_px: 6,
    mask_feather_px: 8,
    fps: 24.0,
    profile_occlusion_guard: true,
    silhouette_gap_fill: true,
  };

  const syncUI = () => {
    sanitizeWidgets(node, DEFAULTS);
    const eng = String(wEngine?.value || "mediapipe_hybrid_apache2");
    const isNC = eng === "facepoints_gnm_nc";
    engBtns.forEach(({ val, btn }) => {
      btn.classList.toggle("active", eng === val && !isNC);
      btn.classList.toggle("nc-active", eng === val && isNC);
    });
    if (isNC) {
      licBadge.textContent = "⚠ CC BY-NC 4.0";
      licBadge.className = "cet-badge warn";
    } else if (eng === "mediapipe_plus_l2cs") {
      licBadge.textContent = "Apache-2.0 + MIT ✓";
      licBadge.className = "cet-badge";
    } else {
      licBadge.textContent = "Apache-2.0 ✓";
      licBadge.className = "cet-badge";
    }

    const conj = Boolean(wConj?.value ?? true);
    conjChip.classList.toggle("on", conj);
    radar.update({ vaeScale: Number(wVae?.value ?? 1.6), conjugate: conj, isNC });

    const pres = String(wPreset?.value || "h3_vae_bold");
    presBtns.forEach(({ val, btn }) => btn.classList.toggle("active", pres === val));
    const rt = String(wRetarget?.value || "delaunay_iris_warp");
    rtBtns.forEach(({ val, btn }) => btn.classList.toggle("active", rt === val));

    sVae.render(wVae?.value);
    sAmp.render(wAmp?.value);
    sCalib.render(wCalib?.value);
    sEar.render(wEar?.value);
    sFps.render(wFps?.value);
    profGuardChip.classList.toggle("on", Boolean(wProfGuard?.value ?? true));
    gapFillChip.classList.toggle("on", Boolean(wGapFill?.value ?? true));
    sKq.render(wKq?.value);
    sKr.render(wKr?.value);
    sExp.render(wExp?.value);
    sFea.render(wFea?.value);
  };

  return { root, syncUI, minHeight: 420 };
}

// ---------------------------------------------------------------------------
// FULL-SCREEN MODAL: Interactive Gaze Keyframe Editor & Swap Critic
// ---------------------------------------------------------------------------
function openGazeEditorModal(node, {
  wFrame, wGYaw, wGPitch, wGGain, wConj, wPreset, wVae, wRetarget, wTolG, wTolB, wOv, initialLayer = "debug", onDone,
}) {
  let state;
  try {
    state = JSON.parse(String(wOv?.value || "{}"));
    if (!state || typeof state !== "object") state = {};
  } catch { state = {}; }
  if (!state.keyframes || typeof state.keyframes !== "object") state.keyframes = {};
  if (!state.interp) state.interp = "smoothstep";

  let session = null;
  let curFrame = Math.max(0, Math.round(Number(wFrame?.value || 0)));
  let activeLayer = initialLayer || "debug";
  let playing = false;
  let playTimer = null;
  let previewReqSeq = 0;

  const bg = document.createElement("div");
  bg.className = "cet-modal-bg";

  // Top Bar
  const top = document.createElement("div");
  top.className = "cet-m-top";
  const topL = document.createElement("div");
  topL.className = "cet-m-group";
  const title = document.createElement("span");
  title.className = "cet-m-title";
  title.textContent = "CinemaEyeTrack · Gaze Keyframe Editor & Swap Critic";
  const fBadge = document.createElement("span");
  fBadge.className = "cet-badge";
  fBadge.textContent = `F${curFrame}`;
  topL.append(title, fBadge);

  const topMid = document.createElement("div");
  topMid.className = "cet-m-group";
  const layers = [
    { id: "debug", label: "Debug HUD" },
    { id: "h3_driving", label: "H3 VAE Drive" },
    { id: "retargeted", label: "Ref Eyes" },
    { id: "critic", label: "Swap Critic" },
    { id: "eye_mask", label: "Eye Mask" },
    { id: "periocular_mask", label: "Peri Mask" },
  ];
  const layerBtns = layers.map((l) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "cet-btn" + (l.id === activeLayer ? " primary" : "");
    b.textContent = l.label;
    b.onclick = () => {
      activeLayer = l.id;
      layerBtns.forEach((x) => x.btn.classList.toggle("primary", x.id === activeLayer));
      requestPreview();
    };
    topMid.appendChild(b);
    return { ...l, btn: b };
  });

  const topR = document.createElement("div");
  topR.className = "cet-m-group";
  const playBtn = document.createElement("button");
  playBtn.type = "button"; playBtn.className = "cet-btn"; playBtn.textContent = "▶ Play";
  const criticBtn = document.createElement("button");
  criticBtn.type = "button"; criticBtn.className = "cet-btn"; criticBtn.textContent = "⚡ Run Critic";
  const saveBtn = document.createElement("button");
  saveBtn.type = "button"; saveBtn.className = "cet-btn primary"; saveBtn.textContent = "✓ Save & Close";
  topR.append(playBtn, criticBtn, saveBtn);
  top.append(topL, topMid, topR);

  // Center Body (Stage + Right Inspector)
  const body = document.createElement("div");
  body.className = "cet-m-body";

  const stage = document.createElement("div");
  stage.className = "cet-m-stage";
  const viewCanvas = document.createElement("canvas");
  viewCanvas.width = 768;
  viewCanvas.height = 768;
  const viewCtx = viewCanvas.getContext("2d");
  const hud = document.createElement("div");
  hud.className = "cet-m-hud";
  hud.textContent = "Loading cached eye-tracking session...";
  stage.append(viewCanvas, hud);

  const side = document.createElement("div");
  side.className = "cet-m-side";

  // Sidebar Card A: Keyframe Controls
  const kfCard = document.createElement("div");
  kfCard.className = "cet-card";
  const kfRow = document.createElement("div");
  kfRow.className = "cet-row";
  const kfLbl = document.createElement("span");
  kfLbl.className = "cet-label";
  kfLbl.textContent = "Keyframe Gaze & Expression";
  const kfCount = document.createElement("span");
  kfCount.className = "cet-badge";
  kfRow.append(kfLbl, kfCount);

  const kfActRow = document.createElement("div");
  kfActRow.className = "cet-grid2";
  const setKfBtn = document.createElement("button");
  setKfBtn.type = "button"; setKfBtn.className = "cet-btn primary"; setKfBtn.textContent = "+ Set / Lock KF";
  const delKfBtn = document.createElement("button");
  delKfBtn.type = "button"; delKfBtn.className = "cet-btn danger"; delKfBtn.textContent = "✕ Delete KF";
  kfActRow.append(setKfBtn, delKfBtn);

  const interpRow = document.createElement("div");
  interpRow.className = "cet-pills";
  const interpBtns = ["smoothstep", "linear", "step"].map((m) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "cet-pill"; b.textContent = m[0].toUpperCase() + m.slice(1);
    b.onclick = () => { state.interp = m; syncModalUI(); requestPreview(); };
    interpRow.appendChild(b);
    return { val: m, btn: b };
  });

  const ensureCurKf = () => {
    const key = String(curFrame);
    if (!state.keyframes[key]) {
      state.keyframes[key] = {
        dyaw_deg: 0, dpitch_deg: 0,
        r_dyaw_deg: 0, l_dyaw_deg: 0,
        blink_mode: "auto",
        squint_add: 0, wide_add: 0, brow_add: 0,
      };
    }
    return state.keyframes[key];
  };
  const readCurKf = () => state.keyframes[String(curFrame)] || {
    dyaw_deg: 0, dpitch_deg: 0,
    r_dyaw_deg: 0, l_dyaw_deg: 0,
    blink_mode: "auto",
    squint_add: 0, wide_add: 0, brow_add: 0,
  };

  // Viewport Interaction Tool: Drag Gaze vs. 2D Look-At Target (x, y) Pin
  let stageTool = "drag_gaze";
  const toolLbl = document.createElement("span");
  toolLbl.className = "cet-label";
  toolLbl.textContent = "Viewport Tool · 2D Look-At Pin";
  const toolRow = document.createElement("div");
  toolRow.className = "cet-pills";
  const toolBtns = [
    { val: "drag_gaze", label: "✋ Drag Gaze" },
    { val: "pin_target", label: "🎯 Pin Target (x,y)" },
  ].map((o) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "cet-pill" + (o.val === stageTool ? " active" : "");
    b.textContent = o.label;
    b.onclick = () => {
      stageTool = o.val;
      toolBtns.forEach((x) => x.btn.classList.toggle("active", x.val === stageTool));
      stage.style.cursor = stageTool === "pin_target" ? "cell" : "crosshair";
    };
    toolRow.appendChild(b);
    return { ...o, btn: b };
  });

  const pinRow = document.createElement("div");
  pinRow.className = "cet-row";
  const sTargetDepth = makeScrubSlider({
    label: "Depth", min: 0.25, max: 3.0, hardMin: 0.20, hardMax: 4.0, step: 0.05, isInt: false,
    formatVal: (v) => `${Number(v).toFixed(2)}×`,
    getVal: () => Number(readCurKf().target_depth ?? 1.0),
    onChange: (v) => { ensureCurKf().target_depth = v; syncModalUI(); requestPreview(); },
    tooltip: "Virtual Z-depth to pinned 2D target (lower = closer object / sharper convergence).",
  });
  sTargetDepth.el.style.flex = "1";
  const clearPinBtn = document.createElement("button");
  clearPinBtn.type = "button"; clearPinBtn.className = "cet-btn"; clearPinBtn.textContent = "✕ Clear Pin";
  clearPinBtn.title = "Clear Look-At Target pin on this keyframe.";
  clearPinBtn.onclick = () => {
    const k = state.keyframes[String(curFrame)];
    if (k) { delete k.target_xy; delete k.target_depth; }
    syncModalUI();
    requestPreview();
  };
  pinRow.append(sTargetDepth.el, clearPinBtn);

  const pinStatusRow = document.createElement("div");
  pinStatusRow.className = "cet-row";
  const pinBadge = document.createElement("span");
  pinBadge.className = "cet-badge";
  pinBadge.textContent = "Pin: Off";
  pinStatusRow.append(pinBadge);

  const padRow = document.createElement("div");
  padRow.className = "cet-hero-row";
  const mPad = makeGazePad({
    maxYaw: 35, maxPitch: 25,
    getXY: () => { const k = readCurKf(); return [k.dyaw_deg || 0, k.dpitch_deg || 0]; },
    onChange: (y, p) => {
      const k = ensureCurKf();
      k.dyaw_deg = y;
      k.dpitch_deg = p;
      syncModalUI();
      requestPreview();
    },
    tooltip: "Drag to steer this frame's gaze offset (viewer perspective). Double-click to zero.",
  });
  const ypCol = document.createElement("div");
  ypCol.style.cssText = "flex:1; display:flex; flex-direction:column; gap:5px;";
  const sKfYaw = makeScrubSlider({
    label: "ΔYaw", min: -35, max: 35, step: 0.5, isInt: false,
    formatVal: (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(1)}°`,
    getVal: () => Number(readCurKf().dyaw_deg || 0),
    onChange: (v) => { ensureCurKf().dyaw_deg = v; syncModalUI(); requestPreview(); },
  });
  const sKfPitch = makeScrubSlider({
    label: "ΔPitch", min: -25, max: 25, step: 0.5, isInt: false,
    formatVal: (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(1)}°`,
    getVal: () => Number(readCurKf().dpitch_deg || 0),
    onChange: (v) => { ensureCurKf().dpitch_deg = v; syncModalUI(); requestPreview(); },
  });
  ypCol.append(sKfYaw.el, sKfPitch.el);
  padRow.append(mPad.el, ypCol);

  // Per-Eye Vergence / Asymmetry Fine Trim (active when Conjugate Lock is OFF)
  const indRow = document.createElement("div");
  indRow.className = "cet-grid2";
  const sRYaw = makeScrubSlider({
    label: "R Eye", min: -15, max: 15, step: 0.5, isInt: false,
    formatVal: (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(1)}°`,
    getVal: () => Number(readCurKf().r_dyaw_deg || 0),
    onChange: (v) => { ensureCurKf().r_dyaw_deg = v; syncModalUI(); requestPreview(); },
    tooltip: "Independent subject-Right eye yaw trim (active when Conjugate Lock is OFF).",
  });
  const sLYaw = makeScrubSlider({
    label: "L Eye", min: -15, max: 15, step: 0.5, isInt: false,
    formatVal: (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(1)}°`,
    getVal: () => Number(readCurKf().l_dyaw_deg || 0),
    onChange: (v) => { ensureCurKf().l_dyaw_deg = v; syncModalUI(); requestPreview(); },
    tooltip: "Independent subject-Left eye yaw trim (active when Conjugate Lock is OFF).",
  });
  indRow.append(sRYaw.el, sLYaw.el);

  const blinkLbl = document.createElement("span");
  blinkLbl.className = "cet-label";
  blinkLbl.textContent = "Blink Override";
  const blinkRow = document.createElement("div");
  blinkRow.className = "cet-pills";
  const blinkBtns = [
    { val: "auto", label: "Auto" },
    { val: "force_open", label: "Force Open" },
    { val: "force_closed", label: "Force Blink" },
  ].map((o) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "cet-pill"; b.textContent = o.label;
    b.onclick = () => { ensureCurKf().blink_mode = o.val; syncModalUI(); requestPreview(); };
    blinkRow.appendChild(b);
    return { ...o, btn: b };
  });

  const exprLbl = document.createElement("span");
  exprLbl.className = "cet-label";
  exprLbl.textContent = "Periocular Expression Delta";
  const sSq = makeScrubSlider({
    label: "Squint", min: -0.5, max: 1.0, step: 0.05, isInt: false,
    formatVal: (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(2)}`,
    getVal: () => Number(readCurKf().squint_add || 0),
    onChange: (v) => { ensureCurKf().squint_add = v; syncModalUI(); requestPreview(); },
  });
  const sWd = makeScrubSlider({
    label: "Wide Eyes", min: -0.5, max: 1.0, step: 0.05, isInt: false,
    formatVal: (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(2)}`,
    getVal: () => Number(readCurKf().wide_add || 0),
    onChange: (v) => { ensureCurKf().wide_add = v; syncModalUI(); requestPreview(); },
  });
  const sBr = makeScrubSlider({
    label: "Brow +/-", min: -1.0, max: 1.0, step: 0.05, isInt: false,
    formatVal: (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(2)}`,
    getVal: () => Number(readCurKf().brow_add || 0),
    onChange: (v) => { ensureCurKf().brow_add = v; syncModalUI(); requestPreview(); },
  });

  kfCard.append(kfRow, kfActRow, interpRow, toolLbl, toolRow, pinRow, pinStatusRow, padRow, indRow, blinkLbl, blinkRow, exprLbl, sSq.el, sWd.el, sBr.el);

  // Sidebar Card B: Closed-Loop Swap Critic Readout
  const crCard = document.createElement("div");
  crCard.className = "cet-card";
  const crTop = document.createElement("div");
  crTop.className = "cet-row";
  const crLbl = document.createElement("span");
  crLbl.className = "cet-label";
  crLbl.textContent = "Closed-Loop Swap Critic";
  const crVerdict = document.createElement("span");
  crVerdict.className = "cet-badge";
  crVerdict.textContent = "READY";
  crTop.append(crLbl, crVerdict);
  const crStats = document.createElement("div");
  crStats.style.cssText = "font-size:11px; color:#a8979d; font-variant-numeric:tabular-nums;";
  crStats.textContent = "Mean MAE: -- · Max: -- · Fails: 0";
  const crBadChips = document.createElement("div");
  crBadChips.className = "cet-m-chips";
  crCard.append(crTop, crStats, crBadChips);

  // Sidebar Card C: Live Viewer-Perspective Prompt Readout
  const prCard = document.createElement("div");
  prCard.className = "cet-card";
  const prLbl = document.createElement("span");
  prLbl.className = "cet-label";
  prLbl.textContent = "Live Positive-Phrasing Prompt";
  const prBox = document.createElement("div");
  prBox.className = "cet-m-prompt";
  prBox.textContent = "Scrub or edit a frame to inspect live eye expression directives.";
  prCard.append(prLbl, prBox);

  side.append(kfCard, crCard, prCard);
  body.append(stage, side);

  // Bottom Timeline Strip
  const tlWrap = document.createElement("div");
  tlWrap.className = "cet-m-timeline";
  const tlHead = document.createElement("div");
  tlHead.className = "cet-row";
  tlHead.innerHTML = `<span class="cet-label">Telemetry Timeline (Drag to Scrub · Cyan = Yaw° · Blue = Pitch° · Amber = Blink · Gold ♦ = Keyframe · Red = Critic Fail)</span>`;
  const tlCanvas = document.createElement("canvas");
  tlCanvas.className = "cet-m-tl-canvas";
  tlCanvas.height = 70;
  tlWrap.append(tlHead, tlCanvas);

  bg.append(top, body, tlWrap);
  document.body.appendChild(bg);

  const drawTimeline = () => {
    const rect = tlCanvas.getBoundingClientRect();
    const cw = Math.max(300, Math.round(rect.width || 900));
    const ch = 70;
    if (tlCanvas.width !== cw) tlCanvas.width = cw;
    const ctx = tlCanvas.getContext("2d");
    ctx.fillStyle = "#070608";
    ctx.fillRect(0, 0, cw, ch);

    const tl = session?.timeline || [];
    const n = Math.max(1, tl.length);
    const xOf = (i) => (n <= 1 ? cw * 0.5 : (i / (n - 1)) * (cw - 20) + 10);

    // Center 0-deg baseline
    ctx.strokeStyle = "rgba(148, 131, 137, 0.22)";
    ctx.beginPath(); ctx.moveTo(0, ch * 0.5); ctx.lineTo(cw, ch * 0.5); ctx.stroke();

    // Blink bars & Critic Fail highlights
    for (let i = 0; i < tl.length; i++) {
      const x = xOf(i);
      if (tl[i].closed) {
        ctx.fillStyle = "rgba(245, 158, 11, 0.32)";
        ctx.fillRect(x - 3, 2, 6, ch - 4);
      }
      if (tl[i].gap) {
        ctx.fillStyle = "rgba(196, 181, 253, 0.28)";
        ctx.fillRect(x - 2, 2, 4, 14);
      }
      if (tl[i].c_status === "FAIL") {
        ctx.fillStyle = "rgba(248, 113, 113, 0.45)";
        ctx.fillRect(x - 3, ch - 10, 6, 8);
      }
    }

    // Yaw curve (cyan) & Pitch curve (sky)
    const drawCurve = (key, color, maxDeg) => {
      if (tl.length < 2) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i < tl.length; i++) {
        const x = xOf(i);
        const y = ch * 0.5 - clamp((tl[i][key] || 0) / maxDeg, -1, 1) * (ch * 0.42);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };
    drawCurve("yaw", "#b85364", 35);
    drawCurve("pitch", "#38bdf8", 25);

    // Keyframe diamonds
    for (const kStr of Object.keys(state.keyframes)) {
      const ki = parseInt(kStr, 10);
      if (!Number.isFinite(ki)) continue;
      const x = xOf(clamp(ki, 0, n - 1));
      ctx.fillStyle = "#fde047";
      ctx.beginPath();
      ctx.moveTo(x, 6); ctx.lineTo(x + 5, 11); ctx.lineTo(x, 16); ctx.lineTo(x - 5, 11);
      ctx.closePath(); ctx.fill();
    }

    // Playhead
    const px = xOf(clamp(curFrame, 0, n - 1));
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, ch); ctx.stroke();
  };

  const renderCriticPanel = (cs) => {
    if (!cs) {
      crVerdict.textContent = "NO DATA";
      crVerdict.className = "cet-badge";
      return;
    }
    const v = String(cs.verdict || "PASS");
    crVerdict.textContent = v;
    crVerdict.className = "cet-badge" + (v === "FAIL" ? " fail" : (v === "WARN" ? " warn" : ""));
    crStats.textContent = `Mean MAE: ${Number(cs.mean_gaze_mae_deg || 0).toFixed(1)}° · Max: ${Number(cs.max_gaze_err_deg || 0).toFixed(1)}° · Fails: ${cs.fail_count || 0}`;
    crBadChips.innerHTML = "";
    const bads = cs.bad_frames || [];
    if (bads.length === 0) {
      crBadChips.innerHTML = `<span style="font-size:10px;color:#d97b8b">All frames within tolerance ✓</span>`;
    } else {
      bads.slice(0, 18).forEach((bf) => {
        const c = document.createElement("button");
        c.type = "button"; c.className = "cet-m-bad-chip"; c.textContent = `F${bf}`;
        c.onclick = () => { curFrame = bf; syncModalUI(); requestPreview(); };
        crBadChips.appendChild(c);
      });
    }
  };

  const syncModalUI = () => {
    const nFrames = Math.max(1, session?.frame_count || 1);
    curFrame = clamp(curFrame, 0, nFrames - 1);
    fBadge.textContent = `F${curFrame} / ${nFrames - 1}`;
    const kKeys = Object.keys(state.keyframes);
    kfCount.textContent = `${kKeys.length} KF${kKeys.length === 1 ? "" : "s"}`;
    const curK = readCurKf();
    if (Array.isArray(curK.target_xy) && curK.target_xy.length >= 2) {
      pinBadge.textContent = `🎯 Pin: ${Math.round(curK.target_xy[0] * 100)}%, ${Math.round(curK.target_xy[1] * 100)}%`;
      pinBadge.className = "cet-badge warn";
    } else {
      pinBadge.textContent = "Pin: Off (click 🎯 to pin)";
      pinBadge.className = "cet-badge";
    }
    sTargetDepth.render(curK.target_depth ?? 1.0);
    mPad.render(curK.dyaw_deg || 0, curK.dpitch_deg || 0);
    sKfYaw.render(curK.dyaw_deg || 0);
    sKfPitch.render(curK.dpitch_deg || 0);
    const isConj = Boolean(wConj?.value ?? true);
    indRow.classList.toggle("cet-dim", isConj);
    sRYaw.render(curK.r_dyaw_deg || 0);
    sLYaw.render(curK.l_dyaw_deg || 0);
    sSq.render(curK.squint_add || 0);
    sWd.render(curK.wide_add || 0);
    sBr.render(curK.brow_add || 0);
    blinkBtns.forEach(({ val, btn }) => btn.classList.toggle("active", (curK.blink_mode || "auto") === val));
    interpBtns.forEach(({ val, btn }) => btn.classList.toggle("active", state.interp === val));
    drawTimeline();
  };

  const requestPreview = async () => {
    const seq = ++previewReqSeq;
    try {
      const resp = await api.fetchApi("/cinema_eyetrack/preview_edit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          node_id: String(node.id),
          frame_index: curFrame,
          layer: activeLayer,
          overrides_json: state,
          global_yaw_offset_deg: Number(wGYaw?.value || 0),
          global_pitch_offset_deg: Number(wGPitch?.value || 0),
          global_expression_gain: Number(wGGain?.value ?? 1.0),
          conjugate_override: Boolean(wConj?.value ?? true),
          render_preset: String(wPreset?.value || "inherit"),
          vae_patch_scale: Number(wVae?.value ?? 1.6),
          retarget_mode: String(wRetarget?.value || "delaunay_iris_warp"),
          critic_gaze_tol_deg: Number(wTolG?.value ?? 6.0),
          critic_blink_tol: Number(wTolB?.value ?? 0.30),
        }),
      });
      if (seq !== previewReqSeq) return;
      if (!resp.ok) {
        hud.textContent = "Run Queue Prompt once to populate eye tracking cache.";
        return;
      }
      const data = await resp.json();
      if (!data.ok) return;
      const img = new Image();
      img.onload = () => {
        if (seq !== previewReqSeq) return;
        viewCanvas.width = img.naturalWidth;
        viewCanvas.height = img.naturalHeight;
        viewCtx.drawImage(img, 0, 0);
      };
      img.src = `data:image/png;base64,${data.image_png_b64}`;
      hud.textContent = `F${data.frame_index} · Layer: ${data.layer} · Yaw ${data.yaw_world_deg >= 0 ? "+" : ""}${data.yaw_world_deg}° · Pitch ${data.pitch_world_deg >= 0 ? "+" : ""}${data.pitch_world_deg}° · Blink ${data.blink_score} (${data.ms}ms)`;
      if (data.prompt) prBox.textContent = data.prompt;
    } catch (err) {
      hud.textContent = `Preview error: ${err?.message || err}`;
    }
  };

  // Interactive on-canvas Drag Gaze OR 1:1 2D Look-At Target (x, y) Pinning
  let stageDrag = false;
  let dragStart = null;
  const applyTargetPinFromEvent = (e) => {
    const r = viewCanvas.getBoundingClientRect();
    if (r.width <= 1 || r.height <= 1) return;
    // Allow pinning slightly off-frame (-0.35..1.35) for off-screen co-actors/props!
    const nx = clamp((e.clientX - r.left) / r.width, -0.35, 1.35);
    const ny = clamp((e.clientY - r.top) / r.height, -0.35, 1.35);
    const k = ensureCurKf();
    k.target_xy = [Number(nx.toFixed(4)), Number(ny.toFixed(4))];
    if (!Number.isFinite(Number(k.target_depth))) k.target_depth = 1.0;
    syncModalUI();
    requestPreview();
  };
  stage.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    stageDrag = true;
    try { stage.setPointerCapture(e.pointerId); } catch {}
    if (stageTool === "pin_target") {
      applyTargetPinFromEvent(e);
      return;
    }
    const k = readCurKf();
    dragStart = { x: e.clientX, y: e.clientY, yaw: Number(k.dyaw_deg || 0), pitch: Number(k.dpitch_deg || 0) };
  });
  stage.addEventListener("pointermove", (e) => {
    if (!stageDrag) return;
    if (stageTool === "pin_target") {
      applyTargetPinFromEvent(e);
      return;
    }
    if (!dragStart) return;
    const dx = e.clientX - dragStart.x;
    const dy = e.clientY - dragStart.y;
    const k = ensureCurKf();
    // Drag right -> viewer right -> yaw decreases; drag up -> pitch increases
    k.dyaw_deg = clamp(Number((dragStart.yaw - dx * 0.16).toFixed(1)), -35, 35);
    k.dpitch_deg = clamp(Number((dragStart.pitch - dy * 0.14).toFixed(1)), -25, 25);
    syncModalUI();
    requestPreview();
  });
  const endStageDrag = (e) => {
    if (!stageDrag) return;
    stageDrag = false;
    dragStart = null;
    try { stage.releasePointerCapture(e.pointerId); } catch {}
  };
  stage.addEventListener("pointerup", endStageDrag);
  stage.addEventListener("pointercancel", endStageDrag);

  // Timeline scrubbing
  let tlDrag = false;
  const scrubFromEvent = (e) => {
    const r = tlCanvas.getBoundingClientRect();
    const n = Math.max(1, session?.frame_count || 1);
    const t = clamp((e.clientX - r.left - 10) / Math.max(1, r.width - 20), 0, 1);
    const nextF = Math.round(t * (n - 1));
    if (nextF !== curFrame) {
      curFrame = nextF;
      syncModalUI();
      requestPreview();
    }
  };
  tlCanvas.addEventListener("pointerdown", (e) => {
    tlDrag = true;
    try { tlCanvas.setPointerCapture(e.pointerId); } catch {}
    scrubFromEvent(e);
  });
  tlCanvas.addEventListener("pointermove", (e) => { if (tlDrag) scrubFromEvent(e); });
  tlCanvas.addEventListener("pointerup", (e) => { tlDrag = false; try { tlCanvas.releasePointerCapture(e.pointerId); } catch {} });

  setKfBtn.onclick = () => { ensureCurKf(); syncModalUI(); requestPreview(); };
  delKfBtn.onclick = () => { delete state.keyframes[String(curFrame)]; syncModalUI(); requestPreview(); };

  playBtn.onclick = () => {
    playing = !playing;
    playBtn.textContent = playing ? "⏸ Pause" : "▶ Play";
    if (playing) {
      const fps = Math.max(4, Math.min(30, Number(session?.summary?.fps || 12)));
      playTimer = setInterval(() => {
        const n = Math.max(1, session?.frame_count || 1);
        curFrame = (curFrame + 1) % n;
        syncModalUI();
        requestPreview();
      }, Math.round(1000 / fps));
    } else if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
    }
  };

  criticBtn.onclick = async () => {
    criticBtn.textContent = "⏳ Auditing...";
    try {
      const resp = await api.fetchApi("/cinema_eyetrack/run_critic", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          node_id: String(node.id),
          overrides_json: state,
          global_yaw_offset_deg: Number(wGYaw?.value || 0),
          global_pitch_offset_deg: Number(wGPitch?.value || 0),
          global_expression_gain: Number(wGGain?.value ?? 1.0),
          conjugate_override: Boolean(wConj?.value ?? true),
          critic_gaze_tol_deg: Number(wTolG?.value ?? 6.0),
          critic_blink_tol: Number(wTolB?.value ?? 0.30),
        }),
      });
      const data = await resp.json();
      if (data.ok) {
        if (session) {
          session.timeline = data.timeline;
          session.critic_summary = data.critic;
        }
        renderCriticPanel(data.critic);
        drawTimeline();
        requestPreview();
      }
    } finally {
      criticBtn.textContent = "⚡ Run Critic";
    }
  };

  const tlResizeObs = typeof ResizeObserver !== "undefined"
    ? new ResizeObserver(() => drawTimeline())
    : null;
  if (tlResizeObs) tlResizeObs.observe(tlCanvas);

  const closeModal = (commit) => {
    if (playTimer) clearInterval(playTimer);
    if (tlResizeObs) tlResizeObs.disconnect();
    document.removeEventListener("keydown", onKey);
    try { viewCanvas.width = 0; viewCanvas.height = 0; } catch {}
    try { tlCanvas.width = 0; tlCanvas.height = 0; } catch {}
    bg.remove();
    if (commit) {
      setWidgetValue(node, wFrame, curFrame);
      setWidgetValue(node, wOv, JSON.stringify(state));
      onDone?.();
    }
  };
  saveBtn.onclick = () => closeModal(true);

  const onKey = (e) => {
    if (e.key === "Escape") closeModal(true);
    else if (e.key === "ArrowRight") { curFrame++; syncModalUI(); requestPreview(); }
    else if (e.key === "ArrowLeft") { curFrame = Math.max(0, curFrame - 1); syncModalUI(); requestPreview(); }
    else if (e.key === " ") { e.preventDefault(); playBtn.click(); }
  };
  document.addEventListener("keydown", onKey);

  // Initial session load
  (async () => {
    try {
      const resp = await api.fetchApi(`/cinema_eyetrack/session_info?node_id=${encodeURIComponent(String(node.id))}`);
      const data = await resp.json();
      if (data.ok) {
        session = data;
        if (data.prompt) prBox.textContent = data.prompt;
        renderCriticPanel(data.critic_summary);
      }
    } catch {}
    syncModalUI();
    requestPreview();
  })();
}

// ---------------------------------------------------------------------------
// NODE 2 UI: CinemaEyeGazeEditorAndCritic
// ---------------------------------------------------------------------------
function buildEditorCriticPanel(node) {
  const getW = (name) => findWidget(node, name);
  const wFrame = getW("preview_frame_idx");
  const wGYaw = getW("global_yaw_offset_deg");
  const wGPitch = getW("global_pitch_offset_deg");
  const wGGain = getW("global_expression_gain");
  const wConj = getW("conjugate_override");
  const wPreset = getW("render_preset");
  const wVae = getW("vae_patch_scale");
  const wRetarget = getW("retarget_mode");
  const wTolG = getW("critic_gaze_tol_deg");
  const wTolB = getW("critic_blink_tol");
  const wOv = getW("overrides_json");

  [wFrame, wGYaw, wGPitch, wGGain, wConj, wPreset, wVae, wRetarget, wTolG, wTolB, wOv]
    .forEach(hideRealWidget);

  const root = document.createElement("div");
  root.className = "cet-root";
  let cardLayer = "debug";

  // Card 1: Session Banner + Live Thumbnail + Open Modal CTA
  const c1 = document.createElement("div");
  c1.className = "cet-card";

  const banner = document.createElement("div");
  banner.className = "cet-banner";
  const bannerTxt = document.createElement("span");
  bannerTxt.className = "cet-banner-txt";
  bannerTxt.textContent = "Run Queue Prompt or click Refresh";
  const refBtn = document.createElement("button");
  refBtn.type = "button";
  refBtn.className = "cet-refresh-btn";
  refBtn.textContent = "↻ Refresh";
  refBtn.title = "Selectively re-queue ONLY upstream tracking nodes feeding this Editor without triggering downstream samplers.";
  refBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
  refBtn.onclick = (e) => { e.stopPropagation(); queueUpstreamEyeRefresh(node, bannerTxt); };
  banner.append(bannerTxt, refBtn);

  const prevBox = document.createElement("div");
  prevBox.className = "cet-preview-box";
  const thumbCanvas = document.createElement("canvas");
  thumbCanvas.width = 320; thumbCanvas.height = 180;
  const thumbCtx = thumbCanvas.getContext("2d");
  const prevHint = document.createElement("span");
  prevHint.className = "cet-preview-hint";
  prevHint.textContent = "Click to Open Gaze Editor";
  prevBox.append(thumbCanvas, prevHint);

  const launchModal = () => openGazeEditorModal(node, {
    wFrame, wGYaw, wGPitch, wGGain, wConj, wPreset, wVae, wRetarget, wTolG, wTolB, wOv,
    initialLayer: cardLayer,
    onDone: () => { syncUI(); refreshCardThumb(); },
  });
  prevBox.addEventListener("pointerdown", (e) => e.stopPropagation());
  prevBox.onclick = (e) => { e.stopPropagation(); launchModal(); };

  const layerRow = document.createElement("div");
  layerRow.className = "cet-pills";
  const thumbLayerBtns = [
    { id: "debug", label: "Debug" },
    { id: "h3_driving", label: "H3 VAE" },
    { id: "retargeted", label: "Ref Eyes" },
    { id: "critic", label: "Critic" },
  ].map((o) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "cet-pill" + (o.id === cardLayer ? " active" : "");
    b.textContent = o.label;
    b.addEventListener("pointerdown", (e) => e.stopPropagation());
    b.onclick = (e) => {
      e.stopPropagation();
      cardLayer = o.id;
      thumbLayerBtns.forEach((x) => x.btn.classList.toggle("active", x.id === cardLayer));
      refreshCardThumb();
    };
    layerRow.appendChild(b);
    return { ...o, btn: b };
  });

  const ctaRow = document.createElement("div");
  ctaRow.className = "cet-row";
  const openBtn = document.createElement("button");
  openBtn.type = "button"; openBtn.className = "cet-btn primary"; openBtn.style.flex = "1";
  openBtn.textContent = "👁 Open Gaze Editor & Critic";
  openBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
  openBtn.onclick = (e) => { e.stopPropagation(); launchModal(); };
  const kfBadge = document.createElement("span");
  kfBadge.className = "cet-badge";
  kfBadge.textContent = "0 KFs";
  const verdBadge = document.createElement("span");
  verdBadge.className = "cet-badge";
  verdBadge.textContent = "READY";
  ctaRow.append(openBtn, kfBadge, verdBadge);

  c1.append(banner, prevBox, layerRow, ctaRow);

  // Card 2: Global Gaze Pad & Trim Sliders
  const c2 = document.createElement("div");
  c2.className = "cet-card";
  const c2Lbl = document.createElement("span");
  c2Lbl.className = "cet-label";
  c2Lbl.textContent = "Global Gaze Trim & Expression";

  const padHero = document.createElement("div");
  padHero.className = "cet-hero-row";
  const gPad = makeGazePad({
    maxYaw: 35, maxPitch: 25,
    getXY: () => [Number(wGYaw?.value || 0), Number(wGPitch?.value || 0)],
    onChange: (yaw, pitch) => {
      setWidgetValue(node, wGYaw, yaw);
      setWidgetValue(node, wGPitch, pitch);
      syncUI();
    },
  });
  const trimCol = document.createElement("div");
  trimCol.style.cssText = "flex:1; display:flex; flex-direction:column; gap:5px;";
  const sGYaw = makeScrubSlider({
    label: "Yaw Trim", min: -35, max: 35, step: 0.5, isInt: false,
    formatVal: (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(1)}°`,
    getVal: () => Number(wGYaw?.value || 0),
    onChange: (v) => { setWidgetValue(node, wGYaw, v); syncUI(); },
    tooltip: widgetTooltip(node, "global_yaw_offset_deg", wGYaw),
  });
  const sGPitch = makeScrubSlider({
    label: "Pitch Trim", min: -25, max: 25, step: 0.5, isInt: false,
    formatVal: (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(1)}°`,
    getVal: () => Number(wGPitch?.value || 0),
    onChange: (v) => { setWidgetValue(node, wGPitch, v); syncUI(); },
    tooltip: widgetTooltip(node, "global_pitch_offset_deg", wGPitch),
  });
  trimCol.append(sGYaw.el, sGPitch.el);
  padHero.append(gPad.el, trimCol);

  const gExprRow = document.createElement("div");
  gExprRow.className = "cet-grid2";
  const sGGain = makeScrubSlider({
    label: "Expr Gain", min: 0.0, max: 2.5, step: 0.05, isInt: false,
    formatVal: (v) => `${Number(v).toFixed(2)}×`,
    getVal: () => Number(wGGain?.value ?? 1.0),
    onChange: (v) => setWidgetValue(node, wGGain, v),
    tooltip: widgetTooltip(node, "global_expression_gain", wGGain),
  });
  const conjChip = makeToggleChip("Conjugate Lock", () => {
    setWidgetValue(node, wConj, !Boolean(wConj?.value));
    syncUI();
  }, widgetTooltip(node, "conjugate_override", wConj));
  gExprRow.append(sGGain.el, conjChip);
  c2.append(c2Lbl, padHero, gExprRow);

  // Card 3: Closed-Loop Swap Critic Thresholds
  const c3 = document.createElement("div");
  c3.className = "cet-card";
  const c3Lbl = document.createElement("span");
  c3Lbl.className = "cet-label";
  c3Lbl.textContent = "Closed-Loop Swap Critic Tolerance";
  const gTol = document.createElement("div");
  gTol.className = "cet-grid2";
  const sTolG = makeScrubSlider({
    label: "Gaze Tol", min: 1.0, max: 20.0, hardMin: 1.0, hardMax: 25.0, step: 0.5, isInt: false,
    formatVal: (v) => `${Number(v).toFixed(1)}°`,
    getVal: () => Number(wTolG?.value ?? 6.0),
    onChange: (v) => setWidgetValue(node, wTolG, v),
    tooltip: widgetTooltip(node, "critic_gaze_tol_deg", wTolG),
  });
  const sTolB = makeScrubSlider({
    label: "Blink Tol", min: 0.05, max: 0.80, step: 0.05, isInt: false,
    formatVal: (v) => Number(v).toFixed(2),
    getVal: () => Number(wTolB?.value ?? 0.30),
    onChange: (v) => setWidgetValue(node, wTolB, v),
    tooltip: widgetTooltip(node, "critic_blink_tol", wTolB),
  });
  gTol.append(sTolG.el, sTolB.el);
  c3.append(c3Lbl, gTol);

  // Collapsible Render & Keyframe Reset Drawer
  let advOpen = false;
  const advHead = document.createElement("div");
  advHead.className = "cet-drawer-head";
  advHead.innerHTML = `<span>▸ Render Override & Reset</span><span style="opacity:0.7">Preset · Scale</span>`;
  const advBody = document.createElement("div");
  advBody.className = "cet-drawer-body hidden";

  const sVae = makeScrubSlider({
    label: "VAE Scale", min: 0.5, max: 3.5, hardMin: 0.5, hardMax: 4.0, step: 0.1, isInt: false,
    formatVal: (v) => `${Number(v).toFixed(1)}×`,
    getVal: () => Number(wVae?.value ?? 1.6),
    onChange: (v) => setWidgetValue(node, wVae, v),
  });
  const clearKfBtn = document.createElement("button");
  clearKfBtn.type = "button"; clearKfBtn.className = "cet-btn danger";
  clearKfBtn.textContent = "Clear All Keyframes";
  clearKfBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
  clearKfBtn.onclick = (e) => {
    e.stopPropagation();
    setWidgetValue(node, wOv, "{}");
    syncUI();
  };
  advBody.append(sVae.el, clearKfBtn);

  advHead.addEventListener("pointerdown", (e) => e.stopPropagation());
  advHead.onclick = (e) => {
    e.stopPropagation();
    advOpen = !advOpen;
    advBody.classList.toggle("hidden", !advOpen);
    advHead.firstElementChild.textContent = `${advOpen ? "▾" : "▸"} Render Override & Reset`;
    node.setSize([node.size[0], advOpen ? 610 : 545]);
  };

  root.append(c1, c2, c3, advHead, advBody);

  const drawPlaceholder = (msg) => {
    thumbCtx.fillStyle = "#070608";
    thumbCtx.fillRect(0, 0, thumbCanvas.width, thumbCanvas.height);
    thumbCtx.fillStyle = "#75666c";
    thumbCtx.font = "600 11px Inter, sans-serif";
    thumbCtx.textAlign = "center";
    thumbCtx.fillText(msg, thumbCanvas.width / 2, thumbCanvas.height / 2);
  };

  const refreshCardThumb = async () => {
    try {
      const infoResp = await api.fetchApi(`/cinema_eyetrack/session_info?node_id=${encodeURIComponent(String(node.id))}`);
      if (!infoResp.ok) {
        drawPlaceholder("Queue Prompt once to cache eye track");
        return;
      }
      const info = await infoResp.json();
      if (!info.ok) return;
      bannerTxt.textContent = `${info.frame_count}f · ${info.width}×${info.height} · ${info.summary?.engine_mode || "MP"}`;
      if (info.critic_summary) {
        const v = String(info.critic_summary.verdict || "PASS");
        verdBadge.textContent = `${v} (${info.critic_summary.mean_gaze_mae_deg ?? 0}°)`;
        verdBadge.className = "cet-badge" + (v === "FAIL" ? " fail" : (v === "WARN" ? " warn" : ""));
      }
      const fi = Math.max(0, Math.min(Math.round(Number(wFrame?.value || 0)), info.frame_count - 1));
      const img = new Image();
      img.onload = () => {
        thumbCanvas.width = img.naturalWidth;
        thumbCanvas.height = img.naturalHeight;
        thumbCtx.drawImage(img, 0, 0);
      };
      img.src = `/cinema_eyetrack/frame?node_id=${encodeURIComponent(String(node.id))}&index=${fi}&layer=${encodeURIComponent(cardLayer)}&_t=${Date.now()}`;
    } catch {
      drawPlaceholder("Waiting for cached session...");
    }
  };

  // Auto-refresh thumbnail when node finishes executing in ComfyUI
  const origExecuted = node.onExecuted;
  node.onExecuted = function () {
    const r = origExecuted?.apply(this, arguments);
    refreshCardThumb();
    return r;
  };

  const DEFAULTS = {
    preview_frame_idx: 0,
    global_yaw_offset_deg: 0.0,
    global_pitch_offset_deg: 0.0,
    global_expression_gain: 1.0,
    conjugate_override: true,
    render_preset: "inherit",
    vae_patch_scale: 1.6,
    retarget_mode: "delaunay_iris_warp",
    critic_gaze_tol_deg: 6.0,
    critic_blink_tol: 0.30,
    overrides_json: "{}",
  };

  const syncUI = () => {
    sanitizeWidgets(node, DEFAULTS);
    const y = Number(wGYaw?.value || 0);
    const p = Number(wGPitch?.value || 0);
    gPad.render(y, p);
    sGYaw.render(y);
    sGPitch.render(p);
    sGGain.render(wGGain?.value);
    conjChip.classList.toggle("on", Boolean(wConj?.value ?? true));
    sTolG.render(wTolG?.value);
    sTolB.render(wTolB?.value);
    sVae.render(wVae?.value);
    try {
      const ov = JSON.parse(String(wOv?.value || "{}"));
      const cnt = Object.keys(ov?.keyframes || {}).length;
      kfBadge.textContent = `${cnt} KF${cnt === 1 ? "" : "s"}`;
    } catch {
      kfBadge.textContent = "0 KFs";
    }
  };

  drawPlaceholder("Queue Prompt once to cache eye track");
  return { root, syncUI, minHeight: 540 };
}

// ---------------------------------------------------------------------------
// Register ComfyUI Extension
// ---------------------------------------------------------------------------
const _CET_LAZY_NODES = new Set([
  "CinemaEyeGazeTracker",
  "CinemaEyeGazeEditorAndCritic",
]);

app.registerExtension({
  name: "CinemaEyeTrack.AusBossUI.Suite",

  async setup() {
    if (app && typeof app.graphToPrompt === "function" && !app._cetWiredOutputsHooked) {
      app._cetWiredOutputsHooked = true;
      const origGtp = app.graphToPrompt.bind(app);
      app.graphToPrompt = async function (...args) {
        try {
          const all = app?.graph?._nodes || app?.graph?.nodes || [];
          for (const n of all) {
            const t = String(n?.comfyClass || n?.type || "");
            if (_CET_LAZY_NODES.has(t)) syncWiredOutputsWidget(n);
          }
        } catch {}
        return await origGtp(...args);
      };
    }
  },

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name === "CinemaEyeGazeTracker") {
      attachAusBossTheme(nodeType, buildTrackerPanel, [385, 475]);
    } else if (nodeData.name === "CinemaEyeGazeEditorAndCritic") {
      attachAusBossTheme(nodeType, buildEditorCriticPanel, [395, 595]);
    }
  },
});
