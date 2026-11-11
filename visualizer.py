"""Interactive web-based and standalone HTML visualizer for NewtonWars bot.

Visualizes:
1. Battlefield (1885 x 1060 units) with players and shot origins.
2. Inferred planet positions, radii, and calculated masses.
3. Gravitational force vector field and gravity confidence map.
4. Shot trajectories over time: launch angles, speeds, lateral misses,
   direct hits, obstacle impacts, and feedback corrections.
"""

from __future__ import annotations

import http.server
import json
import math
import queue
import socketserver
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from gravity import GravityField, PlanetRegion, Point
from strategy import PLAYER_RADIUS, AimContext, ShotPlan


@dataclass(slots=True)
class VizShot:
    index: int
    speed: float
    angle: float
    mode: str
    origin_x: float
    origin_y: float
    target_x: float
    target_y: float
    path: list[tuple[float, float]]
    miss: float | None = None
    hit: bool = False
    crashed: bool = False
    correction: str | None = None
    slingshots: int = 0


@dataclass(slots=True)
class VizOpponentShot:
    player_id: int
    speed: float
    angle: float
    path: list[tuple[float, float]]


@dataclass(slots=True)
class VizDeath:
    player_id: int
    old_x: float
    old_y: float
    new_x: float
    new_y: float
    timestamp: float


@dataclass(slots=True)
class VizPlanet:
    x: float
    y: float
    mass: float
    radius: float
    paths: int
    intersections: int
    hits: int = 0
    contacts: list[tuple[float, float]] = field(default_factory=list)


@dataclass(slots=True)
class VizState:
    round_id: int = 1
    timestamp: float = 0.0
    own_id: int | None = None
    players: list[dict[str, Any]] = field(default_factory=list)
    planets: list[VizPlanet] = field(default_factory=list)
    impacts: list[tuple[float, float]] = field(default_factory=list)
    gravity_cells: list[tuple[float, float, float, float, float]] = field(default_factory=list)
    shots: list[VizShot] = field(default_factory=list)
    opponent_shots: list[VizOpponentShot] = field(default_factory=list)
    deaths: list[VizDeath] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NewtonWars Bot Visualizer</title>
<style>
  :root {
    --bg-color: #0b0f19;
    --panel-bg: #111827;
    --panel-border: #1f2937;
    --text-primary: #f3f4f6;
    --text-secondary: #9ca3af;
    --accent-blue: #38bdf8;
    --accent-green: #34d399;
    --accent-red: #f87171;
    --accent-yellow: #fbbf24;
    --accent-purple: #c084fc;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background-color: var(--bg-color);
    color: var(--text-primary);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
  }
  header {
    background-color: var(--panel-bg);
    border-bottom: 1px solid var(--panel-border);
    padding: 10px 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-shrink: 0;
  }
  header h1 {
    flex-shrink: 0;
    white-space: nowrap;
    margin-right: 16px;
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    color: var(--accent-blue);
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .stats-bar {
    display: flex;
    flex-wrap: wrap;
    justify-content: flex-end;
    gap: 8px 16px;
    font-size: 0.85rem;
    color: var(--text-secondary);
    min-width: 0;
  }
  .stat-badge {
    background: #1f2937;
    padding: 3px 10px;
    border-radius: 4px;
    border: 1px solid #374151;
    white-space: nowrap;
  }
  .stat-badge span { color: var(--text-primary); font-weight: 600; }
  main {
    display: flex;
    flex: 1;
    min-height: 0;
    overflow: hidden;
  }
  .canvas-container {
    flex: 1 1 auto;
    min-width: 0;
    min-height: 0;
    background: #000;
    position: relative;
    overflow: hidden;
  }
  canvas {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    display: block;
    cursor: crosshair;
  }
  .controls-bar {
    position: absolute;
    bottom: 12px;
    left: 50%;
    transform: translateX(-50%);
    background: rgba(17, 24, 39, 0.85);
    backdrop-filter: blur(8px);
    border: 1px solid var(--panel-border);
    padding: 8px 16px;
    border-radius: 8px;
    display: flex;
    align-items: center;
    gap: 12px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.5);
    z-index: 10;
  }
  .controls-bar button {
    background: #374151;
    color: var(--text-primary);
    border: none;
    padding: 6px 12px;
    border-radius: 4px;
    cursor: pointer;
    font-size: 0.8rem;
    font-weight: 500;
  }
  .controls-bar button:hover { background: #4b5563; }
  .controls-bar input[type="range"] {
    width: 220px;
    accent-color: var(--accent-blue);
  }
  .sidebar {
    width: 320px;
    flex: 0 0 320px;
    min-height: 0;
    background: var(--panel-bg);
    border-left: 1px solid var(--panel-border);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .tabs {
    display: flex;
    border-bottom: 1px solid var(--panel-border);
  }
  .tab {
    flex: 1;
    padding: 10px;
    text-align: center;
    font-size: 0.85rem;
    cursor: pointer;
    color: var(--text-secondary);
    background: transparent;
    border: none;
    font-weight: 600;
  }
  .tab.active {
    color: var(--accent-blue);
    border-bottom: 2px solid var(--accent-blue);
    background: rgba(56, 189, 248, 0.05);
  }
  .tab-content {
    flex: 1;
    overflow-y: auto;
    padding: 12px;
  }
  .layer-toggle {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 0;
    border-bottom: 1px solid #1f2937;
    font-size: 0.85rem;
  }
  .layer-toggle input { cursor: pointer; }
  .shot-card {
    background: #1f2937;
    border: 1px solid #374151;
    border-radius: 6px;
    padding: 8px 12px;
    margin-bottom: 8px;
    font-size: 0.8rem;
    cursor: pointer;
    transition: border-color 0.15s;
  }
  .shot-card:hover { border-color: var(--accent-blue); }
  .shot-card.active { border-color: var(--accent-green); background: #13271f; }
  .shot-header { display: flex; justify-content: space-between; font-weight: 600; margin-bottom: 4px; }
  .shot-meta { color: var(--text-secondary); display: flex; gap: 8px; font-size: 0.75rem; }
  .badge-hit { color: var(--accent-green); font-weight: 700; }
  .badge-crash { color: var(--accent-red); font-weight: 700; }
  .hover-tooltip {
    position: absolute;
    background: rgba(17, 24, 39, 0.95);
    border: 1px solid var(--panel-border);
    padding: 6px 10px;
    border-radius: 4px;
    font-size: 0.75rem;
    pointer-events: none;
    display: none;
    z-index: 20;
    box-shadow: 0 4px 12px rgba(0,0,0,0.5);
  }
</style>
</head>
<body>
<header>
  <h1>&#x1F30C; NewtonWars Tactical Visualizer</h1>
  <div class="stats-bar">
    <div class="stat-badge">Round: <span id="stat-round">1</span></div>
    <div class="stat-badge">Planets: <span id="stat-planets">0</span></div>
    <div class="stat-badge">Mapped Cells: <span id="stat-cells">0</span></div>
    <div class="stat-badge">Shots Fired: <span id="stat-shots">0</span></div>
    <div class="stat-badge">Kills: <span id="stat-kills" style="color:var(--accent-green)">0</span></div>
  </div>
</header>
<main>
  <div class="canvas-container">
    <canvas id="arena"></canvas>
    <div id="tooltip" class="hover-tooltip"></div>
    <div class="controls-bar">
      <button id="btn-play">Pause</button>
      <button id="btn-prev">&#x25C0;</button>
      <input type="range" id="shot-slider" min="0" max="0" value="0">
      <button id="btn-next">&#x25B6;</button>
      <button id="btn-live">Live</button>
      <span id="slider-label" style="font-size:0.8rem; color:var(--text-secondary); min-width:60px;">0 / 0</span>
    </div>
  </div>
  <div class="sidebar">
    <div class="tabs">
      <button class="tab active" data-tab="shots">Shots</button>
      <button class="tab" data-tab="gravity">Gravity & Planets</button>
      <button class="tab" data-tab="layers">Layers</button>
    </div>
    <div id="tab-shots" class="tab-content">
      <div id="shot-list"></div>
    </div>
    <div id="tab-gravity" class="tab-content" style="display:none;">
      <h3 style="font-size:0.85rem; margin-bottom:8px; color:var(--accent-blue)">Discovered Planets</h3>
      <div id="planet-list" style="margin-bottom:16px;"></div>
      <h3 style="font-size:0.85rem; margin-bottom:8px; color:var(--accent-yellow)">Impact Obstacles</h3>
      <div id="impact-list"></div>
    </div>
    <div id="tab-layers" class="tab-content" style="display:none;">
      <div class="layer-toggle">
        <span>Gravity Vector Field</span>
        <input type="checkbox" id="layer-vectors" checked>
      </div>
      <div class="layer-toggle">
        <span>Gravity Force Heatmap</span>
        <input type="checkbox" id="layer-heatmap" checked>
      </div>
      <div class="layer-toggle">
        <span>Discovered Planets (R & M)</span>
        <input type="checkbox" id="layer-planets" checked>
      </div>
      <div class="layer-toggle">
        <span>Impact Surface Contacts</span>
        <input type="checkbox" id="layer-impacts" checked>
      </div>
      <div class="layer-toggle">
        <span>Own Shot Trajectories</span>
        <input type="checkbox" id="layer-own-shots" checked>
      </div>
      <div class="layer-toggle">
        <span>Opponent Shot Trajectories</span>
        <input type="checkbox" id="layer-opponent-shots" checked>
      </div>
      <div class="layer-toggle">
        <span>All Historical Shots</span>
        <input type="checkbox" id="layer-all-shots" checked>
      </div>
      <div class="layer-toggle">
        <span>Opponent Player Names</span>
        <input type="checkbox" id="layer-names" checked>
      </div>
    </div>
  </div>
</main>

<script id="embedded-state" type="application/json">
__STATE_JSON__
</script>

<script>
  const ARENA_W = 1885.0;
  const ARENA_H = 1060.0;

  let state = {
    round_id: 1,
    players: [],
    planets: [],
    impacts: [],
    gravity_cells: [],
    shots: [],
    opponent_shots: [],
    deaths: [],
    stats: {}
  };

  const canvas = document.getElementById('arena');
  const ctx = canvas.getContext('2d');
  const tooltip = document.getElementById('tooltip');

  let currentShotIndex = -1;
  let isLive = true;
  let isPlaying = true;
  let playInterval = null;

  // Layer toggles
  const layers = {
    vectors: true,
    heatmap: true,
    planets: true,
    impacts: true,
    ownShots: true,
    opponentShots: true,
    allShots: true,
    names: true,
  };

  function loadEmbeddedState() {
    try {
      const raw = document.getElementById('embedded-state').textContent.trim();
      if (raw && raw !== '__STATE_JSON__') {
        state = JSON.parse(raw);
        onStateUpdated();
      }
    } catch (e) {
      console.warn("Could not parse embedded state", e);
    }
  }

  async function fetchLiveState() {
    try {
      const resp = await fetch('/api/state');
      if (resp.ok) {
        state = await resp.json();
        onStateUpdated();
      }
    } catch (e) {
      // Offline mode or file:// URL
    }
  }

  function onStateUpdated() {
    document.getElementById('stat-round').textContent = state.round_id || 1;
    document.getElementById('stat-planets').textContent = (state.planets || []).length;
    document.getElementById('stat-cells').textContent = (state.gravity_cells || []).length;
    document.getElementById('stat-shots').textContent = (state.shots || []).length;
    document.getElementById('stat-kills').textContent = state.stats?.kills || 0;

    const slider = document.getElementById('shot-slider');
    const totalShots = (state.shots || []).length;
    slider.max = Math.max(0, totalShots - 1);
    if (isLive || currentShotIndex < 0 || currentShotIndex >= totalShots) {
      currentShotIndex = totalShots - 1;
      slider.value = currentShotIndex;
    }
    updateSliderLabel();
    updateSidebar();
    render();
  }

  function updateSliderLabel() {
    const total = (state.shots || []).length;
    const cur = currentShotIndex >= 0 ? currentShotIndex + 1 : 0;
    document.getElementById('slider-label').textContent = `${cur} / ${total}`;
  }

  function updateSidebar() {
    const list = document.getElementById('shot-list');
    list.innerHTML = '';
    const shots = state.shots || [];
    for (let i = shots.length - 1; i >= 0; i--) {
      const s = shots[i];
      const card = document.createElement('div');
      card.className = 'shot-card' + (i === currentShotIndex ? ' active' : '');
      const badge = s.hit ? '<span class="badge-hit">HIT!</span>' : (s.crashed ? '<span class="badge-crash">CRASH</span>' : (s.miss !== null ? `miss ${s.miss.toFixed(1)}` : ''));
      card.innerHTML = `
        <div class="shot-header">
          <span>#${s.index + 1} &bull; ${s.mode}</span>
          ${badge}
        </div>
        <div class="shot-meta">
          <span>v=${s.speed.toFixed(1)}</span>
          <span>&theta;=${s.angle.toFixed(2)}&deg;</span>
          ${s.correction ? `<span style="color:var(--accent-yellow)">${s.correction}</span>` : ''}
        </div>
      `;
      card.onclick = () => {
        currentShotIndex = i;
        isLive = false;
        document.getElementById('shot-slider').value = i;
        updateSliderLabel();
        updateSidebar();
        render();
      };
      list.appendChild(card);
    }

    // Planets list
    const pList = document.getElementById('planet-list');
    pList.innerHTML = '';
    (state.planets || []).forEach((p, idx) => {
      const div = document.createElement('div');
      div.style.cssText = 'padding:6px 0; border-bottom:1px solid #1f2937; font-size:0.8rem;';
      div.innerHTML = `
        <div style="font-weight:600; color:var(--accent-blue)">Planet #${idx + 1} at (${p.x.toFixed(0)}, ${p.y.toFixed(0)})</div>
        <div style="color:var(--text-secondary); font-size:0.75rem;">Radius: ${p.radius.toFixed(1)}u &bull; Mass: ${p.mass.toFixed(0)} &bull; ${p.paths} paths</div>
      `;
      pList.appendChild(div);
    });

    // Impacts list
    const iList = document.getElementById('impact-list');
    iList.innerHTML = '';
    (state.impacts || []).forEach((imp, idx) => {
      const div = document.createElement('div');
      div.style.cssText = 'padding:4px 0; font-size:0.75rem; color:var(--accent-yellow);';
      div.textContent = `#${idx + 1}: Crash at (${imp[0].toFixed(0)}, ${imp[1].toFixed(0)})`;
      iList.appendChild(div);
    });
  }

  function resizeCanvas() {
    // Size the backing store from the container box (not the canvas itself) so the
    // pixel buffer can never feed back into the layout and push the board off-screen.
    const box = canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.floor(box.width * dpr));
    const h = Math.max(1, Math.floor(box.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    render();
  }

  window.addEventListener('resize', resizeCanvas);
  if (window.ResizeObserver) {
    new ResizeObserver(resizeCanvas).observe(canvas.parentElement);
  }

  function viewTransform() {
    // Fit the whole 1885x1060 arena with a small margin, keeping the bottom strip
    // free for the floating playback controls so no part of the board is hidden.
    const dpr = window.devicePixelRatio || 1;
    const pad = 8 * dpr;
    const bottomReserve = 64 * dpr;
    const availW = Math.max(1, canvas.width - 2 * pad);
    const availH = Math.max(1, canvas.height - pad - bottomReserve);
    const scale = Math.min(availW / ARENA_W, availH / ARENA_H);
    const offsetX = (canvas.width - ARENA_W * scale) / 2;
    const offsetY = pad + (availH - ARENA_H * scale) / 2;
    return { scale, offsetX, offsetY };
  }

  function worldToScreen(wx, wy) {
    const t = viewTransform();
    return {
      x: t.offsetX + wx * t.scale,
      y: t.offsetY + wy * t.scale,
      scale: t.scale,
    };
  }

  function screenToWorld(sx, sy) {
    const t = viewTransform();
    return {
      x: (sx - t.offsetX) / t.scale,
      y: (sy - t.offsetY) / t.scale,
    };
  }

  function render() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Draw arena background & bounds
    const p0 = worldToScreen(0, 0);
    const p1 = worldToScreen(ARENA_W, ARENA_H);
    const aw = p1.x - p0.x;
    const ah = p1.y - p0.y;

    ctx.fillStyle = '#060a12';
    ctx.fillRect(p0.x, p0.y, aw, ah);

    // Arena border
    ctx.strokeStyle = '#1e293b';
    ctx.lineWidth = 2;
    ctx.strokeRect(p0.x, p0.y, aw, ah);

    // Grid lines
    ctx.strokeStyle = 'rgba(30, 41, 59, 0.4)';
    ctx.lineWidth = 1;
    for (let gx = 200; gx < ARENA_W; gx += 200) {
      const sp = worldToScreen(gx, 0);
      ctx.beginPath();
      ctx.moveTo(sp.x, p0.y);
      ctx.lineTo(sp.x, p0.y + ah);
      ctx.stroke();
    }
    for (let gy = 200; gy < ARENA_H; gy += 200) {
      const sp = worldToScreen(0, gy);
      ctx.beginPath();
      ctx.moveTo(p0.x, sp.y);
      ctx.lineTo(p0.x + aw, sp.y);
      ctx.stroke();
    }

    // 1. Gravity Force Heatmap
    if (layers.heatmap && state.gravity_cells && state.gravity_cells.length > 0) {
      state.gravity_cells.forEach(c => {
        const [gx, gy, ax, ay, conf] = c;
        const mag = Math.hypot(ax, ay);
        if (mag > 0.02) {
          const sp = worldToScreen(gx, gy);
          const rad = 25 * sp.scale;
          const grad = ctx.createRadialGradient(sp.x, sp.y, 0, sp.x, sp.y, rad);
          const alpha = Math.min(0.4, (mag / 1.5) * conf);
          grad.addColorStop(0, `rgba(56, 189, 248, ${alpha})`);
          grad.addColorStop(1, 'rgba(56, 189, 248, 0)');
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(sp.x, sp.y, rad, 0, Math.PI * 2);
          ctx.fill();
        }
      });
    }

    // 2. Gravity Vector Field
    if (layers.vectors && state.gravity_cells && state.gravity_cells.length > 0) {
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.6)';
      ctx.lineWidth = 1.5;
      state.gravity_cells.forEach(c => {
        const [gx, gy, ax, ay, conf] = c;
        const mag = Math.hypot(ax, ay);
        if (mag > 0.03 && conf > 0.15) {
          const sp = worldToScreen(gx, gy);
          const len = Math.min(22, Math.max(6, mag * 18)) * sp.scale;
          const dx = (ax / mag) * len;
          const dy = (ay / mag) * len;

          ctx.beginPath();
          ctx.moveTo(sp.x, sp.y);
          ctx.lineTo(sp.x + dx, sp.y + dy);
          ctx.stroke();

          // Arrow tip
          const tipLen = 3 * sp.scale;
          const angle = Math.atan2(dy, dx);
          ctx.beginPath();
          ctx.moveTo(sp.x + dx, sp.y + dy);
          ctx.lineTo(sp.x + dx - tipLen * Math.cos(angle - Math.PI / 6), sp.y + dy - tipLen * Math.sin(angle - Math.PI / 6));
          ctx.moveTo(sp.x + dx, sp.y + dy);
          ctx.lineTo(sp.x + dx - tipLen * Math.cos(angle + Math.PI / 6), sp.y + dy - tipLen * Math.sin(angle + Math.PI / 6));
          ctx.stroke();
        }
      });
    }

    // 3. Inferred Planets
    if (layers.planets && state.planets) {
      state.planets.forEach(p => {
        const sp = worldToScreen(p.x, p.y);
        const sr = p.radius * sp.scale;

        // Atmosphere glow
        const glow = ctx.createRadialGradient(sp.x, sp.y, sr * 0.8, sp.x, sp.y, sr * 2.2);
        glow.addColorStop(0, 'rgba(56, 189, 248, 0.35)');
        glow.addColorStop(1, 'rgba(56, 189, 248, 0)');
        ctx.fillStyle = glow;
        ctx.beginPath();
        ctx.arc(sp.x, sp.y, sr * 2.2, 0, Math.PI * 2);
        ctx.fill();

        // Planet body
        const grad = ctx.createRadialGradient(sp.x - sr * 0.3, sp.y - sr * 0.3, sr * 0.1, sp.x, sp.y, sr);
        grad.addColorStop(0, '#38bdf8');
        grad.addColorStop(1, '#0369a1');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(sp.x, sp.y, sr, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = '#7dd3fc';
        ctx.lineWidth = 1.5;
        ctx.stroke();

        // Label
        ctx.fillStyle = '#f3f4f6';
        ctx.font = `${Math.max(10, 11 * sp.scale)}px sans-serif`;
        ctx.textAlign = 'center';
        ctx.fillText(`M=${p.mass.toFixed(0)}`, sp.x, sp.y + sr + 14 * sp.scale);
      });
    }

    // 4. Impact Surface Contacts
    if (layers.impacts && state.impacts) {
      state.impacts.forEach(imp => {
        const sp = worldToScreen(imp[0], imp[1]);
        const size = 4.0 * sp.scale;

        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(sp.x - size, sp.y - size);
        ctx.lineTo(sp.x + size, sp.y + size);
        ctx.moveTo(sp.x + size, sp.y - size);
        ctx.lineTo(sp.x - size, sp.y + size);
        ctx.stroke();

        ctx.fillStyle = 'rgba(239, 68, 68, 0.3)';
        ctx.beginPath();
        ctx.arc(sp.x, sp.y, size * 1.5, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    // 5. Opponent Shot Trajectories
    if (layers.opponentShots && state.opponent_shots && state.opponent_shots.length > 0) {
      const OPP_COLORS = ['#f97316', '#06b6d4', '#a855f7', '#eab308', '#ec4899', '#14b8a6', '#6366f1', '#84cc16'];
      state.opponent_shots.forEach(s => {
        if (!s.path || s.path.length < 2) return;
        const color = OPP_COLORS[(s.player_id || 0) % OPP_COLORS.length];
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.45;
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 4]);

        ctx.beginPath();
        const start = worldToScreen(s.path[0][0], s.path[0][1]);
        ctx.moveTo(start.x, start.y);
        for (let ptIdx = 1; ptIdx < s.path.length; ptIdx++) {
          const pt = worldToScreen(s.path[ptIdx][0], s.path[ptIdx][1]);
          ctx.lineTo(pt.x, pt.y);
        }
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.globalAlpha = 1.0;
      });
    }

    // 6. Own Shot Trajectories
    if (layers.ownShots && state.shots && state.shots.length > 0) {
      const shotsToDraw = layers.allShots ? state.shots.slice(0, currentShotIndex + 1) : (currentShotIndex >= 0 ? [state.shots[currentShotIndex]] : []);
      shotsToDraw.forEach((s, idx) => {
        if (!s.path || s.path.length < 2) return;
        const isCurrent = (idx === currentShotIndex || (!layers.allShots && idx === 0));

        ctx.strokeStyle = isCurrent ? '#34d399' : (s.hit ? 'rgba(251, 191, 36, 0.7)' : 'rgba(156, 163, 175, 0.25)');
        ctx.lineWidth = isCurrent ? 2.5 : 1.2;

        ctx.beginPath();
        const start = worldToScreen(s.path[0][0], s.path[0][1]);
        ctx.moveTo(start.x, start.y);
        for (let ptIdx = 1; ptIdx < s.path.length; ptIdx++) {
          const pt = worldToScreen(s.path[ptIdx][0], s.path[ptIdx][1]);
          ctx.lineTo(pt.x, pt.y);
        }
        ctx.stroke();

        // Hit marker
        if (s.hit && isCurrent) {
          const end = worldToScreen(s.path[s.path.length - 1][0], s.path[s.path.length - 1][1]);
          ctx.strokeStyle = '#fbbf24';
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(end.x, end.y, 8 * end.scale, 0, Math.PI * 2);
          ctx.stroke();
        }
      });
    }

    // 7. Recent Deaths
    if (state.deaths && state.deaths.length > 0) {
      const now = Date.now() / 1000;
      state.deaths.forEach(d => {
        const age = now - (d.timestamp || now);
        if (age < 30) {
          const alpha = Math.max(0.1, 1.0 - age / 30);
          const sp = worldToScreen(d.old_x, d.old_y);
          ctx.strokeStyle = `rgba(239, 68, 68, ${alpha * 0.7})`;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(sp.x, sp.y, (8 + age * 0.5) * sp.scale, 0, Math.PI * 2);
          ctx.stroke();

          ctx.fillStyle = `rgba(239, 68, 68, ${alpha * 0.9})`;
          ctx.font = `${Math.max(9, 10 * sp.scale)}px sans-serif`;
          ctx.textAlign = 'center';
          ctx.fillText(`\u2020 P${d.player_id}`, sp.x, sp.y - 10 * sp.scale);
        }
      });
    }

    // 8. Players
    if (state.players) {
      state.players.forEach(p => {
        const sp = worldToScreen(p.x, p.y);
        const sr = 4.0 * sp.scale;

        ctx.fillStyle = p.is_own ? '#34d399' : '#f87171';
        ctx.beginPath();
        ctx.arc(sp.x, sp.y, sr, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = p.is_own ? '#a7f3d0' : '#fca5a5';
        ctx.lineWidth = 1.5;
        ctx.stroke();

        if (layers.names && p.name) {
          ctx.fillStyle = '#f3f4f6';
          ctx.font = `${Math.max(9, 10 * sp.scale)}px sans-serif`;
          ctx.textAlign = 'center';
          ctx.fillText(p.name, sp.x, sp.y - sr - 6 * sp.scale);
        }
      });
    }
  }

  // Mouse hover for tooltip
  canvas.addEventListener('mousemove', e => {
    const rect = canvas.getBoundingClientRect();
    const sx = (e.clientX - rect.left) * window.devicePixelRatio;
    const sy = (e.clientY - rect.top) * window.devicePixelRatio;
    const w = screenToWorld(sx, sy);

    if (w.x < 0 || w.x > ARENA_W || w.y < 0 || w.y > ARENA_H) {
      tooltip.style.display = 'none';
      return;
    }

    let nearestPlanet = null;
    let minPDist = Infinity;
    (state.planets || []).forEach(p => {
      const d = Math.hypot(p.x - w.x, p.y - w.y);
      if (d < p.radius + 20 && d < minPDist) {
        minPDist = d;
        nearestPlanet = p;
      }
    });

    let nearestCell = null;
    let minCDist = Infinity;
    (state.gravity_cells || []).forEach(c => {
      const d = Math.hypot(c[0] - w.x, c[1] - w.y);
      if (d < 40 && d < minCDist) {
        minCDist = d;
        nearestCell = c;
      }
    });

    let html = `<strong>Pos:</strong> (${w.x.toFixed(0)}, ${w.y.toFixed(0)})`;
    if (nearestPlanet) {
      html += `<br><span style="color:var(--accent-blue)">&bull; Planet:</span> M=${nearestPlanet.mass.toFixed(0)}, R=${nearestPlanet.radius.toFixed(1)}`;
    }
    if (nearestCell) {
      const mag = Math.hypot(nearestCell[2], nearestCell[3]);
      html += `<br><span style="color:var(--accent-yellow)">&bull; Grav:</span> |a|=${mag.toFixed(3)}, conf=${nearestCell[4].toFixed(2)}`;
    }

    tooltip.innerHTML = html;
    tooltip.style.left = `${e.clientX + 14}px`;
    tooltip.style.top = `${e.clientY + 14}px`;
    tooltip.style.display = 'block';
  });

  canvas.addEventListener('mouseleave', () => {
    tooltip.style.display = 'none';
  });

  // Controls
  const slider = document.getElementById('shot-slider');
  slider.addEventListener('input', e => {
    currentShotIndex = parseInt(e.target.value, 10);
    isLive = false;
    updateSliderLabel();
    updateSidebar();
    render();
  });

  document.getElementById('btn-prev').onclick = () => {
    if (currentShotIndex > 0) {
      currentShotIndex--;
      slider.value = currentShotIndex;
      isLive = false;
      updateSliderLabel();
      updateSidebar();
      render();
    }
  };

  document.getElementById('btn-next').onclick = () => {
    const total = (state.shots || []).length;
    if (currentShotIndex < total - 1) {
      currentShotIndex++;
      slider.value = currentShotIndex;
      isLive = false;
      updateSliderLabel();
      updateSidebar();
      render();
    }
  };

  document.getElementById('btn-live').onclick = () => {
    isLive = true;
    currentShotIndex = (state.shots || []).length - 1;
    slider.value = currentShotIndex;
    updateSliderLabel();
    updateSidebar();
    render();
  };

  document.getElementById('btn-play').onclick = () => {
    isPlaying = !isPlaying;
    document.getElementById('btn-play').textContent = isPlaying ? 'Pause' : 'Play';
  };

  // Tabs
  document.querySelectorAll('.tab').forEach(tab => {
    tab.onclick = () => {
      document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(c => c.style.display = 'none');
      tab.classList.add('active');
      document.getElementById(`tab-${tab.dataset.tab}`).style.display = 'block';
    };
  });

  // Layer switches
  document.getElementById('layer-vectors').onchange = e => { layers.vectors = e.target.checked; render(); };
  document.getElementById('layer-heatmap').onchange = e => { layers.heatmap = e.target.checked; render(); };
  document.getElementById('layer-planets').onchange = e => { layers.planets = e.target.checked; render(); };
  document.getElementById('layer-impacts').onchange = e => { layers.impacts = e.target.checked; render(); };
  document.getElementById('layer-own-shots').onchange = e => { layers.ownShots = e.target.checked; render(); };
  document.getElementById('layer-opponent-shots').onchange = e => { layers.opponentShots = e.target.checked; render(); };
  document.getElementById('layer-all-shots').onchange = e => { layers.allShots = e.target.checked; render(); };
  document.getElementById('layer-names').onchange = e => { layers.names = e.target.checked; render(); };

  // Init
  loadEmbeddedState();
  resizeCanvas();
  setInterval(fetchLiveState, 500);
</script>
</body>
</html>
"""


class VisualizerServer:
    """Multi-threaded background HTTP server delivering the live visualizer UI without keep-alive stalls."""

    def __init__(self, visualizer: BotVisualizer, host: str = "127.0.0.1", port: int = 8080):
        self.visualizer = visualizer
        self.host = host
        self.port = port
        self._server: socketserver.ThreadingTCPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> int:
        viz = self.visualizer

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:  # noqa: N802
                try:
                    if self.path in ("/", "/index.html"):
                        body = viz.get_cached_html_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(body)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(body)
                    elif self.path == "/api/state":
                        body = viz.get_cached_json_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json; charset=utf-8")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.send_header("Content-Length", str(len(body)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(body)
                    else:
                        self.send_response(404)
                        self.send_header("Connection", "close")
                        self.end_headers()
                except (BrokenPipeError, ConnectionResetError):
                    # Browser tab closed or refreshed while payload was writing
                    pass

            def handle(self) -> None:
                try:
                    super().handle()
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def finish(self) -> None:
                try:
                    super().finish()
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, format: str, *args: Any) -> None:
                pass

        class ThreadingServer(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        # Try designated port, or next free port if occupied
        port_to_try = self.port
        for offset in range(20):
            try:
                self._server = ThreadingServer((self.host, port_to_try + offset), Handler)
                self.port = port_to_try + offset
                break
            except OSError:
                continue

        if self._server is None:
            self._server = ThreadingServer((self.host, 0), Handler)
            self.port = self._server.server_address[1]

        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server = None


class BotVisualizer:
    """Manages visualizer state, HTML generation, and optional live streaming asynchronously."""

    def __init__(self, export_path: str | Path | None = None, live_server: bool = False, port: int = 8080):
        self.export_path = Path(export_path) if export_path else None
        self._queue: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        self.state = VizState()
        self._shot_dicts: list[dict[str, Any]] = []
        self._opp_shot_dicts: list[dict[str, Any]] = []
        self._death_dicts: list[dict[str, Any]] = []
        self._planet_dicts: list[dict[str, Any]] = []
        self._stats: dict[str, Any] = {}
        self._round_id = 1
        self._own_id: int | None = None
        self._players: list[dict[str, Any]] = []
        self._impacts: list[tuple[float, float]] = []
        self._gravity_cells: list[tuple[float, float, float, float, float]] = []

        self._cached_json_bytes: bytes = b"{}"
        self._cached_html_bytes: bytes = b""
        self._update_cached_state()

        self._stop_event = threading.Event()
        self._worker_thread = threading.Thread(target=self._worker, daemon=True, name="visualizer-worker")
        self._worker_thread.start()

        self.server: VisualizerServer | None = None
        if live_server:
            self.server = VisualizerServer(self, port=port)
            active_port = self.server.start()
            print(f"Tactical visualizer active at http://localhost:{active_port}/", flush=True)

    def get_cached_json_bytes(self) -> bytes:
        return self._cached_json_bytes

    def get_cached_html_bytes(self) -> bytes:
        return self._cached_html_bytes

    def get_json_state(self) -> str:
        return self._cached_json_bytes.decode("utf-8")

    def generate_html(self) -> str:
        return self._cached_html_bytes.decode("utf-8")

    def flush(self, force: bool = False) -> None:
        if self.export_path:
            try:
                self.export_path.write_bytes(self._cached_html_bytes)
            except Exception:
                pass

    def stop(self) -> None:
        self._stop_event.set()
        if self.server:
            self.server.stop()

    def _update_cached_state(self) -> None:
        data = {
            "round_id": self._round_id,
            "timestamp": time.time(),
            "own_id": self._own_id,
            "players": self._players,
            "planets": self._planet_dicts,
            "impacts": self._impacts,
            "gravity_cells": self._gravity_cells,
            "shots": self._shot_dicts,
            "opponent_shots": self._opp_shot_dicts,
            "deaths": self._death_dicts,
            "stats": self._stats,
        }
        json_str = json.dumps(data)
        self._cached_json_bytes = json_str.encode("utf-8")
        self._cached_html_bytes = HTML_TEMPLATE.replace("__STATE_JSON__", json_str).encode("utf-8")

    def _worker(self) -> None:
        last_cache_time = 0.0
        last_flush_time = 0.0
        dirty = False
        while not self._stop_event.is_set():
            try:
                event_type, payload = self._queue.get(timeout=0.1)
                self._apply_event(event_type, payload)
                dirty = True
                while not self._queue.empty():
                    event_type, payload = self._queue.get_nowait()
                    self._apply_event(event_type, payload)
                    dirty = True
            except queue.Empty:
                pass

            now = time.monotonic()
            if dirty and (now - last_cache_time >= 0.20):
                self._update_cached_state()
                last_cache_time = now
                dirty = False

                if self.export_path and (now - last_flush_time >= 2.0):
                    last_flush_time = now
                    try:
                        self.export_path.write_bytes(self._cached_html_bytes)
                    except Exception:
                        pass

    def _apply_event(self, event_type: str, payload: Any) -> None:
        if event_type == "shot":
            self._shot_dicts.append(payload)
            if payload.get("hit"):
                self._stats["kills"] = self._stats.get("kills", 0) + 1
            if len(self._shot_dicts) > 50:
                del self._shot_dicts[:-50]
        elif event_type == "opp_shot":
            self._opp_shot_dicts.append(payload)
            if len(self._opp_shot_dicts) > 30:
                del self._opp_shot_dicts[:-30]
        elif event_type == "death":
            self._death_dicts.append(payload)
            if len(self._death_dicts) > 20:
                del self._death_dicts[:-20]
        elif event_type == "players":
            plist, own_id = payload
            self._players = plist
            self._own_id = own_id
        elif event_type == "field":
            cells, planet_dicts, impacts = payload
            self._gravity_cells = cells
            self._planet_dicts = planet_dicts
            self._impacts = impacts
        elif event_type == "clear":
            self._round_id += 1
            self._planet_dicts.clear()
            self._impacts.clear()
            self._gravity_cells.clear()
            self._shot_dicts.clear()
            self._opp_shot_dicts.clear()
            self._death_dicts.clear()
            self._stats.clear()

    def record_shot(
        self,
        shot_index: int,
        context: AimContext,
        plan: ShotPlan,
        path: tuple[Point, ...],
        miss: float | None = None,
        hit: bool = False,
        crashed: bool = False,
        correction: str | None = None,
    ) -> None:
        step = max(1, len(path) // 60)
        sampled_path = [(p.x, p.y) for p in path[::step]]
        if path and (path[-1].x, path[-1].y) != sampled_path[-1]:
            sampled_path.append((path[-1].x, path[-1].y))

        shot_dict = {
            "index": shot_index,
            "speed": plan.speed,
            "angle": plan.angle,
            "mode": "learned-field" if plan.learned_field else "exploration",
            "origin_x": context.origin.x,
            "origin_y": context.origin.y,
            "target_x": plan.target.x,
            "target_y": plan.target.y,
            "path": sampled_path,
            "miss": miss,
            "hit": hit,
            "crashed": crashed,
            "correction": correction,
            "slingshots": plan.slingshots,
        }
        self._queue.put_nowait(("shot", shot_dict))

    def record_opponent_shot(
        self,
        player_id: int,
        speed: float,
        angle: float,
        path: tuple[Point, ...],
    ) -> None:
        step = max(1, len(path) // 50)
        sampled_path = [(p.x, p.y) for p in path[::step]]
        if path and (path[-1].x, path[-1].y) != sampled_path[-1]:
            sampled_path.append((path[-1].x, path[-1].y))

        opp_dict = {
            "player_id": player_id,
            "speed": speed,
            "angle": angle,
            "path": sampled_path,
        }
        self._queue.put_nowait(("opp_shot", opp_dict))

    def record_death(
        self,
        player_id: int,
        old_pos: Point,
        new_pos: Point,
    ) -> None:
        death_dict = {
            "player_id": player_id,
            "old_x": old_pos.x,
            "old_y": old_pos.y,
            "new_x": new_pos.x,
            "new_y": new_pos.y,
            "timestamp": time.time(),
        }
        self._queue.put_nowait(("death", death_dict))

    def update_field(self, gravity: GravityField, player_positions: tuple[Point, ...] = ()) -> None:
        if gravity._cached_planets is None and gravity.paths_seen % 10 != 0 and self._planet_dicts:
            return
        regions = gravity.planet_regions(player_positions)
        planet_dicts = []
        all_contacts = []
        for r in regions:
            contact_tuples = [(c.x, c.y) for c in r.contacts]
            all_contacts.extend(contact_tuples)
            planet_dicts.append({
                "x": r.x,
                "y": r.y,
                "mass": r.mass,
                "radius": r.radius,
                "paths": r.supporting_paths,
                "intersections": r.ray_intersections,
                "hits": r.hits,
                "contacts": contact_tuples,
            })
        cells = [
            (s.center_x, s.center_y, s.mean_ax, s.mean_ay, s.cached_consistency)
            for s in list(gravity.cells.values())
            if s.count >= 2
        ]
        self._queue.put_nowait(("field", (cells, planet_dicts, all_contacts)))

    def update_players(self, players: dict[int, Point], own_id: int | None, player_names: dict[int, str] | None = None) -> None:
        plist = [
            {
                "id": pid,
                "name": player_names.get(pid, f"P{pid}") if player_names else f"P{pid}",
                "x": pt.x,
                "y": pt.y,
                "is_own": pid == own_id,
            }
            for pid, pt in players.items()
        ]
        self._queue.put_nowait(("players", (plist, own_id)))

    def clear(self) -> None:
        self._queue.put_nowait(("clear", None))
