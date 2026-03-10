"""
dashboard.py
------------
Flask Web Dashboard for the IoT Drone Surveillance System

Endpoints:
    GET  /                  — Main dashboard (HTML)
    GET  /api/events        — JSON list of recent events
    GET  /api/stats         — JSON system statistics
    GET  /api/status        — JSON live system status
    GET  /videos/<filename> — Serve saved video clips
    POST /api/clear         — Clear event log (for testing)

The dashboard auto-refreshes every 5 seconds via JavaScript fetch().
"""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, render_template_string, send_from_directory, request


# ── HTML Template ─────────────────────────────────────────────────────────────

DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>DroneAI — Surveillance Dashboard</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: 'Segoe UI', system-ui, sans-serif;
      background: #0a0e1a;
      color: #e2e8f0;
      min-height: 100vh;
    }

    /* ── Top nav ── */
    header {
      background: linear-gradient(135deg, #1e3a5f 0%, #0f2340 100%);
      padding: 14px 28px;
      display: flex;
      align-items: center;
      gap: 14px;
      border-bottom: 2px solid #2563eb;
      box-shadow: 0 2px 12px rgba(37,99,235,0.3);
    }
    header .drone-icon { font-size: 2rem; }
    header h1 { font-size: 1.35rem; font-weight: 700; color: #60a5fa; }
    header .sub { font-size: 0.8rem; color: #94a3b8; margin-top: 2px; }
    .live-dot {
      width: 10px; height: 10px; border-radius: 50%;
      background: #22c55e;
      animation: pulse 1.4s infinite;
      margin-left: auto;
    }
    @keyframes pulse {
      0%,100%{ opacity:1; transform:scale(1); }
      50%{ opacity:0.5; transform:scale(1.4); }
    }
    .live-label { color: #22c55e; font-size: 0.8rem; font-weight: 600; margin-left: 6px; }

    /* ── Layout ── */
    main { padding: 22px 24px; }

    /* ── Stat cards ── */
    .stats-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 14px;
      margin-bottom: 22px;
    }
    .stat-card {
      background: #111827;
      border: 1px solid #1f2937;
      border-radius: 10px;
      padding: 18px 20px;
      text-align: center;
      transition: border-color .25s;
    }
    .stat-card:hover { border-color: #3b82f6; }
    .stat-card .value { font-size: 2rem; font-weight: 800; }
    .stat-card .label { font-size: 0.72rem; color: #94a3b8; text-transform: uppercase; letter-spacing:.08em; margin-top:4px; }
    .c-blue   { color: #60a5fa; }
    .c-red    { color: #f87171; }
    .c-orange { color: #fb923c; }
    .c-yellow { color: #facc15; }
    .c-green  { color: #4ade80; }

    /* ── Status row ── */
    .status-bar {
      background: #111827;
      border: 1px solid #1f2937;
      border-radius: 10px;
      padding: 14px 20px;
      margin-bottom: 22px;
      display: flex;
      gap: 28px;
      flex-wrap: wrap;
      align-items: center;
    }
    .status-item { display: flex; align-items: center; gap: 8px; font-size: 0.85rem; }
    .badge {
      padding: 3px 10px; border-radius: 999px; font-size: 0.72rem;
      font-weight: 700; text-transform: uppercase;
    }
    .badge-green  { background: rgba(34,197,94,.15);  color: #22c55e; }
    .badge-red    { background: rgba(239,68,68,.15);   color: #ef4444; }
    .badge-yellow { background: rgba(250,204,21,.15);  color: #eab308; }
    .badge-gray   { background: rgba(148,163,184,.10); color: #94a3b8; }

    /* ── Section headers ── */
    h2 { font-size: 1rem; font-weight: 600; color: #93c5fd; margin-bottom: 12px;
         border-left: 3px solid #3b82f6; padding-left: 10px; }

    /* ── Events table ── */
    .table-wrap {
      background: #111827;
      border: 1px solid #1f2937;
      border-radius: 10px;
      overflow: hidden;
      margin-bottom: 22px;
    }
    table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
    thead tr { background: #1e2d42; }
    th { padding: 10px 14px; text-align: left; font-size: 0.72rem;
         text-transform: uppercase; letter-spacing: .06em; color: #94a3b8; }
    tbody tr { border-top: 1px solid #1f2937; transition: background .15s; }
    tbody tr:hover { background: #1a2336; }
    td { padding: 9px 14px; vertical-align: middle; }
    .cat-badge { padding: 2px 8px; border-radius: 4px; font-size: 0.7rem; font-weight: 600; }
    .cat-human   { background: rgba(239,68,68,.2);  color: #f87171; }
    .cat-vehicle { background: rgba(251,146,60,.2);  color: #fb923c; }
    .cat-animal  { background: rgba(250,204,21,.2);  color: #facc15; }
    .cat-other   { background: rgba(148,163,184,.1); color: #94a3b8; }
    .conf-bar-bg { background: #1f2937; border-radius: 999px; height: 6px; width: 80px; display:inline-block; }
    .conf-bar    { height: 6px; border-radius: 999px; background: #3b82f6; }
    .video-link  { color: #60a5fa; text-decoration: none; font-size: 0.78rem; }
    .video-link:hover { text-decoration: underline; }

    /* ── Videos grid ── */
    .videos-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
      gap: 14px;
      margin-bottom: 22px;
    }
    .video-card {
      background: #111827;
      border: 1px solid #1f2937;
      border-radius: 10px;
      overflow: hidden;
      transition: border-color .2s, transform .2s;
    }
    .video-card:hover { border-color: #3b82f6; transform: translateY(-2px); }
    .video-card video { width: 100%; display: block; max-height: 140px; object-fit: cover; }
    .video-card .vid-info { padding: 8px 12px; font-size: 0.76rem; color: #94a3b8; }
    .video-card .vid-name { font-weight: 600; color: #cbd5e1; font-size: 0.8rem; }

    /* ── Footer ── */
    footer { text-align: center; color: #334155; font-size: 0.72rem; padding: 20px; }

    /* ── No-data ── */
    .empty { text-align: center; padding: 36px; color: #475569; }
    .empty .icon { font-size: 2.5rem; margin-bottom: 8px; }
  </style>
</head>
<body>

<header>
  <span class="drone-icon">🚁</span>
  <div>
    <h1>DroneAI Surveillance Dashboard</h1>
  </div>
  <div style="margin-left:auto;display:flex;align-items:center;gap:6px;">
    <div class="live-dot"></div>
    <span class="live-label">LIVE</span>
  </div>
</header>

<main>

  <!-- Stat cards -->
  <div class="stats-grid" id="stats-grid">
    <div class="stat-card"><div class="value c-blue" id="s-total">—</div><div class="label">Total Events</div></div>
    <div class="stat-card"><div class="value c-red"  id="s-human">—</div><div class="label">Humans Detected</div></div>
    <div class="stat-card"><div class="value c-orange" id="s-vehicle">—</div><div class="label">Vehicles Detected</div></div>
    <div class="stat-card"><div class="value c-yellow" id="s-animal">—</div><div class="label">Animals Detected</div></div>
    <div class="stat-card"><div class="value c-green" id="s-clips">—</div><div class="label">Clips Saved</div></div>
  </div>

  <!-- System status -->
  <div class="status-bar" id="status-bar">
    <div class="status-item">
      🎥 <span>Recorder:</span>
      <span class="badge badge-gray" id="st-rec">—</span>
    </div>
    <div class="status-item">
      🔍 <span>Motion:</span>
      <span class="badge badge-gray" id="st-motion">—</span>
    </div>
    <div class="status-item">
      ⏱ <span>FPS:</span>
      <strong id="st-fps" class="c-green">—</strong>
    </div>
    <div class="status-item" style="margin-left:auto;font-size:0.72rem;color:#475569">
      Auto-refresh every 5s &bull; Last updated: <span id="st-time">—</span>
    </div>
  </div>

  <!-- Detection log -->
  <h2>Detection Event Log</h2>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>#</th><th>Timestamp</th><th>Object</th>
          <th>Category</th><th>Confidence</th>
          <th>Motion Score</th><th>Video Clip</th>
        </tr>
      </thead>
      <tbody id="events-body">
        <tr><td colspan="7" class="empty">
          <div class="icon">📡</div>
          <div>Waiting for detections…</div>
        </td></tr>
      </tbody>
    </table>
  </div>

  <!-- Saved videos -->
  <h2>Recorded Event Clips</h2>
  <div class="videos-grid" id="videos-grid">
    <div class="empty" style="grid-column:1/-1">
      <div class="icon">🎬</div>
      <div>No clips saved yet</div>
    </div>
  </div>

</main>

<script>
const fmt = (v) => v ?? '—';

async function fetchData() {
  try {
    const [evtRes, statRes, statusRes, vidRes] = await Promise.all([
      fetch('/api/events'),
      fetch('/api/stats'),
      fetch('/api/status'),
      fetch('/api/videos'),
    ]);
    const events  = await evtRes.json();
    const stats   = await statRes.json();
    const status  = await statusRes.json();
    const videos  = await vidRes.json();
    updateStats(stats);
    updateStatus(status);
    updateEvents(events);
    updateVideos(videos);
    document.getElementById('st-time').textContent = new Date().toLocaleTimeString();
  } catch(e) {
    console.error('Fetch error', e);
  }
}

function updateStats(s) {
  document.getElementById('s-total').textContent   = fmt(s.total_events);
  document.getElementById('s-human').textContent   = fmt(s.total_humans);
  document.getElementById('s-vehicle').textContent = fmt(s.total_vehicles);
  document.getElementById('s-animal').textContent  = fmt(s.total_animals);
  document.getElementById('s-clips').textContent   = fmt(s.clips_saved);
}

function updateStatus(s) {
  const recEl = document.getElementById('st-rec');
  const state = s.recorder_state || 'IDLE';
  recEl.textContent = state;
  recEl.className = 'badge ' + (state === 'RECORDING' ? 'badge-red' : state === 'COOLDOWN' ? 'badge-yellow' : 'badge-gray');

  const motEl = document.getElementById('st-motion');
  motEl.textContent = s.motion ? 'YES' : 'NO';
  motEl.className = 'badge ' + (s.motion ? 'badge-green' : 'badge-gray');

  document.getElementById('st-fps').textContent = s.fps ? s.fps.toFixed(1) : '—';
}

function catClass(c) {
  return 'cat-badge cat-' + (c || 'other');
}

function updateEvents(events) {
  const tbody = document.getElementById('events-body');
  if (!events.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="empty"><div class="icon">📡</div><div>Waiting for detections…</div></td></tr>`;
    return;
  }
  tbody.innerHTML = events.map(e => {
    const confPct = Math.round((e.confidence || 0) * 100);
    const vidHtml = e.video_path
      ? `<a class="video-link" href="/videos/${e.video_path}" target="_blank">▶ ${e.video_path}</a>`
      : '<span style="color:#475569">—</span>';
    return `<tr>
      <td style="color:#475569">#${e.id}</td>
      <td style="color:#94a3b8;font-size:.75rem">${e.timestamp?.replace('T',' ').slice(0,19)}</td>
      <td><strong>${(e.label||'').toUpperCase()}</strong></td>
      <td><span class="${catClass(e.category)}">${e.category||'?'}</span></td>
      <td>
        <span title="${confPct}%">
          <span class="conf-bar-bg"><span class="conf-bar" style="width:${confPct}%"></span></span>
          <span style="margin-left:6px;font-size:.75rem">${confPct}%</span>
        </span>
      </td>
      <td style="color:#64748b;font-size:.75rem">${e.motion_score ?? '—'}</td>
      <td>${vidHtml}</td>
    </tr>`;
  }).join('');
}

function updateVideos(videos) {
  const grid = document.getElementById('videos-grid');
  if (!videos.length) {
    grid.innerHTML = `<div class="empty" style="grid-column:1/-1"><div class="icon">🎬</div><div>No clips saved yet</div></div>`;
    return;
  }
  grid.innerHTML = videos.map(v => `
    <div class="video-card">
      <video controls preload="metadata">
        <source src="/videos/${v.name}" type="video/x-msvideo"/>
        Your browser does not support video.
      </video>
      <div class="vid-info">
        <div class="vid-name">${v.name}</div>
        <div>${v.size_kb} KB &bull; ${v.modified}</div>
      </div>
    </div>
  `).join('');
}

// Initial load + auto-refresh
fetchData();
setInterval(fetchData, 5000);
</script>
</body>
</html>
"""


# ── Flask App Factory ──────────────────────────────────────────────────────────

def create_app(event_manager, recorder, drone_system, videos_dir: str = "videos"):
    """
    Create and configure the Flask app.

    Args:
        event_manager:  EventManager instance (shared with main loop).
        recorder:       VideoRecorder instance (for status).
        drone_system:   DroneSystem instance (for live state).
        videos_dir:     Directory where clips are saved.
    """
    app = Flask(__name__, static_folder=None)
    videos_path = Path(videos_dir).resolve()

    @app.route("/")
    def index():
        return render_template_string(DASHBOARD_HTML)

    @app.route("/api/events")
    def api_events():
        n = int(request.args.get("n", 50))
        return jsonify(event_manager.get_recent_events(n))

    @app.route("/api/stats")
    def api_stats():
        stats = event_manager.get_stats()
        stats["clips_saved"] = len(recorder.clips_saved)
        return jsonify(stats)

    @app.route("/api/status")
    def api_status():
        state = getattr(drone_system, "_state", {})
        return jsonify({
            "recorder_state": recorder.state,
            "is_recording":   recorder.is_recording,
            "motion":         state.get("motion", False),
            "fps":            state.get("fps", 0.0),
            "total_events":   event_manager.total_events,
        })

    @app.route("/api/videos")
    def api_videos():
        if not videos_path.exists():
            return jsonify([])
        clips = []
        for f in sorted(videos_path.glob("*.avi"), key=os.path.getmtime, reverse=True):
            stat = f.stat()
            clips.append({
                "name":      f.name,
                "size_kb":   round(stat.st_size / 1024, 1),
                "modified":  __import__("datetime").datetime.fromtimestamp(
                                 stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
            })
        return jsonify(clips)

    @app.route("/videos/<path:filename>")
    def serve_video(filename):
        return send_from_directory(str(videos_path), filename)

    @app.route("/api/clear", methods=["POST"])
    def api_clear():
        event_manager.clear_events()
        return jsonify({"status": "cleared"})

    return app
