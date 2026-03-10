"""
dashboard_standalone.py
-----------------------
Standalone Flask Dashboard — ESP32-CAM + YOLO System
Run this in a SEPARATE terminal alongside esp32cam_yolo_detect.py

    Terminal 1:  python esp32cam_yolo_detect.py --esp32-ip 172.20.10.3
    Terminal 2:  python dashboard_standalone.py

Then open browser:  http://localhost:5000
"""

import json
import os
from pathlib import Path
from flask import Flask, jsonify, render_template_string, send_from_directory, request

# ── Paths (must match esp32cam_yolo_detect.py) ────────────────────────────────
EVENTS_FILE = Path("logs/events.json")
VIDEOS_DIR  = Path("videos")

# ── HTML Dashboard ─────────────────────────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>DroneAI — ESP32-CAM Dashboard</title>
  <style>
    *{box-sizing:border-box;margin:0;padding:0}
    body{font-family:'Segoe UI',sans-serif;background:#0a0e1a;color:#e2e8f0;min-height:100vh}

    header{
      background:linear-gradient(135deg,#1e3a5f,#0f2340);
      padding:14px 28px;display:flex;align-items:center;gap:14px;
      border-bottom:2px solid #2563eb;
    }
    header h1{font-size:1.3rem;font-weight:700;color:#60a5fa}
    header .sub{font-size:0.78rem;color:#94a3b8;margin-top:2px}
    .live{display:flex;align-items:center;gap:6px;margin-left:auto}
    .dot{width:10px;height:10px;border-radius:50%;background:#22c55e;animation:pulse 1.4s infinite}
    @keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.5;transform:scale(1.4)}}
    .live span{color:#22c55e;font-size:.8rem;font-weight:600}

    main{padding:20px 24px}

    /* Stat cards */
    .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px;margin-bottom:20px}
    .card{background:#111827;border:1px solid #1f2937;border-radius:10px;padding:18px;text-align:center}
    .card .val{font-size:2rem;font-weight:800}
    .card .lbl{font-size:.7rem;color:#94a3b8;text-transform:uppercase;letter-spacing:.06em;margin-top:4px}
    .blue{color:#60a5fa} .red{color:#f87171} .orange{color:#fb923c}
    .yellow{color:#facc15} .green{color:#4ade80}

    /* ESP32 status */
    .esp-bar{
      background:#111827;border:1px solid #1f2937;border-radius:10px;
      padding:12px 20px;margin-bottom:20px;
      display:flex;gap:24px;flex-wrap:wrap;align-items:center;font-size:.85rem
    }
    .badge{padding:3px 10px;border-radius:999px;font-size:.72rem;font-weight:700;text-transform:uppercase}
    .b-green{background:rgba(34,197,94,.15);color:#22c55e}
    .b-red  {background:rgba(239,68,68,.15); color:#ef4444}
    .b-gray {background:rgba(148,163,184,.1);color:#94a3b8}
    .b-yellow{background:rgba(250,204,21,.15);color:#eab308}

    h2{font-size:1rem;font-weight:600;color:#93c5fd;margin-bottom:12px;
       border-left:3px solid #3b82f6;padding-left:10px}

    /* Table */
    .tbl-wrap{background:#111827;border:1px solid #1f2937;border-radius:10px;overflow:hidden;margin-bottom:20px}
    table{width:100%;border-collapse:collapse;font-size:.82rem}
    thead tr{background:#1e2d42}
    th{padding:10px 14px;text-align:left;font-size:.7rem;text-transform:uppercase;
       letter-spacing:.06em;color:#94a3b8}
    tbody tr{border-top:1px solid #1f2937;transition:background .15s}
    tbody tr:hover{background:#1a2336}
    td{padding:9px 14px;vertical-align:middle}
    .cat{padding:2px 8px;border-radius:4px;font-size:.7rem;font-weight:600}
    .cat-human  {background:rgba(239,68,68,.2); color:#f87171}
    .cat-vehicle{background:rgba(251,146,60,.2);color:#fb923c}
    .cat-animal {background:rgba(250,204,21,.2);color:#facc15}
    .cat-other  {background:rgba(148,163,184,.1);color:#94a3b8}
    .conf-bg{background:#1f2937;border-radius:999px;height:6px;width:80px;display:inline-block}
    .conf-fill{height:6px;border-radius:999px;background:#3b82f6}
    .vid-link{color:#60a5fa;text-decoration:none;font-size:.78rem}
    .vid-link:hover{text-decoration:underline}

    /* Videos */
    .vgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:14px;margin-bottom:20px}
    .vcard{background:#111827;border:1px solid #1f2937;border-radius:10px;overflow:hidden;transition:border-color .2s,transform .2s}
    .vcard:hover{border-color:#3b82f6;transform:translateY(-2px)}
    .vcard video{width:100%;display:block;max-height:140px;object-fit:cover}
    .vcard .vi{padding:8px 12px;font-size:.76rem;color:#94a3b8}
    .vcard .vn{font-weight:600;color:#cbd5e1;font-size:.8rem}

    .empty{text-align:center;padding:36px;color:#475569}
    .empty .icon{font-size:2.5rem;margin-bottom:8px}
    footer{text-align:center;color:#334155;font-size:.72rem;padding:20px}
  </style>
</head>
<body>

<header>
  <span style="font-size:2rem">🚁</span>
  <div>
    <h1>DroneAI — ESP32-CAM Dashboard</h1>
    
  </div>
  <div class="live"><div class="dot"></div><span>LIVE</span></div>
</header>

<main>

  <!-- Stat cards -->
  <div class="cards">
    <div class="card"><div class="val blue"  id="s-total">0</div><div class="lbl">Total Events</div></div>
    <div class="card"><div class="val red"   id="s-human">0</div><div class="lbl">Humans</div></div>
    <div class="card"><div class="val orange" id="s-vehicle">0</div><div class="lbl">Vehicles</div></div>
    <div class="card"><div class="val yellow" id="s-animal">0</div><div class="lbl">Animals</div></div>
    <div class="card"><div class="val green"  id="s-clips">0</div><div class="lbl">Clips Saved</div></div>
  </div>

  <!-- ESP32 status bar -->
  <div class="esp-bar">
    <div style="display:flex;align-items:center;gap:8px">
      📡 <span>ESP32-CAM:</span>
      <span class="badge b-green">172.20.10.3:81</span>
    </div>
    <div style="display:flex;align-items:center;gap:8px">
      🎥 <span>Stream:</span>
      <a href="http://172.20.10.3:81/stream" target="_blank"
         style="color:#60a5fa;font-size:.8rem">http://172.20.10.3:81/stream ↗</a>
    </div>
    <div style="display:flex;align-items:center;gap:8px">
      🤖 <span>YOLO:</span>
      <span class="badge b-green">Running on Laptop</span>
    </div>
    <div style="margin-left:auto;font-size:.72rem;color:#475569">
      Auto-refresh 5s · Last: <span id="last-update">—</span>
    </div>
  </div>

  <!-- Event log -->
  <h2>Detection Event Log</h2>
  <div class="tbl-wrap">
    <table>
      <thead>
        <tr><th>#</th><th>Timestamp</th><th>Object</th><th>Category</th>
            <th>Confidence</th><th>Video Clip</th></tr>
      </thead>
      <tbody id="evt-body">
        <tr><td colspan="6" class="empty">
          <div class="icon">📡</div><div>Waiting for detections…</div>
        </td></tr>
      </tbody>
    </table>
  </div>

  <!-- Video clips -->
  <h2>Recorded Event Clips</h2>
  <div class="vgrid" id="vgrid">
    <div class="empty" style="grid-column:1/-1">
      <div class="icon">🎬</div><div>No clips saved yet</div>
    </div>
  </div>

</main>

<footer>ESP32-CAM + YOLOv8 Drone Surveillance System</footer>

<script>
async function refresh() {
  try {
    const [evR, stR, viR] = await Promise.all([
      fetch('/api/events'), fetch('/api/stats'), fetch('/api/videos')
    ]);
    const events = await evR.json();
    const stats  = await stR.json();
    const videos = await viR.json();

    // Stats
    document.getElementById('s-total').textContent   = stats.total   ?? 0;
    document.getElementById('s-human').textContent   = stats.humans  ?? 0;
    document.getElementById('s-vehicle').textContent = stats.vehicles ?? 0;
    document.getElementById('s-animal').textContent  = stats.animals  ?? 0;
    document.getElementById('s-clips').textContent   = stats.clips    ?? 0;
    document.getElementById('last-update').textContent = new Date().toLocaleTimeString();

    // Events table
    const tbody = document.getElementById('evt-body');
    if (!events.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty"><div class="icon">📡</div><div>Waiting for detections…</div></td></tr>`;
    } else {
      tbody.innerHTML = events.map(e => {
        const pct = Math.round((e.confidence||0)*100);
        const vid = e.video_path
          ? `<a class="vid-link" href="/videos/${e.video_path}" target="_blank">▶ ${e.video_path}</a>`
          : '<span style="color:#475569">—</span>';
        return `<tr>
          <td style="color:#475569">#${e.id}</td>
          <td style="color:#94a3b8;font-size:.75rem">${(e.timestamp||'').replace('T',' ').slice(0,19)}</td>
          <td><strong>${(e.label||'').toUpperCase()}</strong></td>
          <td><span class="cat cat-${e.category||'other'}">${e.category||'?'}</span></td>
          <td>
            <span class="conf-bg"><span class="conf-fill" style="width:${pct}%"></span></span>
            <span style="margin-left:6px;font-size:.75rem">${pct}%</span>
          </td>
          <td>${vid}</td>
        </tr>`;
      }).join('');
    }

    // Videos grid
    const vgrid = document.getElementById('vgrid');
    if (!videos.length) {
      vgrid.innerHTML = `<div class="empty" style="grid-column:1/-1"><div class="icon">🎬</div><div>No clips saved yet</div></div>`;
    } else {
      vgrid.innerHTML = videos.map(v => `
        <div class="vcard">
          <video controls preload="metadata">
            <source src="/videos/${v.name}" type="video/x-msvideo"/>
          </video>
          <div class="vi"><div class="vn">${v.name}</div>${v.size_kb} KB · ${v.modified}</div>
        </div>`).join('');
    }
  } catch(e) { console.error(e); }
}

refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""

# ── Flask App ──────────────────────────────────────────────────────────────────
app = Flask(__name__)

def load_events():
    if EVENTS_FILE.exists():
        try:
            return json.loads(EVENTS_FILE.read_text())
        except Exception:
            pass
    return []

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/api/events")
def api_events():
    events = load_events()
    return jsonify(list(reversed(events[-50:])))

@app.route("/api/stats")
def api_stats():
    events = load_events()
    cats = [e.get("category","") for e in events]
    clips = list(VIDEOS_DIR.glob("*.avi")) if VIDEOS_DIR.exists() else []
    return jsonify({
        "total":    len(events),
        "humans":   cats.count("human"),
        "vehicles": cats.count("vehicle"),
        "animals":  cats.count("animal"),
        "clips":    len(clips),
    })

@app.route("/api/videos")
def api_videos():
    if not VIDEOS_DIR.exists():
        return jsonify([])
    from datetime import datetime
    clips = []
    for f in sorted(VIDEOS_DIR.glob("*.avi"), key=os.path.getmtime, reverse=True):
        st = f.stat()
        clips.append({
            "name":     f.name,
            "size_kb":  round(st.st_size/1024, 1),
            "modified": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
        })
    return jsonify(clips)

@app.route("/videos/<path:fn>")
def serve_video(fn):
    return send_from_directory(str(VIDEOS_DIR.resolve()), fn)

@app.route("/api/clear", methods=["POST"])
def clear():
    if EVENTS_FILE.exists():
        EVENTS_FILE.write_text("[]")
    return jsonify({"status": "cleared"})

if __name__ == "__main__":
    # Make sure folders exist
    EVENTS_FILE.parent.mkdir(exist_ok=True)
    VIDEOS_DIR.mkdir(exist_ok=True)
    if not EVENTS_FILE.exists():
        EVENTS_FILE.write_text("[]")

    print("\n" + "="*50)
    print("  DroneAI Dashboard — ESP32-CAM System")
    print("="*50)
    print("  Open browser:  http://localhost:5000")
    print("  ESP32-CAM:     http://172.20.10.3:81/stream")
    print("  Press Ctrl+C to stop")
    print("="*50 + "\n")

    app.run(host="0.0.0.0", port=5000, debug=False)
