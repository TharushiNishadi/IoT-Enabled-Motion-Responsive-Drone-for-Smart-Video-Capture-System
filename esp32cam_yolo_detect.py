"""
esp32cam_yolo_detect.py  (FIXED VERSION)
"""
import cv2, numpy as np, urllib.request, json, time, logging
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("DroneAI")

ESP32_IP    = "172.20.10.3"
STREAM_PORT = 81
CONFIDENCE  = 0.25
VIDEOS_DIR  = Path("videos")
LOGS_DIR    = Path("logs")
STREAM_URL  = f"http://{ESP32_IP}:{STREAM_PORT}/stream"

VIDEOS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)
EVENTS_FILE = LOGS_DIR / "events.json"
if not EVENTS_FILE.exists():
    EVENTS_FILE.write_text("[]")

LABELS = {
    "person":("human",(0,0,255)), "car":("vehicle",(0,140,255)),
    "truck":("vehicle",(0,140,255)), "bus":("vehicle",(0,140,255)),
    "motorcycle":("vehicle",(0,140,255)), "bicycle":("vehicle",(0,140,255)),
    "dog":("animal",(0,255,255)), "cat":("animal",(0,255,255)),
    "bird":("animal",(0,255,255)), "elephant":("animal",(0,200,80)),
    "horse":("animal",(0,255,200)), "cow":("animal",(0,255,200)),
}

log.info("Loading YOLOv8...")
model = YOLO("yolov8n.pt")
log.info("YOLOv8 loaded!")

events   = json.loads(EVENTS_FILE.read_text())
cooldowns = {}

def log_event(label, conf, category, video=""):
    now = time.time()
    if now - cooldowns.get(category,0) < {"human":8,"vehicle":6,"animal":8}.get(category,10):
        return
    cooldowns[category] = now
    ev = {"id":len(events)+1,"timestamp":datetime.now().isoformat(),
          "label":label,"confidence":round(conf,3),"category":category,
          "video_path":Path(video).name if video else ""}
    events.append(ev)
    EVENTS_FILE.write_text(json.dumps(events, indent=2))
    log.info("EVENT #%d %s %.0f%% [%s]", ev["id"], label.upper(), conf*100, category)

writer=None; recording=False; last_trig=0.0; clip_path=""; POST_SECS=4.0

def start_rec(frame, label):
    global writer, recording, clip_path
    h,w = frame.shape[:2]
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    path= str(VIDEOS_DIR/f"event_{label}_{ts}.avi")
    writer    = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"XVID"), 15.0, (w,h))
    clip_path = path; recording = True
    log.info("[REC] %s", path)

def stop_rec():
    global writer, recording, clip_path
    if writer: writer.release(); writer=None
    recording=False; p=clip_path; clip_path=""
    log.info("[SAVED] %s", p); return p

fps_t=[]
def get_fps():
    now=time.time(); fps_t.append(now)
    if len(fps_t)>20: fps_t.pop(0)
    return (len(fps_t)-1)/(fps_t[-1]-fps_t[0]) if len(fps_t)>1 else 0.0

log.info("Connecting → %s", STREAM_URL)
try:
    stream = urllib.request.urlopen(STREAM_URL, timeout=15)
    log.info("Connected to ESP32-CAM!")
except Exception as e:
    log.error("Cannot connect: %s", e); raise SystemExit(1)

log.info("Press Q to quit | Dashboard → http://localhost:5000")

buf=bytes(); frame_n=0

while True:
    try:
        chunk = stream.read(8192)
        if not chunk:
            stream = urllib.request.urlopen(STREAM_URL, timeout=15); buf=bytes(); continue
        buf += chunk

        s = buf.find(b'\xff\xd8')
        e = buf.find(b'\xff\xd9')
        if s==-1 or e==-1 or e<=s:
            if len(buf)>100000: buf=bytes()
            continue

        frame = cv2.imdecode(np.frombuffer(buf[s:e+2],dtype=np.uint8), cv2.IMREAD_COLOR)
        buf   = buf[e+2:]
        if frame is None: continue

        frame_n+=1; fps=get_fps()
        triggered=False; best_label=""; best_conf=0.0; best_cat=""

        if frame_n % 2 == 0:
            for result in model(frame, conf=CONFIDENCE, verbose=False):
                for box in (result.boxes or []):
                    lbl  = result.names[int(box.cls[0])]
                    conf = float(box.conf[0])
                    x1,y1,x2,y2 = (int(v) for v in box.xyxy[0])
                    cat,col = LABELS.get(lbl, ("other",(180,180,180)))
                    cv2.rectangle(frame,(x1,y1),(x2,y2),col,2)
                    txt=f"{lbl.upper()} {conf:.0%}"
                    (tw,th),_=cv2.getTextSize(txt,cv2.FONT_HERSHEY_SIMPLEX,0.55,2)
                    cv2.rectangle(frame,(x1,y1-th-10),(x1+tw+6,y1),col,-1)
                    cv2.putText(frame,txt,(x1+3,y1-5),cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),2)
                    if cat!="other" and conf>best_conf:
                        triggered=True; best_label=lbl; best_conf=conf; best_cat=cat

        now=time.time()
        if triggered:
            last_trig=now
            if not recording: start_rec(frame, best_label)
            log_event(best_label, best_conf, best_cat, clip_path)
        if recording:
            if writer: writer.write(frame)
            if not triggered and (now-last_trig)>POST_SECS:
                finished=stop_rec()

        h,w=frame.shape[:2]
        cv2.putText(frame,f"ESP32  {ESP32_IP}",(10,22),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,220,180),2)
        cv2.putText(frame,f"FPS:{fps:.1f}  Events:{len(events)}",(10,44),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,220,180),2)
        cv2.putText(frame,f"Conf:{CONFIDENCE}",(10,66),cv2.FONT_HERSHEY_SIMPLEX,0.45,(150,150,150),1)
        if recording:
            cv2.circle(frame,(w-22,22),11,(0,0,255),-1)
            cv2.putText(frame,"REC",(w-65,27),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)
        if triggered:
            txt=f"DETECTED: {best_label.upper()} ({best_conf:.0%})"
            (tw,_),_=cv2.getTextSize(txt,cv2.FONT_HERSHEY_SIMPLEX,0.7,2)
            cv2.putText(frame,txt,((w-tw)//2,30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,80),2)
        cv2.putText(frame,datetime.now().strftime("%Y-%m-%d %H:%M:%S"),(10,h-10),cv2.FONT_HERSHEY_SIMPLEX,0.45,(130,130,130),1)

        cv2.imshow("ESP32-CAM | YOLOv8  [Q=quit]", frame)
        if cv2.waitKey(1) & 0xFF in (ord('q'),27): break

    except KeyboardInterrupt: break
    except Exception as ex: log.error("Error: %s", ex); time.sleep(0.2)

if recording: stop_rec()
cv2.destroyAllWindows()
try: stream.close()
except: pass
log.info("Done. Frames:%d  Events:%d", frame_n, len(events))
