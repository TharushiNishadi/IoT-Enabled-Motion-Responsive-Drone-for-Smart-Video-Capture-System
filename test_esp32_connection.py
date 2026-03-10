"""
test_esp32_connection.py
Quick test — ESP32-CAM stream read කරනවාද බලන්න
Run: python test_esp32_connection.py
"""

import cv2
import urllib.request
import numpy as np

ESP32_IP = "172.20.10.3"
STREAM_URL = f"http://{ESP32_IP}:81/stream"

print(f"\nTesting connection to: {STREAM_URL}")
print("Press Q to quit\n")

try:
    stream = urllib.request.urlopen(STREAM_URL, timeout=10)
    print("✅ Connected! Reading frames...")

    buffer = bytes()
    frame_count = 0

    while True:
        chunk = stream.read(4096)
        if not chunk:
            break
        buffer += chunk

        start = buffer.find(b'\xff\xd8')
        end   = buffer.find(b'\xff\xd9')

        if start != -1 and end != -1 and end > start:
            jpg = buffer[start:end+2]
            buffer = buffer[end+2:]

            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                frame_count += 1
                cv2.putText(frame, f"ESP32-CAM OK | Frame #{frame_count}",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                cv2.imshow("ESP32-CAM Test", frame)
                print(f"\r✅ Frames received: {frame_count}", end="", flush=True)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

except Exception as e:
    print(f"\n❌ Error: {e}")
    print("\nTroubleshooting:")
    print("  1. Same WiFi/hotspot on laptop?")
    print("  2. Try: http://172.20.10.3:81/stream in browser first")
    print("  3. Run: pip install opencv-python numpy")

finally:
    cv2.destroyAllWindows()
    print(f"\n\nTotal frames received: {frame_count if 'frame_count' in dir() else 0}")
