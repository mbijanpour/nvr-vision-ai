import sys
from pathlib import Path

# 1. Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import os
import time
import requests
from requests.auth import HTTPDigestAuth
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def listen_for_motion(nvr_name, nvr_ip, username, password):
    url = f"http://{nvr_ip}/cgi-bin/eventManager.cgi?action=attach&codes=[VideoMotion]"
    
    while True:
        print(f"[+] Connecting to motion event stream on {nvr_name} ({nvr_ip})...")
        try:
            # stream=True keeps the connection open indefinitely
            # timeout=None prevents Python from dropping the connection if no one moves
            response = requests.get(url, auth=HTTPDigestAuth(username, password), stream=True, timeout=None)
            response.raise_for_status()
            
            print(f"[+] Connected to {nvr_name}! Waiting for motion events...")
            
            for line in response.iter_lines():
                if not line:
                    continue
                    
                decoded_line = line.decode('utf-8')
                
                if "action=Start" in decoded_line:
                    parts = decoded_line.split(';')
                    ch_num = "Unknown"
                    for part in parts:
                        if part.startswith("index="):
                            # Dahua index is 0-based. index=30 means Channel 31.
                            ch_num = int(part.split('=')[1]) + 1
                    
                    current_time = time.strftime("%H:%M:%S")
                    print(f"[{current_time}] 🚨 {nvr_name} - MOTION STARTED: Channel {ch_num}")
                    
                elif "action=Stop" in decoded_line:
                    parts = decoded_line.split(';')
                    ch_num = "Unknown"
                    for part in parts:
                        if part.startswith("index="):
                            ch_num = int(part.split('=')[1]) + 1
                            
                    current_time = time.strftime("%H:%M:%S")
                    print(f"[{current_time}] 🛑 {nvr_name} - MOTION STOPPED: Channel {ch_num}")
                    
        except Exception as e:
            print(f"[-] Connection dropped for {nvr_name}: {e}")
            print("[+] Reconnecting in 5 seconds...")
            time.sleep(5)

if __name__ == "__main__":
    # Load credentials from .env
    nvr1_ip = os.getenv("NVR1_IP")
    nvr1_user = os.getenv("NVR1_USER")
    nvr1_pass = os.getenv("NVR1_PASS")

    nvr2_ip = os.getenv("NVR2_IP")
    nvr2_user = os.getenv("NVR2_USER")
    nvr2_pass = os.getenv("NVR2_PASS")

    if not nvr1_ip or not nvr2_ip:
        print("[-] ERROR: NVR credentials not found in .env file.")
        print("Please create a .env file with NVR1_IP, NVR1_USER, NVR1_PASS, etc.")
        exit(1)

    # We need to run both listeners concurrently
    import threading
    
    t1 = threading.Thread(target=listen_for_motion, args=("NVR 1", nvr1_ip, nvr1_user, nvr1_pass), daemon=True)
    t2 = threading.Thread(target=listen_for_motion, args=("NVR 2", nvr2_ip, nvr2_user, nvr2_pass), daemon=True)
    
    t1.start()
    t2.start()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[+] Exiting motion listener.")