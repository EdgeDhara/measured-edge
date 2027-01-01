"""Restart the ESP32 and save everything it prints until the test is done.
  python capture.py /dev/ttyACM0 output.log [max_minutes]
"""
import sys, time
import serial

port, out, limit = sys.argv[1], sys.argv[2], float(sys.argv[3]) * 60 if len(sys.argv) > 3 else 3600
s = serial.Serial(); s.port, s.baudrate, s.timeout = port, 115200, 1
s.dtr = s.rts = False; s.open()
s.rts = True; time.sleep(0.2); s.rts = False  # reset
t0 = time.time()
with open(out, "ab") as f:
    f.write(f"# capture started {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n".encode())
    while time.time() - t0 < limit:
        line = s.readline()
        if line:
            f.write(line); f.flush()
            if b'"type":"run"' in line or b'"type":"boot"' in line or b"error" in line: print(line[:170].decode(errors="replace"), flush=True)
            if b'"type":"done"' in line: print("DONE", flush=True); sys.exit(0)
print("TIMED OUT"); sys.exit(1)
