import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
jpg = Path('/home/yimo/Proj/My/VR-webAR/paper/latex_v3/figures/robocoin_replay.jpg').read_bytes()
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame')
        self.end_headers()
        for _ in range(100):
            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpg + b'\r\n')
            self.wfile.flush()
            time.sleep(0.1)
    def log_message(self,*a): pass
HTTPServer(('127.0.0.1',8772),H).serve_forever()
