import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>CUA Verification</title>
<style>body{margin:48px;font:20px sans-serif;color:#222;background:white}input,button{font:inherit;padding:12px}label{display:block;margin:24px 0}button{margin:16px 0}#status{color:#006b3c}</style></head>
<body><h1>Browser task</h1><label>Search query <input id="query" autofocus></label>
<label><input type="checkbox" id="confirmed"> Confirm task</label>
<button id="save">Save</button><p id="status"></p>
<script>document.getElementById("save").onclick=async()=>{const query=document.getElementById("query").value;
const confirmed=document.getElementById("confirmed").checked;const r=await fetch("/submit",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({query,confirmed})});
document.getElementById("status").textContent=r.ok?"Saved successfully":"Not saved"};</script></body></html>"""


def start_task(directory):
    state = {"submissions": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(PAGE)

        def do_POST(self):
            if self.path != "/submit":
                self.send_error(404)
                return
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["submissions"].append(data)
            Path(directory, "task-state.json").write_text(json.dumps(state))
            self.send_response(200)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, state
