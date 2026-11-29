"""Phone dashboard for the paper bot.

Same idea as the other project's remote page: open it from the iPhone
browser. Pause is a file the loop reads, not a prompt to a model.
"""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = """<!doctype html>
<html lang="it">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"/>
<meta name="theme-color" content="#12140f"/>
<title>Grock</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; background: #12140f; color: #ece7d8;
    font: 16px/1.45 "IBM Plex Sans", ui-sans-serif, system-ui, sans-serif; }
  main { max-width: 32rem; margin: 0 auto; padding: 1.25rem 1rem 6rem; }
  .kicker { letter-spacing: .16em; text-transform: uppercase; color: #d6a23a; font-size: .75rem; }
  h1 { font-family: Georgia, serif; font-weight: 500; font-size: 2rem; margin: .25rem 0 0; }
  .muted { color: #a39b88; }
  .row { display: flex; justify-content: space-between; gap: .75rem; align-items: baseline; }
  .card { background: #1c1f18; border: 1px solid #2e3428; border-radius: .75rem; padding: 1rem; margin-top: 1rem; }
  .eq { font-family: Georgia, serif; font-size: 2.4rem; margin: .4rem 0 0; }
  button { font: inherit; color: #12140f; background: #d6a23a; border: 0; border-radius: .75rem;
    min-height: 3rem; padding: .75rem 1rem; width: 100%; }
  button.off { background: #d0715e; color: #12140f; }
  li { margin: .7rem 0; }
  ul { list-style: none; padding: 0; margin: 0; }
</style>
</head>
<body>
<main>
  <p class="kicker" id="mode">paper</p>
  <h1>Grock</h1>
  <p class="muted">Il rischio è nel codice. Il modello non decide la size.</p>
  <section class="card">
    <div class="row"><span class="muted">Capitale paper</span><span id="flag" class="muted">attivo</span></div>
    <p class="eq" id="eq">—</p>
    <div style="height:.75rem"></div>
    <button id="pause" type="button">Pausa</button>
  </section>
  <section class="card">
    <h2 style="font-family:Georgia,serif;font-size:1.25rem;margin:0">Posizioni</h2>
    <ul id="pos"></ul>
  </section>
  <section class="card">
    <h2 style="font-family:Georgia,serif;font-size:1.25rem;margin:0">Sentiment</h2>
    <ul id="sent" class="muted"></ul>
  </section>
  <section class="card">
    <h2 style="font-family:Georgia,serif;font-size:1.25rem;margin:0">Perché</h2>
    <ul id="log" class="muted"></ul>
  </section>
</main>
<script>
const token = new URLSearchParams(location.search).get("token") || sessionStorage.getItem("grockToken") || "";
if (token) sessionStorage.setItem("grockToken", token);
const headers = token ? {"X-Dashboard-Token": token, "Content-Type": "application/json"} : {"Content-Type": "application/json"};
async function tick() {
  const r = await fetch("/api/state", {headers});
  if (!r.ok) { document.getElementById("eq").textContent = "accesso negato"; return; }
  const s = await r.json();
  document.getElementById("mode").textContent = s.mode;
  document.getElementById("eq").textContent = Math.round(s.equity).toLocaleString("it-IT") + " USDT";
  document.getElementById("flag").textContent = s.paused ? "in pausa" : "attivo";
  const b = document.getElementById("pause");
  b.textContent = s.paused ? "Riprendi" : "Pausa";
  b.className = s.paused ? "" : "off";
  b.onclick = async () => {
    await fetch("/api/pause", {method:"POST", headers, body: JSON.stringify({paused: !s.paused})});
    tick();
  };
  document.getElementById("pos").innerHTML = (s.positions.length ? s.positions : [{symbol:"nessuna", side:"", qty:""}]).map(p =>
    `<li class="row"><span>${p.symbol.replace(":USDT","")}</span><span>${p.side || ""} ${p.qty || ""}</span></li>`).join("");
  document.getElementById("sent").innerHTML = (s.sentiment || []).map(it =>
    `<li class="row"><span>${it.symbol}</span><span>${Number(it.score).toFixed(2)} ${it.bias || ""}</span></li>`).join("") || "<li>nessuna lettura</li>";
  document.getElementById("log").innerHTML = (s.journal || []).slice().reverse().slice(0, 8).map(j =>
    `<li>${j.action} · ${j.symbol.split("/")[0]} · ${j.detail}</li>`).join("") || "<li>ancora nessun evento</li>";
}
tick();
setInterval(tick, 15000);
</script>
</body>
</html>"""


def serve(bot) -> None:
    token = os.getenv("DASHBOARD_TOKEN", "").strip()
    port = int(os.getenv("DASHBOARD_PORT", "8501"))

    class Handler(BaseHTTPRequestHandler):
        def _auth(self) -> bool:
            if not token:
                return True
            got = self.headers.get("X-Dashboard-Token", "")
            if not got:
                qs = self.path.split("?", 1)[-1] if "?" in self.path else ""
                for part in qs.split("&"):
                    if part.startswith("token="):
                        got = part.split("=", 1)[1]
            return got == token

        def _send(self, code: int, body: bytes, content: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Dashboard-Token")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self._send(204, b"", "text/plain")

        def do_GET(self):
            if not self._auth() and not self.path.startswith("/api") is False:
                pass
            path = self.path.split("?", 1)[0]
            if path == "/api/state":
                if not self._auth():
                    self._send(401, b"{}", "application/json")
                    return
                self._send(200, json.dumps(bot.snapshot()).encode(), "application/json")
                return
            if not self._auth() and token:
                self._send(401, b"token richiesto", "text/plain; charset=utf-8")
                return
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")

        def do_POST(self):
            if self.path.split("?", 1)[0] != "/api/pause":
                self._send(404, b"{}", "application/json")
                return
            if not self._auth():
                self._send(401, b"{}", "application/json")
                return
            n = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(n) if n else b"{}"
            try:
                paused = bool(json.loads(raw.decode() or "{}").get("paused"))
            except json.JSONDecodeError:
                paused = True
            bot.set_paused(paused)
            self._send(200, json.dumps({"paused": paused}).encode(), "application/json")

        def log_message(self, fmt, *args):
            return

    httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=httpd.serve_forever, name="grock-phone", daemon=True).start()
