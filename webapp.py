"""InstaMonitor web app: review processed videos from your phone.

  - Watch each processed video in the browser (streams, seekable).
  - Download it, or share it straight to the Instagram app from your phone.
  - Not right yet? Send it back to the processing queue with changes
    (your own caption text, reword on/off, extra words to censor, ...).
  - New downloads that were never processed can be queued from here too.

Records live in Supabase Postgres and processed videos in Supabase Storage (see store.py),
so this website only needs Supabase. The work that needs this PC (processing, uploads,
deleting originals) is in worker.py.

Run:   python webapp.py              website + worker (on this PC; or start-webapp.bat)
       python webapp.py --web-only   website only (when the worker runs elsewhere)
Open:  http://localhost:8000 on this PC, or http://<this PC's IP>:8000 on your phone
       (same Wi-Fi). The password is WEB_PASSWORD in secrets.json; one is generated
       and printed on first start if you have not set it.
"""
import json
import logging
import os
import re
import secrets as pysecrets
import socket
import sys
import threading
import time
from datetime import timedelta
from functools import wraps
from pathlib import Path

from flask import (Flask, abort, flash, jsonify, redirect, render_template, request,
                   send_file, session, url_for)

import store

BASE = Path(__file__).resolve().parent
CONFIG_FILE = BASE / "config.json"
SECRETS_FILE = BASE / "secrets.json"
PORT = int(os.environ.get("WEB_PORT", "8000"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(message)s",
    handlers=[logging.FileHandler(BASE / "webapp.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("monitor")

STATUSES = {
    "review": "To review",
    "queued": "In queue",
    "processing": "Processing",
    "new": "New downloads",
    "failed": "Failed",
    "approved": "Approved",
    "posted": "Posted",
}
PIPELINE_DEFAULTS = {"reword": "claude", "caption_scale": 0.8, "watermark_text": ""}


# ---------------------------------------------------------------- secrets / config

def ensure_web_secrets():
    """Make sure there is a login password and a session key."""
    if os.environ.get("WEB_PASSWORD") and os.environ.get("WEB_SECRET_KEY"):
        return os.environ["WEB_PASSWORD"], os.environ["WEB_SECRET_KEY"]
    try:
        data = json.loads(SECRETS_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        data = {}
    changed = False
    if not (os.environ.get("WEB_PASSWORD") or data.get("WEB_PASSWORD")):
        data["WEB_PASSWORD"] = pysecrets.token_urlsafe(9)
        print("\n  No WEB_PASSWORD set. Generated one and saved it to secrets.json:")
        print(f"    {data['WEB_PASSWORD']}\n  (change it there any time)\n")
        changed = True
    if not data.get("WEB_SECRET_KEY"):
        data["WEB_SECRET_KEY"] = pysecrets.token_hex(32)
        changed = True
    if changed:
        SECRETS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return (os.environ.get("WEB_PASSWORD") or data["WEB_PASSWORD"],
            os.environ.get("WEB_SECRET_KEY") or data["WEB_SECRET_KEY"])


def load_cfg():
    return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))


def delete_originals_enabled(cfg=None):
    return (cfg or load_cfg()).get("webapp", {}).get("delete_original_after_download", True)


# ---------------------------------------------------------------- web

app = Flask(__name__)
PASSWORD, app.secret_key = ensure_web_secrets()
app.config.update(SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_HTTPONLY=True,
                  PERMANENT_SESSION_LIFETIME=timedelta(days=30))


def login_required(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        if not session.get("ok"):
            if request.path.startswith(("/api/", "/media/", "/thumb/")):
                abort(401)
            return redirect(url_for("login", next=request.path))
        return fn(*a, **kw)
    return wrapper


def row_or_404(vid):
    row = store.get_video(vid)
    if row is None:
        abort(404)
    return row


def local_file(path):
    """A file on this PC, if the website happens to run here."""
    return BASE / path if path and (BASE / path).exists() else None


def enqueue(vid):
    store.update_video(vid, status="queued", error="")


@app.template_filter("ago")
def ago(ts):
    s = int(time.time() - ts)
    for unit, n in (("d", 86400), ("h", 3600), ("m", 60)):
        if s >= n:
            return f"{s // n}{unit} ago"
    return "just now"


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        if pysecrets.compare_digest(request.form.get("password", ""), PASSWORD):
            session.clear()
            session.permanent = True
            session["ok"] = True
            nxt = request.args.get("next", "/")
            return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else "/")
        time.sleep(1.5)
        flash("Wrong password.")
    return render_template("login.html")


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def index():
    tab = request.args.get("tab", "review")
    counts = {r["status"]: r["n"] for r in store.q("SELECT status, COUNT(*) AS n FROM videos GROUP BY status")}
    if tab == "queue":
        rows = store.q("SELECT * FROM videos WHERE status IN ('queued','processing','failed')"
                       " ORDER BY status='failed', updated")
    else:
        rows = store.q("SELECT * FROM videos WHERE status=%s ORDER BY created DESC", (tab,))
    tabs = [("review", "To review", counts.get("review", 0)),
            ("queue", "Queue", sum(counts.get(s, 0) for s in ("queued", "processing", "failed"))),
            ("new", "New downloads", counts.get("new", 0)),
            ("approved", "Approved", counts.get("approved", 0)),
            ("posted", "Posted", counts.get("posted", 0))]
    return render_template("index.html", rows=rows, tab=tab, tabs=tabs, statuses=STATUSES)


@app.route("/v/<int:vid>")
@login_required
def video(vid):
    row = row_or_404(vid)
    cfg = load_cfg()
    cfg["pipeline"] = {**PIPELINE_DEFAULTS, **cfg.get("pipeline", {})}
    return render_template("video.html", v=row, statuses=STATUSES, cfg=cfg,
                           delete_originals=delete_originals_enabled(cfg),
                           playable=bool(row["remote"] or local_file(row["output"]) or local_file(row["source"])),
                           has_original=bool(local_file(row["source"])),
                           captions=json.loads(row["captions"] or "[]"),
                           censored=json.loads(row["censored"] or "[]"),
                           overrides=json.loads(row["overrides"] or "{}"))


def mark_kept(row):
    fields = {"kept": row["kept"] or time.time()}
    if row["status"] == "review":
        fields["status"] = "approved"
    store.update_video(row["id"], **fields)  # the worker on the PC then deletes the original


@app.route("/media/<int:vid>")
@login_required
def media(vid):
    row = row_or_404(vid)
    name = f"{row['account']}_{Path(row['name']).stem}.mp4"
    download = request.args.get("dl") == "1"
    if request.args.get("original") == "1":
        path = local_file(row["source"]) or abort(404)
        return send_file(path, mimetype="video/mp4", conditional=True, max_age=0)
    if download and (row["remote"] or row["output"]):
        mark_kept(row)
    if row["remote"]:
        return redirect(store.signed_url(row["remote"], download=name if download else None))
    path = local_file(row["output"]) or local_file(row["source"]) or abort(404)
    return send_file(path, mimetype="video/mp4", conditional=True, max_age=0,
                     as_attachment=download, download_name=name)


@app.route("/thumb/<int:vid>")
@login_required
def thumb(vid):
    row = row_or_404(vid)
    if not row["thumb"]:
        abort(404)
    resp = redirect(store.signed_url(row["thumb"], expires=86400))
    resp.headers["Cache-Control"] = "private, max-age=3600"
    return resp


@app.route("/api/v/<int:vid>")
@login_required
def api_video(vid):
    row = row_or_404(vid)
    ahead = 0
    if row["status"] == "queued":
        ahead = store.q("SELECT COUNT(*) AS n FROM videos WHERE status IN ('queued','processing') AND updated<%s",
                        (row["updated"],), one=True)["n"]
    return jsonify(status=row["status"], version=row["version"], ahead=ahead, error=row["error"])


@app.route("/v/<int:vid>/process", methods=["POST"])
@login_required
def process(vid):
    row = row_or_404(vid)
    if row["status"] in ("queued", "processing"):
        flash("Already in the queue.")
    elif not row["source"]:
        flash("The original download for this video is gone, so it can't be processed again.")
    else:
        enqueue(vid)
        flash("Added to the processing queue. It runs on your PC, so the PC needs to be on.")
    return redirect(url_for("video", vid=vid))


@app.route("/v/<int:vid>/send-back", methods=["POST"])
@login_required
def send_back(vid):
    row = row_or_404(vid)
    f = request.form
    overrides = {
        "captions": [c.strip() for c in f.getlist("caption")],
        "reword": f.get("reword") or None,
        "censor_enabled": {"on": True, "off": False}.get(f.get("censor")),
        "extra_censor_words": [w.strip() for w in re.split(r"[,\n]", f.get("extra_censor_words", ""))
                               if w.strip()],
        "caption_scale": f.get("caption_scale") or None,
        "watermark_text": f.get("watermark_text") if f.get("watermark_text", "").strip() else None,
    }
    try:
        if overrides["caption_scale"]:
            overrides["caption_scale"] = min(2.0, max(0.3, float(overrides["caption_scale"])))
    except ValueError:
        overrides["caption_scale"] = None
    note = f.get("note", "").strip()
    notes = row["notes"]
    if note:
        notes = (notes + "\n" if notes else "") + f"v{row['version']}: {note}"
    store.update_video(vid, overrides=json.dumps(overrides), notes=notes)
    if not row["source"]:
        flash("Saved, but the original download is gone, so it can't be processed again.")
    elif row["status"] in ("queued", "processing"):
        flash("Saved. It's already in the queue; the new settings apply when it runs.")
    else:
        enqueue(vid)
        flash("Sent back to the processing queue. It runs on your PC, so the PC needs to be on.")
    return redirect(url_for("video", vid=vid))


@app.route("/v/<int:vid>/status", methods=["POST"])
@login_required
def set_status(vid):
    row = row_or_404(vid)
    new = request.form.get("status")
    if new in ("approved", "posted", "review") and (row["remote"] or row["output"]):
        store.update_video(vid, status=new)
        flash({"approved": "Approved.", "posted": "Marked as posted.", "review": "Moved back to review."}[new])
    return redirect(url_for("video", vid=vid))


@app.route("/v/<int:vid>/kept", methods=["POST"])
@login_required
def kept(vid):
    """Called by the page after the share sheet succeeds."""
    row = row_or_404(vid)
    if row["remote"] or row["output"]:
        mark_kept(row)
    return jsonify(ok=True)


@app.route("/v/<int:vid>/caption", methods=["POST"])
@login_required
def save_caption(vid):
    row_or_404(vid)
    store.update_video(vid, ig_caption=request.form.get("ig_caption", "").strip())
    flash("Caption saved.")
    return redirect(url_for("video", vid=vid))


def lan_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # no packet is sent; just picks the LAN interface
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


if __name__ == "__main__":
    store.init()
    if "--web-only" not in sys.argv:
        import worker
        threading.Thread(target=worker.run_forever, daemon=True).start()
    print(f"\n  InstaMonitor web app\n    On this PC:   http://localhost:{PORT}\n"
          f"    On your phone (same Wi-Fi):  http://{lan_ip()}:{PORT}\n")
    try:
        from waitress import serve
        serve(app, host="0.0.0.0", port=PORT, threads=8)
    except ImportError:
        app.run(host="0.0.0.0", port=PORT, threaded=True)
