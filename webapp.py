"""InstaMonitor web app: review processed videos from your phone.

  - Watch each processed video in the browser (streams, seekable).
  - Download it, or share it straight to the Instagram app from your phone.
  - Not right yet? Send it back to the processing queue with changes
    (your own caption text, reword on/off, extra words to censor, ...).
  - New downloads that were never processed can be queued from here too.

Run:   python webapp.py            (or start-webapp.bat)
Open:  http://localhost:8000 on this PC, or http://<this PC's IP>:8000 on your phone
       (same Wi-Fi). The password is WEB_PASSWORD in secrets.json; one is generated
       and printed on first start if you have not set it.
"""
import json
import logging
import os
import queue
import re
import secrets as pysecrets
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import timedelta
from functools import wraps
from pathlib import Path

from flask import (Flask, abort, flash, jsonify, redirect, render_template, request,
                   send_file, session, url_for)

BASE = Path(__file__).resolve().parent
CONFIG_FILE = BASE / "config.json"
SECRETS_FILE = BASE / "secrets.json"
DB_FILE = BASE / "webapp.db"
CACHE_DIR = BASE / ".webcache"
PORT = int(os.environ.get("WEB_PORT", "8000"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(message)s",
    handlers=[logging.FileHandler(BASE / "webapp.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("monitor")  # same logger name the pipeline writes to

import censor  # noqa: E402  (after logging is set up)
import pipeline  # noqa: E402

VERSIONED = re.compile(r"\.v\d+$")  # files this app writes: <stem>.v3.mp4
STATUSES = {
    "review": "To review",
    "queued": "In queue",
    "processing": "Processing",
    "new": "New downloads",
    "failed": "Failed",
    "approved": "Approved",
    "posted": "Posted",
}


# ---------------------------------------------------------------- secrets / config

def load_secrets():
    try:
        return json.loads(SECRETS_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def ensure_web_secrets():
    """Make sure secrets.json has a login password and a session key."""
    data = load_secrets()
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
    return os.environ.get("WEB_PASSWORD") or data["WEB_PASSWORD"], data["WEB_SECRET_KEY"]


def load_cfg():
    return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- database

def db():
    con = sqlite3.connect(DB_FILE, timeout=30)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with db() as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("""
            CREATE TABLE IF NOT EXISTS videos (
                id INTEGER PRIMARY KEY,
                account TEXT NOT NULL,
                name TEXT NOT NULL,
                source TEXT,
                output TEXT,
                status TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 0,
                captions TEXT DEFAULT '[]',
                censored TEXT DEFAULT '[]',
                overrides TEXT DEFAULT '{}',
                notes TEXT DEFAULT '',
                post_caption TEXT DEFAULT '',
                ig_caption TEXT DEFAULT '',
                error TEXT DEFAULT '',
                created REAL NOT NULL,
                updated REAL NOT NULL,
                UNIQUE(account, name)
            )""")


def get_video(vid):
    with db() as con:
        return con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()


def update_video(vid, **fields):
    fields["updated"] = time.time()
    cols = ", ".join(f"{k}=?" for k in fields)
    with db() as con:
        con.execute(f"UPDATE videos SET {cols} WHERE id=?", (*fields.values(), vid))


def rel(path):
    return str(Path(path).resolve().relative_to(BASE)).replace("\\", "/")


def scan():
    """Pick up videos the monitor downloaded or processed since the last look."""
    cfg = load_cfg()
    dl_dir = BASE / cfg.get("download_dir", "downloads")
    out_dir = BASE / pipeline.settings(cfg)["output_dir"]
    found = {}
    for path in dl_dir.glob("*/*.mp4"):
        found.setdefault((path.parent.name, path.name), {})["source"] = path
    for path in out_dir.glob("*/*.mp4"):
        if not VERSIONED.search(path.stem):
            found.setdefault((path.parent.name, path.name), {})["output"] = path
    now = time.time()
    with db() as con:
        known = {(r["account"], r["name"]): r for r in con.execute("SELECT * FROM videos")}
        for (account, name), paths in found.items():
            src, out = paths.get("source"), paths.get("output")
            row = known.get((account, name))
            if row is None:
                caption = ""
                if src:
                    txt = src.with_suffix(".txt")
                    if txt.exists():
                        caption = txt.read_text(encoding="utf-8", errors="replace").strip()
                con.execute(
                    "INSERT INTO videos (account, name, source, output, status, version, post_caption, created, updated)"
                    " VALUES (?,?,?,?,?,?,?,?,?)",
                    (account, name, rel(src) if src else None, rel(out) if out else None,
                     "review" if out else "new", 1 if out else 0, caption,
                     (src or out).stat().st_mtime, now))
            elif out and not row["output"]:
                # The monitor processed something we only knew as a download.
                con.execute("UPDATE videos SET output=?, status='review', version=1, updated=? WHERE id=?",
                            (rel(out), now, row["id"]))


# ---------------------------------------------------------------- processing queue

jobs = queue.Queue()


def enqueue(vid):
    update_video(vid, status="queued", error="")
    jobs.put(vid)


def make_ig_caption(row, cfg):
    s = pipeline.settings(cfg)
    text = row["post_caption"] or " ".join(c["new"] for c in json.loads(row["captions"] or "[]"))
    if row["post_caption"]:
        text = pipeline.reword(text, s["reword"])
    text = censor.censor_text(text, cfg, row["account"])
    if not censor.credit_removal_allowed(cfg, row["account"]):
        text = f"{text}\n\nSource: @{row['account']}".strip()
    return text


def run_job(vid):
    row = get_video(vid)
    if not row or row["status"] != "queued":
        return
    if not row["source"] or not (BASE / row["source"]).exists():
        update_video(vid, status="failed", error="The original download is missing, so it can't be reprocessed.")
        return
    update_video(vid, status="processing")
    try:
        cfg = load_cfg()
        overrides = json.loads(row["overrides"] or "{}")
        version = row["version"] + 1
        out_dir = BASE / pipeline.settings(cfg)["output_dir"] / row["account"]
        out = out_dir / f"{Path(row['name']).stem}.v{version}.mp4"
        report = {}
        log.info("[%s] web: processing %s (version %d)", row["account"], row["name"], version)
        pipeline.process_video(BASE / row["source"], row["account"], cfg, send=False,
                               overrides=overrides, out=out, report=report)
        old = row["output"]
        update_video(vid, status="review", output=rel(out), version=version,
                     captions=json.dumps(report.get("captions", [])),
                     censored=json.dumps(report.get("censored", [])))
        if not row["ig_caption"]:
            row = get_video(vid)
            update_video(vid, ig_caption=make_ig_caption(row, pipeline.apply_overrides(cfg, overrides)))
        if old and VERSIONED.search(Path(old).stem):  # keep monitor output, drop our older versions
            try:
                (BASE / old).unlink()
            except OSError:
                pass
        log.info("[%s] web: %s ready for review", row["account"], out.name)
    except Exception as e:
        log.exception("[%s] web: processing %s failed", row["account"], row["name"])
        update_video(vid, status="failed", error=f"{type(e).__name__}: {e}")


def worker():
    while True:
        vid = jobs.get()
        try:
            run_job(vid)
        except Exception:
            log.exception("web worker error")


def restart_pending():
    with db() as con:
        ids = [r["id"] for r in con.execute(
            "SELECT id FROM videos WHERE status IN ('queued','processing') ORDER BY updated")]
    for vid in ids:
        enqueue(vid)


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
    row = get_video(vid)
    if row is None:
        abort(404)
    return row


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
    scan()
    tab = request.args.get("tab", "review")
    with db() as con:
        counts = dict(con.execute("SELECT status, COUNT(*) FROM videos GROUP BY status").fetchall())
        if tab == "queue":
            rows = con.execute("SELECT * FROM videos WHERE status IN ('queued','processing','failed')"
                               " ORDER BY status='failed', updated").fetchall()
        else:
            rows = con.execute("SELECT * FROM videos WHERE status=? ORDER BY created DESC",
                               (tab,)).fetchall()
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
    return render_template("video.html", v=row, statuses=STATUSES,
                           captions=json.loads(row["captions"] or "[]"),
                           censored=json.loads(row["censored"] or "[]"),
                           overrides=json.loads(row["overrides"] or "{}"),
                           cfg=load_cfg())


def media_path(row, original=False):
    p = row["source"] if original or not row["output"] else row["output"]
    if not p or not (BASE / p).exists():
        abort(404)
    return BASE / p


@app.route("/media/<int:vid>")
@login_required
def media(vid):
    row = row_or_404(vid)
    path = media_path(row, original=request.args.get("original") == "1")
    name = f"{row['account']}_{Path(row['name']).stem}.mp4"
    return send_file(path, mimetype="video/mp4", conditional=True, max_age=0,
                     as_attachment=request.args.get("dl") == "1", download_name=name)


@app.route("/thumb/<int:vid>")
@login_required
def thumb(vid):
    row = row_or_404(vid)
    src = media_path(row)
    CACHE_DIR.mkdir(exist_ok=True)
    jpg = CACHE_DIR / f"{vid}_{row['version']}.jpg"
    if not jpg.exists():
        subprocess.run([pipeline.FFMPEG, "-v", "error", "-y", "-ss", "1", "-i", str(src), "-frames:v", "1",
                        "-vf", "scale=360:-2", str(jpg)], capture_output=True)
    if not jpg.exists():
        abort(404)
    return send_file(jpg, mimetype="image/jpeg", max_age=3600)


@app.route("/api/v/<int:vid>")
@login_required
def api_video(vid):
    row = row_or_404(vid)
    ahead = 0
    if row["status"] == "queued":
        with db() as con:
            ahead = con.execute("SELECT COUNT(*) FROM videos WHERE status IN ('queued','processing') AND updated<?",
                                (row["updated"],)).fetchone()[0]
    return jsonify(status=row["status"], version=row["version"], ahead=ahead, error=row["error"])


@app.route("/v/<int:vid>/process", methods=["POST"])
@login_required
def process(vid):
    row = row_or_404(vid)
    if row["status"] in ("queued", "processing"):
        flash("Already in the queue.")
    elif not row["source"]:
        flash("The original download for this video isn't on disk, so it can't be processed again.")
    else:
        enqueue(vid)
        flash("Added to the processing queue.")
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
    update_video(vid, overrides=json.dumps(overrides), notes=notes)
    if not row["source"]:
        flash("Saved, but the original download isn't on disk, so it can't be processed again.")
    elif row["status"] in ("queued", "processing"):
        flash("Saved. It's already in the queue; the new settings apply when it runs.")
    else:
        enqueue(vid)
        flash("Sent back to the processing queue.")
    return redirect(url_for("video", vid=vid))


@app.route("/v/<int:vid>/status", methods=["POST"])
@login_required
def set_status(vid):
    row = row_or_404(vid)
    new = request.form.get("status")
    if new in ("approved", "posted", "review") and row["output"]:
        update_video(vid, status=new)
        flash({"approved": "Approved.", "posted": "Marked as posted.", "review": "Moved back to review."}[new])
    return redirect(request.form.get("back") or url_for("video", vid=vid))


@app.route("/v/<int:vid>/caption", methods=["POST"])
@login_required
def save_caption(vid):
    row_or_404(vid)
    update_video(vid, ig_caption=request.form.get("ig_caption", "").strip())
    flash("Caption saved.")
    return redirect(url_for("video", vid=vid))


def lan_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # no packet is sent; just picks the LAN interface
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


init_db()

if __name__ == "__main__":
    scan()
    threading.Thread(target=worker, daemon=True).start()
    restart_pending()
    print(f"\n  InstaMonitor web app\n    On this PC:   http://localhost:{PORT}\n"
          f"    On your phone (same Wi-Fi):  http://{lan_ip()}:{PORT}\n")
    try:
        from waitress import serve
        serve(app, host="0.0.0.0", port=PORT, threads=8)
    except ImportError:
        app.run(host="0.0.0.0", port=PORT, threaded=True)
