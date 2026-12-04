"""The part of the web app that has to run on this PC.

  - finds videos the monitor downloaded or processed and records them online
  - processes videos you queued from the web app (OCR, censoring, captions)
  - uploads processed videos and thumbnails to Supabase Storage
  - deletes the original download once you've kept (downloaded/shared) a video

webapp.py starts this automatically when you run it on the PC. If the website is
hosted elsewhere, run it on its own:   python worker.py
"""
import json
import logging
import re
import subprocess
import sys
import time
from pathlib import Path

import store

BASE = Path(__file__).resolve().parent
CONFIG_FILE = BASE / "config.json"
CACHE_DIR = BASE / ".webcache"
VERSIONED = re.compile(r"\.v\d+$")  # files this app writes: <stem>.v3.mp4
SCAN_EVERY = 30  # seconds

log = logging.getLogger("monitor")  # same logger name the pipeline writes to

import censor  # noqa: E402
import pipeline  # noqa: E402


def load_cfg():
    return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))


def rel(path):
    return str(Path(path).resolve().relative_to(BASE)).replace("\\", "/")


# ---------------------------------------------------------------- discovery

def scan():
    """Record videos the monitor downloaded or processed since the last look."""
    cfg = load_cfg()
    dl_dir = BASE / cfg.get("download_dir", "downloads")
    out_dir = BASE / pipeline.settings(cfg)["output_dir"]
    found = {}
    for path in dl_dir.glob("*/*.mp4"):
        found.setdefault((path.parent.name, path.name), {})["source"] = path
    for path in out_dir.glob("*/*.mp4"):
        if not VERSIONED.search(path.stem):
            found.setdefault((path.parent.name, path.name), {})["output"] = path
    if not found:
        return
    known = {(r["account"], r["name"]): r for r in store.q("SELECT * FROM videos")}
    now = time.time()
    for (account, name), paths in found.items():
        src, out = paths.get("source"), paths.get("output")
        row = known.get((account, name))
        if row is None:
            caption = ""
            if src and src.with_suffix(".txt").exists():
                caption = src.with_suffix(".txt").read_text(encoding="utf-8", errors="replace").strip()
            store.q("INSERT INTO videos (account, name, source, output, status, version, post_caption,"
                    " created, updated) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                    (account, name, rel(src) if src else None, rel(out) if out else None,
                     "review" if out else "new", 1 if out else 0, caption,
                     (src or out).stat().st_mtime, now))
            log.info("[%s] web: found %s", account, name)
        elif src and not row["source"] and not row["kept"]:
            store.update_video(row["id"], source=rel(src))
        elif out and not row["output"]:
            # The monitor processed something we only knew as a download.
            store.update_video(row["id"], output=rel(out), status="review", version=1)


# ---------------------------------------------------------------- uploads

def make_thumb(video, jpg):
    CACHE_DIR.mkdir(exist_ok=True)
    subprocess.run([pipeline.FFMPEG, "-v", "error", "-y", "-ss", "1", "-i", str(video), "-frames:v", "1",
                    "-vf", "scale=360:-2", str(jpg)], capture_output=True)
    return jpg.exists()


def sync_uploads():
    """Upload processed videos and thumbnails that aren't online yet."""
    rows = store.q("SELECT * FROM videos WHERE status NOT IN ('queued','processing')"
                   " AND ((output IS NOT NULL AND remote IS NULL AND error NOT LIKE 'Too big%%')"
                   "      OR thumb IS NULL)")
    for row in rows:
        try:
            upload_row(row)
        except Exception as e:
            log.warning("[%s] upload of %s failed, will retry: %s", row["account"], row["name"], e)


def upload_row(row):
    stem = Path(row["name"]).stem
    out = BASE / row["output"] if row["output"] else None
    fields = {}
    if out and out.exists() and not row["remote"]:
        size = out.stat().st_size
        if size > store.MAX_UPLOAD:
            store.update_video(row["id"], error=f"Too big to upload ({size // 2**20} MB, limit 50 MB); "
                                                "it can only be watched while the PC is on.")
        else:
            remote = f"{row['account']}/{stem}.v{row['version']}.mp4"
            store.upload(out, remote, "video/mp4")
            fields.update(remote=remote, size=size)
            log.info("[%s] uploaded %s", row["account"], remote)
    if not row["thumb"] or fields.get("remote"):
        video = out if out and out.exists() else (BASE / row["source"] if row["source"] else None)
        if video and video.exists():
            jpg = CACHE_DIR / f"{row['id']}_{row['version']}.jpg"
            if make_thumb(video, jpg):
                thumb = f"{row['account']}/{stem}.v{row['version']}.jpg"
                store.upload(jpg, thumb, "image/jpeg")
                fields["thumb"] = thumb
                if row["thumb"] and row["thumb"] != thumb:
                    store.delete(row["thumb"])
    if fields:
        store.update_video(row["id"], **fields)


# ---------------------------------------------------------------- processing

def make_ig_caption(row, cfg):
    s = pipeline.settings(cfg)
    text = row["post_caption"] or " ".join(c["new"] for c in json.loads(row["captions"] or "[]"))
    if row["post_caption"]:
        text = pipeline.reword(text, s["reword"])
    text = censor.censor_text(text, cfg, row["account"])
    if not censor.credit_removal_allowed(cfg, row["account"]):
        text = f"{text}\n\nSource: @{row['account']}".strip()
    return text


def claim_job():
    return store.q("UPDATE videos SET status='processing', updated=%s WHERE id = ("
                   " SELECT id FROM videos WHERE status='queued' ORDER BY updated LIMIT 1"
                   " FOR UPDATE SKIP LOCKED) RETURNING *", (time.time(),), one=True)


def run_job(row):
    vid = row["id"]
    if not row["source"] or not (BASE / row["source"]).exists():
        store.update_video(vid, status="failed", error="The original download is missing, so it can't be processed.")
        return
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
        fields = dict(output=rel(out), version=version, remote=None, error="",
                      captions=json.dumps(report.get("captions", [])),
                      censored=json.dumps(report.get("censored", [])))
        if not row["ig_caption"]:
            fields["ig_caption"] = make_ig_caption({**row, **fields}, pipeline.apply_overrides(cfg, overrides))
        store.update_video(vid, **fields)
        upload_row(store.get_video(vid))  # online before it shows up for review
        store.update_video(vid, status="review")
        store.delete(row["remote"])
        old = row["output"]
        if old and VERSIONED.search(Path(old).stem):  # keep monitor output, drop our older versions
            try:
                (BASE / old).unlink()
            except OSError:
                pass
        log.info("[%s] web: %s ready for review", row["account"], out.name)
    except Exception as e:
        log.exception("[%s] web: processing %s failed", row["account"], row["name"])
        store.update_video(vid, status="failed", error=f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------- cleanup

def delete_originals_enabled(cfg=None):
    """config.json -> "webapp": {"delete_original_after_download": true} (the default)."""
    return (cfg or load_cfg()).get("webapp", {}).get("delete_original_after_download", True)


def delete_kept_originals():
    """Delete the original download of every kept video whose processed version is safely online.
    Files that can't be removed yet (open in a player) are retried later."""
    if not delete_originals_enabled():
        return
    rows = store.q("SELECT * FROM videos WHERE kept IS NOT NULL AND source IS NOT NULL"
                   " AND status NOT IN ('queued','processing')")
    for row in rows:
        out = BASE / row["output"] if row["output"] else None
        if not (row["remote"] or (out and out.exists())):
            continue  # never delete the original unless the processed video exists somewhere
        src = BASE / row["source"]
        stem = src.name[:-len(src.suffix)]
        leftovers = []
        for f in src.parent.glob(stem + "*"):  # video plus instaloader's .txt/.jpg/.json.xz
            if f.name.split(".")[0] != stem.split(".")[0]:
                continue
            try:
                f.unlink()
            except OSError:
                leftovers.append(f)
        if any(f.suffix.lower() == ".mp4" for f in leftovers):
            continue
        store.update_video(row["id"], source=None)
        log.info("[%s] deleted original %s (processed video kept)", row["account"], src.name)


# ---------------------------------------------------------------- loop

def run_forever():
    store.init()
    # A job that was running when the PC stopped goes back in the queue.
    store.q("UPDATE videos SET status='queued' WHERE status='processing'")
    log.info("Worker started")
    last_scan = 0
    while True:
        try:
            if time.time() - last_scan > SCAN_EVERY:
                scan()
                sync_uploads()
                last_scan = time.time()
            job = claim_job()
            if job:
                run_job(job)
                continue
            delete_kept_originals()
        except Exception:
            log.exception("worker error; retrying shortly")
            time.sleep(20)
        time.sleep(5)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(message)s",
        handlers=[logging.FileHandler(BASE / "worker.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)],
    )
    run_forever()
