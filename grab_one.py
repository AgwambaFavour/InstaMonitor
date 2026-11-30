"""Grab the newest video post from one monitored account, download it like the
monitor does, then run the pipeline on it (no Telegram send). Leaves state.json alone.

Usage: python grab_one.py <account> [--send]
"""
import json
import sys
from pathlib import Path

if len(sys.argv) < 2 or sys.argv[1].startswith("--"):
    sys.exit(__doc__)
project = Path(__file__).resolve().parent
account = sys.argv[1].lstrip("@")

import instaloader
import monitor  # sets up logging + login helpers
import pipeline

cfg = json.loads((project / "config.json").read_text(encoding="utf-8"))
L = monitor.make_loader(cfg)

profile = instaloader.Profile.from_username(L.context, account)
profile._has_full_metadata = True

post = None
for i, p in enumerate(profile.get_posts()):
    if p.is_video and not p.is_pinned:
        post = p
        break
    if i >= 20:
        break
if post is None:
    sys.exit(f"No video found in the latest 20 posts of @{account}")

monitor.log.info("[%s] picked %s  https://instagram.com/p/%s/", account, post.date_utc, post.shortcode)
L.download_post(post, target=account)

stem = post.date_utc.strftime("%Y-%m-%d_%H-%M-%S") + "_UTC"
files = sorted((project / cfg.get("download_dir", "downloads") / account).glob(stem + "*"))
print("Downloaded:", *files, sep="\n  ")

videos = [f for f in files if f.suffix.lower() == ".mp4"]
txt = next((f for f in files if f.suffix.lower() == ".txt"), None)
caption = txt.read_text(encoding="utf-8", errors="replace").strip() if txt else ""
for v in videos:
    print("Processed:", pipeline.process_video(v, account, cfg, caption, send="--send" in sys.argv))
