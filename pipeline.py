"""Video pipeline: re-caption a downloaded video, add your watermark, send to Telegram.

For each video:
  1. Sample a few frames and OCR them.
  2. Split the text found into *protected* text (the source account's handle, anything
     with "@", and any `protected_terms` from config) and *caption* text (the rest of
     the on-screen text that stays put across frames).
  3. Cover only the caption area with white and draw the reworded caption on it,
     smaller. Protected text is never covered: caption boxes that overlap it are dropped.
  3b. If "censor" is enabled, cover marked words, brands and logos (see censor.py).
  4. Add your watermark in a free corner that doesn't cover the source credit.
  5. Send the result to Telegram.

Standalone test:
    python pipeline.py path/to/video.mp4 source_account [--no-send]
"""
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import imageio_ffmpeg
import requests
from PIL import Image, ImageDraw, ImageFont

import censor  # imports pipeline back; only used at call time, so the cycle is safe

log = logging.getLogger("monitor")
BASE = Path(__file__).resolve().parent
SECRETS_FILE = BASE / "secrets.json"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

DEFAULTS = {
    "enabled": False,
    "font_file": "C:/Windows/Fonts/arialbd.ttf",
    "caption_scale": 0.8,          # new caption text size relative to the original line height
    "caption_color": "black",
    "cover_color": "white",
    "watermark_text": "",
    "watermark_image": "",          # PNG with transparency; used instead of text if set
    "watermark_opacity": 0.85,
    "watermark_scale": 0.035,       # text height as a fraction of video height
    "reword": "claude",            # "claude" or "none"
    "protected_terms": [],          # extra words that must never be covered (blog names etc.)
    "output_dir": "processed",
    "send_to_telegram": True,
    "sample_frames": 6,
}

_ocr = None


def settings(cfg):
    s = dict(DEFAULTS)
    s.update(cfg.get("pipeline", {}))
    return s


def secret(name):
    """Read a secret from the environment, then secrets.json (git-ignored)."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        return json.loads(SECRETS_FILE.read_text(encoding="utf-8")).get(name, "")
    except (FileNotFoundError, json.JSONDecodeError):
        return ""


# ---------------------------------------------------------------- OCR

def get_ocr():
    global _ocr
    if _ocr is None:
        logging.getLogger("RapidOCR").setLevel(logging.WARNING)
        from rapidocr import RapidOCR
        _ocr = RapidOCR()
    return _ocr


def sample_frames(video, n, workdir):
    """Grab up to n frames spread over the first part of the video."""
    pattern = str(Path(workdir) / "f_%02d.png")
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(video), "-vf", "fps=1",
                    "-frames:v", str(n), pattern], check=True)
    return sorted(Path(workdir).glob("f_*.png"))


def ocr_frame(path):
    r = get_ocr()(str(path))
    out = []
    if r.boxes is None:
        return out
    for box, txt, score in zip(r.boxes, r.txts, r.scores):
        if score < 0.6 or not txt.strip():
            continue
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        out.append({"text": txt.strip(), "box": (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))})
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0


def overlaps(a, b, pad=0):
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def is_protected(text, terms):
    if "@" in text:
        return True
    t = norm(text)
    return any(term and term in t for term in terms)


def analyse(frames, account, extra_terms, censored=()):
    """Return (caption_blocks, protected_boxes) from OCR over several frames.

    Each caption block is a list of OCR lines that sit together (a paragraph). Lines that
    contain a censored term are left out; the censor covers those itself.
    """
    terms = [norm(account)] + [norm(x) for x in extra_terms]
    censored = [norm(c) for c in censored if norm(c)]
    per_frame = [ocr_frame(f) for f in frames]
    protected = [i["box"] for items in per_frame for i in items if is_protected(i["text"], terms)]

    # Caption = unprotected text that sits in the same place in at least half the frames.
    need = max(1, len(per_frame) // 2)
    best = max(per_frame, key=len) if per_frame else []
    caption = []
    for item in best:
        if is_protected(item["text"], terms) or any(c in norm(item["text"]) for c in censored):
            continue
        hits = sum(any(iou(item["box"], o["box"]) > 0.5 for o in items) for items in per_frame)
        if hits >= need:
            caption.append(item)

    # Never cover protected text: drop any caption line that touches it.
    caption = [c for c in caption if not any(overlaps(c["box"], p, pad=6) for p in protected)]
    return caption_blocks(caption), protected


def caption_blocks(items, min_words=3):
    """Group caption lines into paragraphs: lines stacked close together that overlap sideways.

    Blocks with fewer than `min_words` words are dropped. Those are usually signs, banners
    or UI labels inside the video ("COMM", "X.com"), not a caption.
    """
    blocks = []
    for it in sorted(items, key=lambda c: (c["box"][1], c["box"][0])):
        x0, y0, x1, y1 = it["box"]
        line_h = y1 - y0
        for b in blocks:
            last = b[-1]["box"]
            gap = y0 - last[3]
            sideways = min(x1, last[2]) - max(x0, last[0]) > 0
            if -line_h <= gap <= 0.8 * line_h and sideways:
                b.append(it)
                break
        else:
            blocks.append([it])
    return [b for b in blocks if sum(len(i["text"].split()) for i in b) >= min_words]


def block_text(block):
    return " ".join(i["text"] for i in sorted(block, key=lambda c: (c["box"][1], c["box"][0])))


# ---------------------------------------------------------------- rewording

def reword(text, mode):
    if mode != "claude" or not text.strip():
        return text
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=secret("ANTHROPIC_API_KEY") or None)
        resp = client.messages.create(
            model="claude-opus-5-5",
            max_tokens=1024,
            output_config={"effort": "low"},
            system=("You rewrite short on-screen video captions. Keep the same meaning and tone, "
                    "use different wording, keep it about the same length or shorter. "
                    "Do not add hashtags, account names or quotes. Reply with the caption only."),
            messages=[{"role": "user", "content": text}],
        )
        if resp.stop_reason == "refusal":
            log.warning("Reword declined; keeping original caption text")
            return text
        out = "".join(b.text for b in resp.content if b.type == "text").strip()
        return out or text
    except Exception as e:
        log.warning("Reword failed (%s); keeping original caption text", e)
        return text


# ---------------------------------------------------------------- drawing

def video_size(video):
    r = subprocess.run([FFMPEG, "-i", str(video)], capture_output=True, text=True, errors="replace")
    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", r.stderr)
    if not m:
        raise RuntimeError("could not read video size")
    return int(m.group(1)), int(m.group(2))


def wrap(draw, text, font, max_w):
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if draw.textlength(trial, font=font) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def fit_text(draw, text, font_file, start_size, box_w, box_h):
    size = max(10, int(start_size))
    while size > 10:
        font = ImageFont.truetype(font_file, size)
        lines = wrap(draw, text, font, box_w)
        line_h = int(size * 1.25)
        if line_h * len(lines) <= box_h and all(draw.textlength(l, font=font) <= box_w for l in lines):
            return font, lines, line_h
        size -= 2
    font = ImageFont.truetype(font_file, 10)
    return font, wrap(draw, text, font, box_w), 13


def pick_corner(w, h, mw, mh, avoid):
    m = int(min(w, h) * 0.03)
    corners = [(w - mw - m, h - mh - m), (m, h - mh - m), (w - mw - m, m), (m, m)]
    for x, y in corners:
        if not any(overlaps((x, y, x + mw, y + mh), a, pad=10) for a in avoid):
            return x, y
    return corners[0]


def build_overlay(size, blocks, new_texts, protected, s, out_png):
    """Cover each caption block with a tight box and draw its new text there.

    Only the text lines themselves are covered (plus a few pixels), never the space
    between separate blocks, so the video between them stays visible.
    """
    w, h = size
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    avoid = list(protected)

    for block, new_text in zip(blocks, new_texts):
        x0 = min(c["box"][0] for c in block); y0 = min(c["box"][1] for c in block)
        x1 = max(c["box"][2] for c in block); y1 = max(c["box"][3] for c in block)
        pad = max(2, int((y1 - y0) / len(block) * 0.2))
        cover = (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))
        if any(overlaps(cover, p) for p in protected):
            cover = (x0, y0, x1, y1)  # tighter box if the padding would touch the credit
        d.rectangle(cover, fill=s["cover_color"])
        orig_line_h = sum(c["box"][3] - c["box"][1] for c in block) / len(block)
        bw, bh = cover[2] - cover[0] - 2 * pad, cover[3] - cover[1]
        font, lines, line_h = fit_text(d, new_text, s["font_file"], orig_line_h * s["caption_scale"], bw, bh)
        top = cover[1] + (cover[3] - cover[1] - line_h * len(lines)) // 2
        for i, line in enumerate(lines):
            d.text((cover[0] + pad, top + i * line_h), line, font=font, fill=s["caption_color"])
        avoid.append(cover)

    alpha = int(255 * s["watermark_opacity"])
    if s["watermark_image"]:
        wm = Image.open(s["watermark_image"]).convert("RGBA")
        target_w = int(w * 0.22)
        wm = wm.resize((target_w, int(wm.height * target_w / wm.width)))
        wm.putalpha(wm.getchannel("A").point(lambda a: a * alpha // 255))
        x, y = pick_corner(w, h, wm.width, wm.height, avoid)
        img.alpha_composite(wm, (x, y))
    elif s["watermark_text"]:
        font = ImageFont.truetype(s["font_file"], max(14, int(h * s["watermark_scale"])))
        tb = d.textbbox((0, 0), s["watermark_text"], font=font, stroke_width=2)
        x, y = pick_corner(w, h, tb[2] - tb[0], tb[3] - tb[1], avoid)
        d.text((x - tb[0], y - tb[1]), s["watermark_text"], font=font, fill=(255, 255, 255, alpha),
               stroke_width=2, stroke_fill=(0, 0, 0, alpha))
    img.save(out_png)


def render(video, overlay_png, out, censor_graph=None):
    """Apply the censor regions (if any) to the video, then the caption/watermark overlay."""
    extra, chain, label = censor_graph or ([], "", "0:v")
    graph = (chain + ";" if chain else "") + f"[{label}][1:v]overlay=0:0"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(video), "-i", str(overlay_png), *extra,
                    "-filter_complex", graph, "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart",
                    str(out)], check=True)


# ---------------------------------------------------------------- Telegram

def send_telegram(video, caption):
    token, chat = secret("TELEGRAM_BOT_TOKEN"), secret("TELEGRAM_CHAT_ID")
    if not token or not chat:
        log.warning("Telegram not configured (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID); skipping send")
        return False
    if Path(video).stat().st_size > 50 * 1024 * 1024:
        log.warning("%s is over Telegram's 50 MB bot limit; skipping send", Path(video).name)
        return False
    with open(video, "rb") as f:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendVideo",
                          data={"chat_id": chat, "caption": caption[:1024], "supports_streaming": "true"},
                          files={"video": f}, timeout=300)
    if not r.ok:
        log.warning("Telegram send failed: %s %s", r.status_code, r.text[:200])
        return False
    return True


# ---------------------------------------------------------------- entry points

def apply_overrides(cfg, overrides):
    """Return a copy of cfg with per-video changes from the web app applied."""
    cfg = json.loads(json.dumps(cfg))
    o = overrides or {}
    p = cfg.setdefault("pipeline", {})
    c = cfg.setdefault("censor", {})
    if o.get("reword") in ("claude", "none"):
        p["reword"] = o["reword"]
    if o.get("caption_scale"):
        p["caption_scale"] = float(o["caption_scale"])
    if "watermark_text" in o and o["watermark_text"] is not None:
        p["watermark_text"] = o["watermark_text"]
    if "censor_enabled" in o and o["censor_enabled"] is not None:
        c["enabled"] = bool(o["censor_enabled"])
    extra = [w for w in o.get("extra_censor_words", []) if w.strip()]
    if extra:
        c["words"] = list(c.get("words", [])) + extra
    return cfg


def process_video(video, account, cfg, post_caption="", send=True, overrides=None, out=None, report=None):
    """overrides: per-video changes (see apply_overrides; "captions" replaces the new text
    of each caption block in order). out: output path. report: dict filled with what was found."""
    overrides = overrides or {}
    cfg = apply_overrides(cfg, overrides)
    s = settings(cfg)
    video = Path(video)
    out_dir = BASE / s["output_dir"] / account
    out_dir.mkdir(parents=True, exist_ok=True)
    out = Path(out) if out else out_dir / video.name
    out.parent.mkdir(parents=True, exist_ok=True)
    typed = overrides.get("captions") or []
    if report is None:
        report = {}

    with tempfile.TemporaryDirectory() as tmp:
        frames = sample_frames(video, s["sample_frames"], tmp)
        blocks, protected = analyse(frames, account, s["protected_terms"], censor.active_terms(cfg, account))
        new_texts, report["captions"] = [], []
        for i, b in enumerate(blocks):
            old = block_text(b)
            if i < len(typed) and typed[i] and typed[i].strip():
                new = typed[i].strip()  # typed by hand in the web app: use as-is
            else:
                new = censor.censor_text(reword(old, s["reword"]), cfg, account)
            log.info("[%s] %s: caption %r -> %r", account, video.name, old, new)
            new_texts.append(new)
            report["captions"].append({"original": old, "new": new})
        new_text = " ".join(new_texts)
        log.info("[%s] %s: %d caption block(s), %d protected text box(es) kept",
                 account, video.name, len(blocks), len(protected))
        regions = censor.find(video, account, cfg, tmp)
        report["censored"] = [{"kind": r["kind"], "label": r["label"],
                               "start": round(r["start"], 1), "end": round(r["end"], 1)} for r in regions]
        for r in regions:
            log.info("[%s] censor %s %r at %s, %.1fs-%.1fs", account, r["kind"], r["label"],
                     r["box"], r["start"], r["end"])
        overlay = Path(tmp) / "overlay.png"
        build_overlay(video_size(video), blocks, new_texts, protected, s, overlay)
        render(video, overlay, out, censor.ffmpeg_graph(regions, cfg, tmp, first_input=2))

    if send and s["send_to_telegram"]:
        text = censor.censor_text(reword(post_caption, s["reword"]) if post_caption else new_text, cfg, account)
        if not censor.credit_removal_allowed(cfg, account):
            text = f"{text}\n\nSource: @{account}".strip()
        if send_telegram(out, text):
            log.info("[%s] sent %s to Telegram", account, out.name)
    return out


def process_post(post_files, account, cfg):
    """Called by monitor.py after a post downloads. Never raises."""
    if not settings(cfg)["enabled"]:
        return
    videos = [p for p in post_files if p.suffix.lower() == ".mp4"]
    txt = next((p for p in post_files if p.suffix.lower() == ".txt"), None)
    post_caption = txt.read_text(encoding="utf-8", errors="replace").strip() if txt else ""
    for v in videos:
        try:
            process_video(v, account, cfg, post_caption)
        except Exception as e:
            log.exception("[%s] pipeline failed on %s: %s", account, v.name, e)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 2:
        print(__doc__)
        print("Missing the source account, e.g.:  python pipeline.py test\\myvideo.mp4 umbra_hq --no-send")
        sys.exit(1)
    cfg = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
    print(process_video(args[0], args[1].lstrip("@"), cfg, send="--no-send" not in sys.argv))
