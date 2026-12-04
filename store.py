"""Online storage on Supabase: video records in Postgres, video files in Storage.

Needs three secrets (secrets.json or environment variables):
  SUPABASE_URL          https://<project>.supabase.co
  SUPABASE_SERVICE_KEY  the service_role key (Project Settings -> API keys). Keep it secret.
  SUPABASE_DB_URL       the "Session pooler" connection string (Connect button), with your
                        database password filled in.
"""
import json
import os
import threading
import time
from pathlib import Path
from urllib.parse import quote

import psycopg
import requests
from psycopg.rows import dict_row

BASE = Path(__file__).resolve().parent
SECRETS_FILE = BASE / "secrets.json"
BUCKET = "videos"
MAX_UPLOAD = 50 * 1024 * 1024  # Supabase free plan limit per file


def secret(name):
    if os.environ.get(name):
        return os.environ[name]
    try:
        return json.loads(SECRETS_FILE.read_text(encoding="utf-8")).get(name, "")
    except (FileNotFoundError, json.JSONDecodeError):
        return ""


def check_config():
    missing = [n for n in ("SUPABASE_URL", "SUPABASE_SERVICE_KEY", "SUPABASE_DB_URL") if not secret(n)]
    if missing:
        raise SystemExit("Missing in secrets.json: " + ", ".join(missing) + "\n(see the top of store.py)")


# ---------------------------------------------------------------- database

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id BIGSERIAL PRIMARY KEY,
    account TEXT NOT NULL,
    name TEXT NOT NULL,
    source TEXT,              -- original download on the PC (NULL once deleted)
    output TEXT,              -- processed file on the PC
    remote TEXT,              -- processed file in Supabase Storage
    thumb TEXT,               -- thumbnail in Supabase Storage
    size BIGINT,
    status TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 0,
    captions TEXT DEFAULT '[]',
    censored TEXT DEFAULT '[]',
    overrides TEXT DEFAULT '{}',
    notes TEXT DEFAULT '',
    post_caption TEXT DEFAULT '',
    ig_caption TEXT DEFAULT '',
    error TEXT DEFAULT '',
    kept DOUBLE PRECISION,
    created DOUBLE PRECISION NOT NULL,
    updated DOUBLE PRECISION NOT NULL,
    UNIQUE (account, name)
);
ALTER TABLE videos ENABLE ROW LEVEL SECURITY;  -- no public access; only this app's key
"""

_local = threading.local()


def _conn():
    con = getattr(_local, "con", None)
    if con is None or con.closed:
        con = psycopg.connect(secret("SUPABASE_DB_URL"), row_factory=dict_row, autocommit=True,
                              prepare_threshold=None, connect_timeout=15)
        _local.con = con
    return con


def q(sql, params=(), one=False):
    """Run SQL (with %s placeholders). Returns rows, or one row with one=True."""
    for attempt in (1, 2):
        try:
            with _conn().cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall() if cur.description else []
            return (rows[0] if rows else None) if one else rows
        except psycopg.OperationalError:
            _local.con = None  # dropped connection: reconnect once
            if attempt == 2:
                raise


def init():
    check_config()
    q(SCHEMA)
    ensure_bucket()


def get_video(vid):
    return q("SELECT * FROM videos WHERE id=%s", (vid,), one=True)


def update_video(vid, **fields):
    fields["updated"] = time.time()
    cols = ", ".join(f"{k}=%s" for k in fields)
    q(f"UPDATE videos SET {cols} WHERE id=%s", (*fields.values(), vid))


# ---------------------------------------------------------------- file storage

def _api(path):
    return secret("SUPABASE_URL").rstrip("/") + "/storage/v1/" + path


def _headers(**extra):
    key = secret("SUPABASE_SERVICE_KEY")
    return {"Authorization": f"Bearer {key}", "apikey": key, **extra}


def ensure_bucket():
    r = requests.post(_api("bucket"), headers=_headers(), timeout=30,
                      json={"id": BUCKET, "name": BUCKET, "public": False})
    if not r.ok and "already exists" not in r.text.lower() and r.status_code != 409:
        raise RuntimeError(f"Could not create storage bucket: {r.status_code} {r.text[:200]}")


def upload(local, remote, content_type):
    with open(local, "rb") as f:
        r = requests.post(_api(f"object/{BUCKET}/{quote(remote)}"), data=f, timeout=600,
                          headers=_headers(**{"Content-Type": content_type, "x-upsert": "true"}))
    if not r.ok:
        raise RuntimeError(f"Upload of {remote} failed: {r.status_code} {r.text[:200]}")


def delete(*remotes):
    remotes = [r for r in remotes if r]
    if remotes:
        requests.delete(_api(f"object/{BUCKET}"), headers=_headers(), json={"prefixes": remotes}, timeout=30)


def signed_url(remote, expires=3600, download=None):
    r = requests.post(_api(f"object/sign/{BUCKET}/{quote(remote)}"), headers=_headers(),
                      json={"expiresIn": expires}, timeout=30)
    r.raise_for_status()
    url = secret("SUPABASE_URL").rstrip("/") + "/storage/v1" + r.json()["signedURL"]
    if download:
        url += "&download=" + quote(download)
    return url
