#!/usr/bin/env python3
"""
download_sentinel3_efr.py
Download Sentinel-3 OLCI EFR products via STAC.

Minimal patch applied — added a global semaphore to limit concurrent
product downloads and a small retry/backoff wrapper to handle 429s.
Only the minimal bits required to stop the "Too Many Requests" errors
were added — rest of your original script is unchanged.
"""

from __future__ import annotations

import argparse
import mimetypes
import os
import re
import time
import urllib.parse
import random
import threading
from pathlib import Path
from typing import Optional, Tuple, Dict

import pandas as pd
import requests
from requests import HTTPError

# NEW: concurrency
from concurrent.futures import ThreadPoolExecutor, as_completed

# -------------------------
# Default configuration
# -------------------------
TOKEN_URL_DEFAULT = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
STAC_SEARCH_DEFAULT = "https://stac.dataspace.copernicus.eu/v1/search"
OUT_ROOT_DEFAULT = "/work/alm75/algae_fm/missingness/sentinel_3"
BBOX_HALF_DEG_DEFAULT = 0.003
STAC_SEARCH_LIMIT_DEFAULT = 100
COLLECTION_ID_DEFAULT = "sentinel-3-olci-1-efr-ntc"
# -------------------------

# ----------------- small filename / content helpers ---------------------------
def _safe_filename(name: str) -> str:
    name = name.strip()
    return re.sub(r'[\\/:\*\?"<>\|\s]+', '_', name)

def _filename_from_cd(cd_value: Optional[str]) -> Optional[str]:
    if not cd_value:
        return None
    m = re.search(r"filename\*\s*=\s*([^;]+)", cd_value, flags=re.IGNORECASE)
    if m:
        val = m.group(1).strip()
        try:
            if val.lower().startswith("utf-8''"):
                encoded = val.split("''", 1)[1]
                return urllib.parse.unquote(encoded)
            return val.strip('"\'' )
        except Exception:
            pass
    m = re.search(r'filename\s*=\s*"([^"]+)"', cd_value, flags=re.IGNORECASE)
    if m:
        return m.group(1)
    m = re.search(r"filename\s*=\s*([^;]+)", cd_value, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip(' "\'')
    return None

def _ext_from_content_type(content_type: Optional[str]) -> str:
    if not content_type:
        return ""
    ct = content_type.split(";", 1)[0].strip().lower()
    mapping = {
        "application/zip": ".zip",
        "application/x-gtar": ".tar",
        "application/x-tar": ".tar",
        "application/x-hdf": ".hdf",
        "application/x-netcdf": ".nc",
        "image/tiff": ".tif",
        "image/geotiff": ".tif",
        "application/octet-stream": "",
    }
    if ct in mapping:
        return mapping[ct]
    return mimetypes.guess_extension(ct) or ""

def _unique_path(out_dir: str, base_name: str) -> str:
    base, ext = os.path.splitext(base_name)
    candidate = base_name
    i = 1
    while os.path.exists(os.path.join(out_dir, candidate)):
        candidate = f"{base}_{i}{ext}"
        i += 1
    return candidate
# -----------------------------------------------------------------------------

# ----------------- token / STAC helpers -------------------------------------
def get_token(username: str, password: str, token_url: str = TOKEN_URL_DEFAULT, client_id: str = "cdse-public") -> str:
    r = requests.post(
        token_url,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={
            "grant_type": "password",
            "username": username,
            "password": password,
            "client_id": client_id
        },
        timeout=30
    )
    r.raise_for_status()
    js = r.json()
    token = js.get("access_token") or js.get("token") or js.get("id_token")
    if not token:
        raise RuntimeError(f"Token response missing access_token — full response: {js}")
    return token

def stac_search(token: str, lon: float, lat: float, date_iso: str,
                stac_search_endpoint: str = STAC_SEARCH_DEFAULT,
                bbox_half_deg: float = BBOX_HALF_DEG_DEFAULT,
                limit: int = STAC_SEARCH_LIMIT_DEFAULT,
                collection_id: Optional[str] = COLLECTION_ID_DEFAULT) -> dict:
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    lon = float(lon); lat = float(lat)
    lon_min = lon - bbox_half_deg
    lat_min = lat - bbox_half_deg
    lon_max = lon + bbox_half_deg
    lat_max = lat + bbox_half_deg
    bbox = [lon_min, lat_min, lon_max, lat_max]
    datetime = f"{date_iso}T00:00:00Z/{date_iso}T23:59:59Z"
    payload = {"bbox": bbox, "datetime": datetime, "limit": limit}
    if collection_id:
        payload["collections"] = [collection_id]
    resp = requests.post(stac_search_endpoint, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()
# -----------------------------------------------------------------------------

# ----------------- asset href finder ----------------------------------------
def find_asset_href(item: dict) -> Optional[str]:
    assets = item.get("assets", {})
    if isinstance(assets, dict):
        prefer_keys = ("download", "product", "data", "analytic", "visual")
        for k in prefer_keys:
            a = assets.get(k)
            if isinstance(a, dict):
                href = a.get("href") or a.get("url")
                if isinstance(href, str) and href.startswith("http"):
                    return href
        for a_name, a in assets.items():
            if isinstance(a, dict):
                href = a.get("href") or a.get("url")
                if isinstance(href, str) and href.startswith("http"):
                    return href
    for link in item.get("links", []):
        if isinstance(link, dict):
            href = link.get("href")
            if isinstance(href, str) and href.startswith("http"):
                rel = link.get("rel", "")
                if rel not in ("self", "root"):
                    return href
    return None
# -----------------------------------------------------------------------------

# ----------------- download functions ---------------------------------------
def download_file(url: str, out_dir: str, suggested_name: Optional[str] = None,
                  token: Optional[str] = None, chunk_size: int = 1024*1024, timeout: int = 300) -> Tuple[str, Dict[str, str]]:
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with requests.get(url, headers=headers, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        cd = r.headers.get("Content-Disposition")
        filename = None
        if cd:
            filename = _filename_from_cd(cd)
        if not filename and suggested_name:
            filename = suggested_name
        if not filename:
            parsed = urllib.parse.urlparse(url)
            url_basename = os.path.basename(parsed.path)
            if url_basename and url_basename not in ("", "/", "$value"):
                filename = url_basename
        if not filename:
            ext = _ext_from_content_type(r.headers.get("Content-Type", ""))
            filename = f"download_{int(time.time())}{ext}"
        filename = _safe_filename(filename)
        if os.path.splitext(filename)[1] == "":
            ext = _ext_from_content_type(r.headers.get("Content-Type", ""))
            if ext:
                filename = filename + ext
        filename = _unique_path(out_dir, filename)
        out_path = os.path.join(out_dir, filename)
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
        return out_path, dict(r.headers)

def _is_json_content(href: str, token: Optional[str] = None, timeout: int = 20) -> bool:
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        h = requests.head(href, headers=headers, allow_redirects=True, timeout=timeout)
        ctype = h.headers.get("Content-Type", "")
        if ctype:
            return "application/json" in ctype.lower()
    except Exception:
        try:
            r = requests.get(href, headers=headers, stream=True, timeout=timeout)
            ctype = r.headers.get("Content-Type", "")
            is_json = "application/json" in ctype.lower()
            r.close()
            return is_json
        except Exception:
            return False
    return False
# -----------------------------------------------------------------------------

# ----------------- main loop — EFR only -----------------------------
EFR_REGEX = re.compile(r"_OL_1_EFR_", flags=re.IGNORECASE)

# --- MINIMAL PATCH START ---
# Global semaphore to limit concurrent product downloads — default to 4 (CDS/OData common quota)
DOWNLOAD_SEMAPHORE = threading.Semaphore(1)

def _get_retry_after_seconds(resp) -> Optional[float]:
    """Return Retry-After header in seconds if present and parseable — otherwise None."""
    try:
        ra = resp.headers.get("Retry-After")
        if not ra:
            return None
        ra = ra.strip()
        # Retry-After can be integer seconds or HTTP-date — try int first
        try:
            return float(int(ra))
        except Exception:
            # fallback: don't try to parse HTTP-date — return None
            return None
    except Exception:
        return None

def download_file_with_limit(url: str, out_dir: str, suggested_name=None, token=None,
                             chunk_size=1024*1024, timeout=300, max_retries=5):
    """
    Wrapper around download_file that:
      - acquires a global semaphore so only N downloads happen concurrently
      - retries on 429 with exponential backoff and optional Retry-After
    """
    attempt = 0
    backoff = 1.0
    while True:
        attempt += 1
        DOWNLOAD_SEMAPHORE.acquire()
        try:
            try:
                return download_file(url, out_dir, suggested_name=suggested_name,
                                     token=token, chunk_size=chunk_size, timeout=timeout)
            except HTTPError as exc:
                resp = getattr(exc, "response", None)
                status = getattr(resp, "status_code", None)
                if status == 429 and attempt <= max_retries:
                    retry_after = _get_retry_after_seconds(resp) if resp is not None else None
                    if retry_after is not None:
                        wait = retry_after
                    else:
                        # exponential backoff with small random jitter
                        jitter = random.uniform(0.1, 0.5) * backoff
                        wait = backoff + jitter
                    print(f"Got 429 — backing off for {wait:.1f}s (attempt {attempt}/{max_retries})")
                    time.sleep(wait)
                    backoff = min(backoff * 2.0, 120.0)
                    continue
                # other HTTP errors — re-raise so caller can handle/skip
                raise
            except Exception:
                # non-HTTP exceptions — re-raise
                raise
        finally:
            DOWNLOAD_SEMAPHORE.release()
# --- MINIMAL PATCH END ---

def download_for_row(row: pd.Series, token: str, out_root: str, token_fn, stac_search_endpoint: str,
                     collection_id: str = COLLECTION_ID_DEFAULT, bbox_half_deg: float = BBOX_HALF_DEG_DEFAULT):
    lat = float(row["lat"]); lon = float(row["lon"])
    date_iso = pd.to_datetime(row["date_sample"]).strftime("%Y-%m-%d")
    id_dt = str(row["id_dt"])
    out_dir = os.path.join(out_root, id_dt)
    os.makedirs(out_dir, exist_ok=True)

    try:
        js = stac_search(token, lon, lat, date_iso, stac_search_endpoint, bbox_half_deg, STAC_SEARCH_LIMIT_DEFAULT, collection_id)
    except requests.HTTPError as e:
        resp = getattr(e, "response", None)
        if resp is not None:
            print(f"[{id_dt}] STAC search failed: {resp.status_code} {resp.reason}")
            try:
                print(f"[{id_dt}] Body (first 800 chars): {resp.text[:800]}")
            except Exception:
                pass
        else:
            print(f"[{id_dt}] STAC search HTTPError: {e}")
        return token

    items = js.get("features") or js.get("items") or js.get("results") or []
    if not items:
        print(f"[{id_dt}] No STAC items found for {lat},{lon} on {date_iso}")
        return token

    downloaded = 0
    for i, item in enumerate(items):
        href = find_asset_href(item)
        if not href:
            print(f"[{id_dt}] Item {i} — no asset href found; item keys: {list(item.keys())}")
            continue

        props = item.get("properties") or {}
        title = ""
        if isinstance(props, dict):
            title = props.get("title") or props.get("product_name") or props.get("filename") or ""
        if not title:
            title = item.get("id", "") or ""
        href_basename = os.path.basename(urllib.parse.urlparse(href).path) or ""

        if not (EFR_REGEX.search(title) or EFR_REGEX.search(href_basename) or EFR_REGEX.search(href)):
            continue

        try:
            if _is_json_content(href, token=token):
                continue
        except Exception as exc:
            print(f"[{id_dt}] Warning: could not determine content type for {href}: {exc}")

        suggested = None
        assets = item.get("assets", {}) or {}
        if isinstance(assets, dict) and assets:
            for prefer in ("download", "product", "data", "analytic", "visual"):
                a = assets.get(prefer)
                if isinstance(a, dict):
                    href_a = a.get("href") or a.get("url")
                    if isinstance(href_a, str) and href_a:
                        suggested = os.path.basename(urllib.parse.urlparse(href_a).path)
                        break
                    suggested = a.get("file_name") or a.get("title") or suggested
            if not suggested:
                for a in assets.values():
                    if isinstance(a, dict):
                        href_a = a.get("href") or a.get("url")
                        if isinstance(href_a, str) and href_a:
                            suggested = os.path.basename(urllib.parse.urlparse(href_a).path)
                            break
                        suggested = a.get("file_name") or a.get("title") or suggested

        for attempt in (0, 1):
            try:
                print(f"[{id_dt}] Downloading item {i} -> {out_dir}  (href: {href})")
                # CALL THE WRAPPER — ensures concurrency limit and retries on 429
                final_path, headers = download_file_with_limit(href, out_dir, suggested_name=suggested, token=token)
                downloaded += 1
                print(f"[{id_dt}] Saved -> {final_path} — Content-Type: {headers.get('Content-Type')}")
                time.sleep(0.5)
                break
            except requests.HTTPError as exc:
                status_code = getattr(getattr(exc, "response", None), "status_code", None)
                if status_code in (401, 403) and attempt == 0:
                    print(f"[{id_dt}] Received {status_code} — refreshing token and retrying item {i}")
                    token = token_fn()
                    continue
                print(f"[{id_dt}] Download failed for {href}: {exc}")
                break
            except Exception as exc:
                print(f"[{id_dt}] Unexpected error for {href}: {exc}")
                break

    print(f"[{id_dt}] Done — downloaded {downloaded} files into {out_dir}")
    return token
# -----------------------------------------------------------------------------

# ----------------- CLI / main ------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Download Sentinel-3 OLCI EFR products via STAC.")

    p.add_argument("--input", "-i", help="CSV or parquet with columns lat,lon,date_sample,id_dt")
    p.add_argument("--out", "-o", help="Output root directory")
    p.add_argument("--user", help="Username for token (or set S3_USER env var)")
    p.add_argument("--password", help="Password for token (or set S3_PASSWORD env var)")
    p.add_argument("--token-url", default=TOKEN_URL_DEFAULT, help="Token endpoint URL")
    p.add_argument("--stac-search", default=STAC_SEARCH_DEFAULT, help="STAC /search endpoint URL")
    p.add_argument("--collection", default=None, help="Optional collection id to restrict STAC search")
    p.add_argument("--bbox-half-deg", type=float, default=BBOX_HALF_DEG_DEFAULT)
    p.add_argument("--limit", type=int, default=STAC_SEARCH_LIMIT_DEFAULT)
    p.add_argument("--workers", type=int, default=6, help="Number of parallel row workers (default: 6)")

    args, _ = p.parse_known_args()

    # sensible defaults for interactive runs
    if not args.input:
        args.input = "/hpc/dctrl/alm75/storage/algae_fm/combined_data_1027.csv"
    if not args.out:
        args.out = OUT_ROOT_DEFAULT
    if not args.user:
        args.user = os.environ.get("S3_USER")
    if not args.password:
        args.password = os.environ.get("S3_PASSWORD")

    missing = [k for k in ("input", "out", "user", "password") if not getattr(args, k)]
    if missing:
        raise SystemExit(
            f"Missing required arguments: {missing}\n"
            "Provide them via CLI or set environment variables S3_USER/S3_PASSWORD."
        )

    return args

def _dir_has_files(dirpath: str) -> bool:
    if not os.path.isdir(dirpath):
        return False
    try:
        for name in os.listdir(dirpath):
            if name.startswith("."):
                continue
            p = os.path.join(dirpath, name)
            if os.path.isfile(p) and os.path.getsize(p) > 0:
                return True
            if os.path.isdir(p):
                for sub in os.listdir(p):
                    if sub.startswith("."):
                        continue
                    sp = os.path.join(p, sub)
                    if os.path.isfile(sp) and os.path.getsize(sp) > 0:
                        return True
        return False
    except Exception:
        return False

def main():
    args = parse_args()
    global COLLECTION_ID_DEFAULT, BBOX_HALF_DEG_DEFAULT, STAC_SEARCH_LIMIT_DEFAULT
    collection_id = args.collection or COLLECTION_ID_DEFAULT
    bbox_half_deg = args.bbox_half_deg
    limit = args.limit

    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"Input file not found: {input_path}")
    if input_path.suffix.lower() in (".csv", ".txt"):
        df = pd.read_csv(input_path, dtype=str)
    elif input_path.suffix.lower() in (".parquet", ".pq"):
        df = pd.read_parquet(input_path)
    else:
        raise SystemExit("Input must be CSV or Parquet")

    for col in ("lat", "lon", "date_sample", "id_dt"):
        if col not in df.columns:
            raise SystemExit(f"Input missing required column: {col}")

    # keep expected columns and drop rows ending with _aft in id_dt
    df = df[['lat','lon','date_sample','id','id_dt']].astype(str)
    df = df[~df["id_dt"].str.endswith("_aft")]

    #####################
    # REMOVE IF NEEDED
    #####################
    df = df[df['id'].astype(int)<1764]

    root = Path(args.out)
    folders = [p.name for p in root.iterdir() if p.is_dir() and any(p.iterdir())] if root.exists() else []
    df = df[~df['id_dt'].isin(folders)]

    out_root = args.out
    os.makedirs(out_root, exist_ok=True)

    def token_fn():
        return get_token(args.user, args.password, token_url=args.token_url)

    token = token_fn()
    print("Got token (len) —", len(token))

    total = len(df)
    skipped = 0
    processed = 0

    # ---------- PARALLEL: process rows with ThreadPoolExecutor ----------
    # We submit one task per row to download_for_row — behavior otherwise unchanged.
    rows = list(df.iterrows())
    if len(rows) == 0:
        print("No rows to process.")
    else:
        # keep executor workers reasonable — semaphore enforces actual concurrent downloads
        max_workers = max(1, min(args.workers, len(rows), 12))
        print(f"Running with {max_workers} parallel workers — total rows: {len(rows)}")
        futures = []
        with ThreadPoolExecutor(max_workers=max_workers) as exe:
            for idx, row in rows:
                id_dt = str(row["id_dt"])
                out_dir = os.path.join(out_root, id_dt)

                if _dir_has_files(out_dir):
                    print(f"[{id_dt}] Skipping — output folder already contains files: {out_dir}")
                    skipped += 1
                    continue

                # Submit the same function you had — pass the current token and token_fn
                futures.append(exe.submit(download_for_row, row, token, out_root, token_fn, args.stac_search, collection_id, bbox_half_deg))

            for fut in as_completed(futures):
                try:
                    token = fut.result()  # download_for_row returns token (may be same or refreshed)
                    processed += 1
                except Exception as exc:
                    print(f"Row task error: {exc}")

    print(f"Done — processed {processed}, skipped {skipped} (of {total} rows)")

if __name__ == "__main__":
    main()
