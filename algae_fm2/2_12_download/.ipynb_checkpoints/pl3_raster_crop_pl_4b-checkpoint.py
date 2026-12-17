import os
import pandas as pd
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling, transform as rio_transform
from rasterio.transform import rowcol
import matplotlib.pyplot as plt
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
import warnings
from rasterio.errors import NotGeoreferencedWarning

# Not choosing SR because not available til 12 hours after image is posted but could be a nice-to-have
df = pd.read_csv('csvs/PL_images_0216.csv', index_col = 0)
df = df[~df['id_dt'].str.endswith('_aft')]
df=df[['id_dt','id','priority','loc','date_sample','lat','lon','planet_id','cloud_cover',
                'ortho_analytic_4b', 'ortho_analytic_8b','ortho_visual', 'ortho_udm2']]

# ------------------ USER MUST SET IN ENV ------------------
patch_size = 224   # pixels (square)
img_type = 'ortho_analytic_4b'
analytic_root = f"/work/alm75/algae_fm/{img_type}"
udm_root = "/work/alm75/algae_fm/ortho_udm2"
use_nearest_for_udm = False   # if True, uses nearest resampling for udm instead of bilinear
cpu_count = 16

img_dict = (
    df[df[img_type] == True]
    .assign(file_path=lambda d: d["planet_id"].astype(str) + ".tif")
    .groupby("id_dt")["file_path"]
    .apply(lambda x: x.dropna().tolist())
    .to_dict()
)

# ------------------ Helpers: reprojection & building tiles on common grid ------------------
def reproject_array_from_src_reader(src_reader, dst_shape, dst_transform, dst_crs, resampling):
    """
    Reproject a rasterio DatasetReader into a numpy array of shape (bands, dst_h, dst_w).
    Works for any number of bands.
    """
    bands = src_reader.count
    dst_h, dst_w = dst_shape
    dst = np.zeros((bands, dst_h, dst_w), dtype=np.float32)
    for b in range(1, bands + 1):
        src_arr = src_reader.read(b).astype(np.float32)
        reproject(
            source=src_arr,
            destination=dst[b - 1],
            src_transform=src_reader.transform,
            src_crs=src_reader.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=resampling,
            num_threads=2
        )
    return dst
    
from rasterio.transform import Affine
import numpy as np

def transform_equal(t1, t2, tol=1e-9):
    """Compare two Affine transforms with tolerance."""
    return np.allclose(tuple(t1), tuple(t2), atol=tol, rtol=0)

def is_identity_transform(t):
    """Return True if transform is (approximately) identity."""
    try:
        return transform_equal(t, Affine.identity())
    except Exception:
        return False
        

def build_tiles_on_common_grid(paths,
                               analytic_root=analytic_root,
                               udm_root=udm_root,
                               use_nearest_for_udm=use_nearest_for_udm):
    """
    Find a reference (first existing analytic/udm pair) and reproject all tiles to that grid.
    Returns:
      tiles: list of dicts with keys:
          basename, data (bands,H,W), udm (6,H,W), udm_score (H,W), band_index (H,W),
          transform, crs, profile, bounds
      dst_crs, dst_transform
    """
    # find first valid pair as the target
    target_meta = None
    for p in paths:
        basename = os.path.basename(p)
        p_analytic = os.path.join(analytic_root, basename)
        p_udm = os.path.join(udm_root, basename)
        if os.path.exists(p_analytic) and os.path.exists(p_udm):
            with rasterio.open(p_analytic) as ref:
                target_meta = {
                    "crs": ref.crs,
                    "transform": ref.transform,
                    "width": ref.width,
                    "height": ref.height,
                    "profile": ref.profile
                }
                if target_meta["crs"] is None or is_identity_transform(target_meta["transform"]):
                    print(f"Skipping candidate target (bad georef): {p_analytic} — crs={target_meta['crs']}, identity_transform={is_identity_transform(target_meta['transform'])}")
                    target_meta = None
                    continue
            break
    if target_meta is None:
        raise RuntimeError("No valid reference pair found to establish target grid.")

    dst_crs = target_meta["crs"]
    dst_transform = target_meta["transform"]
    dst_shape = (target_meta["height"], target_meta["width"])
    dst_profile = target_meta["profile"]

    tiles = []
    for p in paths:
        basename = os.path.basename(p)
        p_analytic = os.path.join(analytic_root, basename)
        p_udm = os.path.join(udm_root, basename)

        if not (os.path.exists(p_analytic) and os.path.exists(p_udm)):
            print(f"Skipping missing pair: {basename}")
            continue

        # Read / reproject analytic (any band count; use bilinear)
        with rasterio.open(p_analytic) as s_analytic:
            if s_analytic.crs == dst_crs and s_analytic.transform == dst_transform and (s_analytic.width, s_analytic.height) == (dst_shape[1], dst_shape[0]):
                data = s_analytic.read().astype(np.float32)   # shape = (bands, H, W)
            else:
                data = reproject_array_from_src_reader(s_analytic, dst_shape, dst_transform, dst_crs, Resampling.bilinear)
            profile = s_analytic.profile

        # Read / reproject udm (expected 6 bands)
        with rasterio.open(p_udm) as sudm:
            if sudm.count < 6:
                raise ValueError(f"UDM file {basename} has fewer than 6 bands.")
            if sudm.crs == dst_crs and sudm.transform == dst_transform and (sudm.width, sudm.height) == (dst_shape[1], dst_shape[0]):
                udm = sudm.read([1,2,3,4,5,6]).astype(np.float32)
            else:
                resamp = Resampling.nearest if use_nearest_for_udm else Resampling.bilinear
                udm = reproject_array_from_src_reader(sudm, dst_shape, dst_transform, dst_crs, resamp)
                if udm.shape[0] > 6:
                    udm = udm[:6]
                elif udm.shape[0] < 6:
                    raise ValueError(f"UDM file {basename} ended up with <6 bands after reprojection.")

            # Renormalize UDM probabilities so they sum to 1 at every pixel (important after bilinear)
            udm[udm < 0] = 0.0
            s = np.sum(udm, axis=0)
            zero_mask = (s == 0)
            s[zero_mask] = 1.0
            udm = udm / s

        # Compute band_index (priority): argmax -> 1..6; set 255 where all-zero (nodata)
        band_index = np.argmax(udm, axis=0).astype(np.uint8) + 1
        band_index[np.sum(udm, axis=0) == 0] = 255

        tiles.append({
            "basename": basename,
            "data": data,              # (bands, H, W)
            "udm": udm,                # (6, H, W)
            "band_index": band_index,  # (H, W) uint8 1..6 or 255
            "transform": dst_transform,
            "crs": dst_crs,
            "profile": profile,
            "bounds": rasterio.transform.array_bounds(dst_shape[0], dst_shape[1], dst_transform)
        })

    if len(tiles) == 0:
        raise RuntimeError("After reprojection, no tiles were loaded — check inputs.")
    return tiles, dst_crs, dst_transform
    
# top-of-script safety: use spawn start method for multiprocessing (do this once)
import multiprocessing
try:
    multiprocessing.set_start_method('spawn')
except RuntimeError:
    # start method already set by environment, ignore
    pass

import os
import uuid
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from tqdm import tqdm  # optional, nice progress bar
import numpy as np
import rasterio
from rasterio.windows import Window

# worker function: must be self-contained; re-opens files and does the whole pipeline for one id
def process_one_id(id,
                   img_dict,
                   df,
                   analytic_root,
                   udm_root,
                   patch_size,
                   use_nearest_for_udm,
                   output_dir):
    """
    Process one id and write output to output_dir/{id}.tif atomically.
    Returns (id, True, None) on success or (id, False, err_str) on failure.
    """
    try:
        out_path = os.path.join(output_dir, f"{id}.tif")
        tmp_path = out_path + f".{uuid.uuid4().hex}.part"

        # Skip early if final already exists (race-safe check - still write atomically)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
            return (id, True, "exists")

        # Recompute local variables inside worker
        paths = img_dict[id]
        lat = float(df.loc[df['id_dt'] == id, 'lat'].mean())
        lon = float(df.loc[df['id_dt'] == id, 'lon'].mean())

        # ---------- STEP 1: validate/reproject ----------
        tiles, first_crs, first_transform = build_tiles_on_common_grid(paths, analytic_root, udm_root, use_nearest_for_udm)

        # ---------- STEP 2: compute window (same code as you had) ----------
        src_crs = "EPSG:4326"
        dst_crs = first_crs
        dst_xs, dst_ys = rio_transform(src_crs, dst_crs, [lon], [lat])
        dst_x, dst_y = dst_xs[0], dst_ys[0]
        row, col = rowcol(first_transform, dst_x, dst_y)
        row = int(row); col = int(col)
        half = patch_size // 2
        win_row_off = row - half
        win_col_off = col - half
        H, W = tiles[0]["band_index"].shape
        if win_row_off < 0: win_row_off = 0
        if win_col_off < 0: win_col_off = 0
        if win_row_off + patch_size > H:
            win_row_off = max(0, H - patch_size)
        if win_col_off + patch_size > W:
            win_col_off = max(0, W - patch_size)

        # ---------- STEP 3: mosaic (same logic you already have, now band-count agnostic) ----------
        patch_h = patch_size
        patch_w = patch_size

        nbands = tiles[0]["data"].shape[0]   # e.g., 4 for 4-band images
        # sum accumulator per band, count per pixel, plus band index mosaic
        sum_acc = np.zeros((nbands, patch_h, patch_w), dtype=np.float64)
        count_acc = np.zeros((patch_h, patch_w), dtype=np.int32)
        mosaic_band_index = np.full((patch_h, patch_w), 255, dtype=np.uint8)
        mosaic_source_idx = np.full((patch_h, patch_w), -1, dtype=np.int32)
        mosaic_udm_score = np.full((patch_h, patch_w), np.inf, dtype=np.float32)

        for t_idx, tile in enumerate(tiles):
            Ht, Wt = tile["band_index"].shape
            r0 = win_row_off; c0 = win_col_off; sz = patch_size
            r1 = min(r0 + sz, Ht); c1 = min(c0 + sz, Wt)
            rr = r1 - r0; cc = c1 - c0
            if rr <= 0 or cc <= 0:
                continue
            tile_band_index = tile["band_index"][r0:r1, c0:c1]
            tile_data = tile["data"][:, r0:r1, c0:c1].astype(np.float64)  # (nbands, rr, cc)
            mr0 = 0; mc0 = 0; mr1 = rr; mc1 = cc
            valid = (tile_band_index != 255)
            if not np.any(valid):
                continue
            cur_idx = mosaic_band_index[mr0:mr1, mc0:mc1]
            better_mask = (valid) & (tile_band_index < cur_idx)
            if np.any(better_mask):
                for b in range(nbands):
                    # write band values where this tile is strictly higher priority (lower index)
                    sum_acc[b, mr0:mr1, mc0:mc1][better_mask] = tile_data[b][better_mask]
                count_acc[mr0:mr1, mc0:mc1][better_mask] = 1
                mosaic_band_index[mr0:mr1, mc0:mc1][better_mask] = tile_band_index[better_mask]
                mosaic_source_idx[mr0:mr1, mc0:mc1][better_mask] = t_idx
            same_mask = (valid) & (tile_band_index == cur_idx)
            if np.any(same_mask):
                for b in range(nbands):
                    sum_acc[b, mr0:mr1, mc0:mc1][same_mask] += tile_data[b][same_mask]
                count_acc[mr0:mr1, mc0:mc1][same_mask] += 1
                mosaic_source_idx[mr0:mr1, mc0:mc1][same_mask] = -2

        # finalize mosaic
        mosaic = np.zeros((nbands + 1, patch_h, patch_w), dtype=np.float32)  # last band = band_index
        valid_pixels = count_acc > 0
        for b in range(nbands):
            band_sum = sum_acc[b]
            mosaic[b][valid_pixels] = (band_sum[valid_pixels] / count_acc[valid_pixels]).astype(np.float32)
            mosaic[b][~valid_pixels] = 0.0
        mosaic[nbands] = mosaic_band_index.astype(np.float32)

        # write to tmp then atomically rename
        window = Window(win_col_off, win_row_off, patch_w, patch_h)
        patch_transform = window_transform(window, first_transform)
        profile = tiles[0]['profile'].copy()
        profile.update({
            "driver": "GTiff",
            "height": patch_h,
            "width": patch_w,
            "count": nbands + 1,
            "dtype": "float32",
            "transform": patch_transform,
            "crs": first_crs,
            "nodata": 0,
            "compress": "lzw"
        })

        with rasterio.open(tmp_path, "w", **profile) as dst:
            dst.write(mosaic.astype(np.float32))
            
        # atomic move
        os.replace(tmp_path, out_path)

        return (id, True, "written")

    except Exception as e:
        # best effort: remove temp file if exists
        try:
            if 'tmp_path' in locals() and os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        tb = traceback.format_exc()
        return (id, False, tb)

# ---------------- Main parallel driver ----------------
# NOTE: using ThreadPoolExecutor avoids spawn / pickling issues when running
# from interactive environments or without an `if __name__ == "__main__"` guard.
max_workers = cpu_count
output_dir = os.path.join(analytic_root, "tiles_224")
os.makedirs(output_dir, exist_ok=True)

# recompute pending_ids if necessary
existing = {os.path.splitext(f)[0] for f in os.listdir(output_dir) if f.endswith(".tif")}
pending_ids = [iid for iid in img_dict.keys() if iid not in existing]

results = []
with ThreadPoolExecutor(max_workers=max_workers) as exe:
    futures = { exe.submit(process_one_id, iid, img_dict, df, analytic_root, udm_root, patch_size, use_nearest_for_udm, output_dir): iid
                for iid in pending_ids }

    for fut in tqdm(as_completed(futures), total=len(futures), desc="processing ids"):
        iid = futures[fut]
        try:
            res = fut.result()
            results.append(res)
            if res[1]:
                print(f"OK {res[0]}: {res[2]}")
            else:
                print(f"FAIL {res[0]}: {res[2][:200]}")
        except Exception as e:
            print("worker crashed for", iid, e)
