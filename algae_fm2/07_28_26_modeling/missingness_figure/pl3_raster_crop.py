#!/usr/bin/env python
"""
PlanetScope SuperDove -> THOR chip extraction.

Stays at native 3 m / 400 x 400 (1200 m ground cover, patch size 50), which is
the one sensor in the ensemble contributing genuine fine-scale detail. Bands
are NOT resampled to the matching Sentinel-2 GSDs.

Changes vs. the previous version
--------------------------------
1. CUTOFFS = [50], matching the other sensors, and the resume check now keys
   off max(CUTOFFS) instead of a hardcoded output_roots[5] (which would raise
   KeyError the moment the cutoff list changed, and never skipped anything
   whose bad_pct exceeded 5%).
2. merge() is bounded to the AOI. Previously it mosaicked whole scenes --
   several hundred MB each, several per sample, times 8 workers -- and then
   threw away everything outside a 400 x 400 window.
3. WarpedVRTs are given an explicit target CRS so scenes straddling a UTM
   zone boundary still merge, and the UDM uses nearest-neighbour since it is
   categorical.
4. underlying rasterio datasets are closed, not just the VRTs wrapping them.
   The old finally block leaked a file descriptor per image per sample.
5. DN -> surface reflectance (DN * 1e-4), so PlanetScope is on the same 0-1
   scale as the new S2 and Landsat chips. float32 now carries real precision
   rather than integers that fit in uint16.
6. resume also consults the previous summary CSV, so samples rejected for
   cloud are not re-mosaicked on every run.
"""

import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.transform import rowcol
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform
from rasterio.windows import Window

# -----------------------------
# Config
# -----------------------------
img_type = "ortho_analytic_8b_sr"
analytic_root = f"/work/alm75/algae_052826/missingness/{img_type}"
udm_root = "/work/alm75/algae_052826/missingness/ortho_udm2"

PL_CSV = "csvs/PL_images_0601.csv"
SUMMARY_DIR = "/work/alm75/algae_052826/missingness/"
SUMMARY_CSV = os.path.join(SUMMARY_DIR, "pl_cloud_summary_0729.csv")

patch_size = 400                 # 400 px x 3 m = 1200 m, matching S2 / Landsat
BOUNDS_MARGIN_PX = 16            # slack so rounding cannot clip the window
CUTOFFS = [50]
MAX_WORKERS = 8

# Planet SR analytic products are reflectance x 10000
SR_SCALE = 1e-4
WRITE_REFLECTANCE = True         # False -> keep raw uint16 DN

output_roots = {c: f"/work/alm75/algae_052826/missingness/model_img_{c}pct" for c in CUTOFFS}
RESUME_CUTOFF = max(CUTOFFS)     # loosest bin: if a chip qualified at all, it is here

for path in output_roots.values():
    os.makedirs(path, exist_ok=True)
os.makedirs(SUMMARY_DIR, exist_ok=True)


# -----------------------------
# Per-sample worker
# -----------------------------
def process_one(args):
    id_val, paths, lat, lon = args

    out_check = os.path.join(output_roots[RESUME_CUTOFF], f"pl_{id_val}.tif")
    if os.path.exists(out_check):
        return {"id_dt": id_val, "status": "skipped", "note": "already_processed"}

    # -----------------------------
    # STEP 1: score candidate images on the AOI window
    # -----------------------------
    scored = []
    for p in paths:
        basename = os.path.basename(p)
        p8 = os.path.join(analytic_root, basename)
        pudm = os.path.join(udm_root, basename)
        if not (os.path.exists(p8) and os.path.exists(pudm)):
            continue

        try:
            with rasterio.open(p8) as src, rasterio.open(pudm) as udm_src:
                xs, ys = transform("EPSG:4326", src.crs, [lon], [lat])
                x, y = xs[0], ys[0]
                if not (src.bounds.left <= x <= src.bounds.right and
                        src.bounds.bottom <= y <= src.bounds.top):
                    continue

                row, col = rowcol(src.transform, x, y)
                half = patch_size // 2
                r0, c0 = max(0, row - half), max(0, col - half)
                if r0 + patch_size > src.height or c0 + patch_size > src.width:
                    continue

                window = Window(c0, r0, patch_size, patch_size)
                udm = udm_src.read([1, 2, 3, 4, 5, 6], window=window)
                if (udm.sum(axis=0) > 0).sum() == 0:
                    continue

                scored.append((basename, float(udm[0].mean())))
        except Exception as e:                                    # noqa: BLE001
            print(f"[{id_val}] scoring {basename}: {e}")

    if not scored:
        return {"id_dt": id_val, "status": "skipped", "note": "no_valid_images"}

    scored.sort(key=lambda t: t[1], reverse=True)
    basenames_sorted = [b for b, _ in scored]

    # -----------------------------
    # STEPS 2-5: bounded mosaic, best-first, then clip
    # -----------------------------
    try:
        with ExitStack() as stack:
            # CRS and resolution come from the best-scoring scene; every other
            # scene is warped onto it, so a UTM boundary cannot break merge()
            first = stack.enter_context(
                rasterio.open(os.path.join(analytic_root, basenames_sorted[0])))
            target_crs = first.crs
            res = abs(first.transform.a)

            xs, ys = transform("EPSG:4326", target_crs, [lon], [lat])
            x, y = xs[0], ys[0]
            half_m = (patch_size // 2 + BOUNDS_MARGIN_PX) * res
            aoi_bounds = (x - half_m, y - half_m, x + half_m, y + half_m)

            analytic_vrts, udm_vrts = [], []
            for b in basenames_sorted:
                s8 = stack.enter_context(
                    rasterio.open(os.path.join(analytic_root, b)))
                su = stack.enter_context(
                    rasterio.open(os.path.join(udm_root, b)))
                analytic_vrts.append(stack.enter_context(
                    WarpedVRT(s8, crs=target_crs,
                              resampling=Resampling.bilinear)))
                udm_vrts.append(stack.enter_context(
                    WarpedVRT(su, crs=target_crs,
                              resampling=Resampling.nearest)))

            # bounds= keeps the mosaic at AOI size instead of whole scenes
            mosaic_img, transform_out = merge(
                analytic_vrts, bounds=aoi_bounds, res=res, method="first")
            mosaic_udm, _ = merge(
                udm_vrts, bounds=aoi_bounds, res=res, method="first")

            row, col = rowcol(transform_out, x, y)
            half = patch_size // 2
            r0, c0 = row - half, col - half

            if (r0 < 0 or c0 < 0 or
                    r0 + patch_size > mosaic_img.shape[1] or
                    c0 + patch_size > mosaic_img.shape[2]):
                return {"id_dt": id_val, "status": "skipped",
                        "note": "patch_out_of_bounds"}

            patch_img = mosaic_img[:, r0:r0 + patch_size, c0:c0 + patch_size]
            patch_udm = mosaic_udm[:6, r0:r0 + patch_size, c0:c0 + patch_size]

            # -----------------------------
            # STEP 6: quality over the AOI
            # -----------------------------
            clear_fraction = float(patch_udm[0].mean())
            coverage = float((patch_udm.sum(axis=0) > 0).mean())
            bad_pct = (1.0 - clear_fraction) * 100.0

            # -----------------------------
            # STEP 7: write
            # -----------------------------
            if WRITE_REFLECTANCE:
                out_arr = (patch_img.astype(np.float32) * SR_SCALE)
                out_dtype = "float32"
            else:
                out_arr = patch_img.astype(np.uint16)
                out_dtype = "uint16"

            mosaic_window = Window(c0, r0, patch_size, patch_size)
            profile = {
                "driver": "GTiff",
                "height": patch_size,
                "width": patch_size,
                "count": out_arr.shape[0],
                "dtype": out_dtype,
                "crs": target_crs,
                "transform": rasterio.windows.transform(mosaic_window, transform_out),
                "compress": "lzw",
            }
            if out_dtype == "float32":
                profile["predictor"] = 3

            saved_any = False
            for cutoff in CUTOFFS:
                if bad_pct <= cutoff:
                    out_img = os.path.join(output_roots[cutoff], f"pl_{id_val}.tif")
                    if not os.path.exists(out_img):
                        tmp = out_img + ".tmp"
                        with rasterio.open(tmp, "w", **profile) as dst:
                            dst.write(out_arr)
                        os.replace(tmp, out_img)      # atomic
                    saved_any = True

            return {
                "id_dt": id_val,
                "status": "saved" if saved_any else "skipped",
                "files_used": ",".join(basenames_sorted),
                "n_images": len(basenames_sorted),
                "clear_pct": clear_fraction,
                "bad_pct": bad_pct,
                "coverage": coverage,
                "crs": str(target_crs),
                "note": None if saved_any else f"bad_pct={bad_pct:.1f}",
            }

    except Exception as e:                                        # noqa: BLE001
        return {"id_dt": id_val, "status": "error",
                "note": f"{type(e).__name__}: {e}\n{traceback.format_exc()}"}


# -----------------------------
# Driver
# -----------------------------
def main():
    df = pd.read_csv(PL_CSV, index_col=0, dtype={"id_dt": str})
    df = df[~df["id_dt"].str.endswith("_aft")]
    df = df[["id_dt", "id", "date_sample", "lat", "lon", "planet_id",
             "cloud_cover", "ortho_analytic_4b", "ortho_analytic_8b_sr",
             "ortho_visual", "ortho_udm2"]]

    # the SR flag column may not exist in the manifest; fall back to the 8b flag
    flag_col = img_type if img_type in df.columns else "ortho_analytic_8b_sr"
    if flag_col != img_type:
        print(f"note: '{img_type}' not a column in the manifest, "
              f"selecting on '{flag_col}' instead")

    img_dict = (
        df[df[flag_col] == True]                                  # noqa: E712
        .assign(file_path=lambda d: d["planet_id"].astype(str) + ".tif")
        .groupby("id_dt")["file_path"]
        .apply(lambda x: x.dropna().tolist())
        .to_dict()
    )
    latlon = df.groupby("id_dt")[["lat", "lon"]].mean().to_dict("index")

    # resume: skip anything already recorded, not just anything already written,
    # so cloud-rejected samples are not re-mosaicked every run
    done = set()
    if os.path.exists(SUMMARY_CSV):
        prev = pd.read_csv(SUMMARY_CSV, dtype={"id_dt": str})
        done = set(prev.loc[prev["status"].isin(["saved", "skipped"]), "id_dt"])
        print(f"resuming: {len(done)} samples already recorded in {SUMMARY_CSV}")

    work = [(k, v, latlon[k]["lat"], latlon[k]["lon"])
            for k, v in img_dict.items()
            if k in latlon and k not in done]

    print(f"Processing {len(work)} samples with {MAX_WORKERS} workers "
          f"-> {output_roots}\n")

    results = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_one, a): a[0] for a in work}
        for i, future in enumerate(as_completed(futures), 1):
            id_val = futures[future]
            try:
                r = future.result()
                results.append(r)
                bad = r.get("bad_pct")
                tail = (f"bad {bad:.1f}%" if bad is not None
                        else (r.get("note") or ""))
                print(f"[{i}/{len(work)}] {r.get('status','?').upper()} "
                      f"{id_val} — {tail}", flush=True)
            except Exception as e:                                # noqa: BLE001
                print(f"[{i}/{len(work)}] ERROR {id_val}: {e}")
                results.append({"id_dt": id_val, "status": "error",
                                "note": str(e)})

    out = pd.DataFrame(results)
    if os.path.exists(SUMMARY_CSV):
        out = pd.concat([pd.read_csv(SUMMARY_CSV, dtype={"id_dt": str}), out],
                        ignore_index=True).drop_duplicates("id_dt", keep="last")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.replace(SUMMARY_CSV, SUMMARY_CSV.replace(".csv", f"_{ts}.bak.csv"))
    out.to_csv(SUMMARY_CSV, index=False)
    print(f"\nSaved CSV: {SUMMARY_CSV}")

    for st in ("saved", "skipped", "error"):
        print(f"  {st}: {sum(1 for r in results if r.get('status') == st)}")


if __name__ == "__main__":
    main()