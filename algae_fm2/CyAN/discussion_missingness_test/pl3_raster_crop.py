import os
import pandas as pd
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from rasterio.transform import rowcol
from rasterio.warp import transform
from concurrent.futures import ProcessPoolExecutor, as_completed
import traceback

# -----------------------------
# Config
# -----------------------------
img_type = 'ortho_analytic_8b'
analytic_root = f"/work/alm75/algae_052826/{img_type}"
udm_root = "/work/alm75/algae_052826/ortho_udm2"
patch_size = 400
CUTOFFS = [5, 10, 25, 50]
MAX_WORKERS = 8  # tune to your CPU count

output_roots = {c: f"/work/alm75/algae_052826/model_img_{c}pct" for c in CUTOFFS}
for path in output_roots.values():
    os.makedirs(path, exist_ok=True)


# -----------------------------
# Per-sample worker function
# -----------------------------
def process_one(args):
    id_val, paths, lat, lon = args

    # SKIP if already processed
    out_img_check = os.path.join(output_roots[5], f"pl_{id_val}.tif")
    if os.path.exists(out_img_check):
        return {"id_dt": id_val, "status": "skipped", "note": "already_processed"}

    scored = []

    # -----------------------------
    # STEP 1: score images
    # -----------------------------
    for p in paths:
        basename = os.path.basename(p)
        p8   = os.path.join(analytic_root, basename)
        pudm = os.path.join(udm_root, basename)

        if not (os.path.exists(p8) and os.path.exists(pudm)):
            continue

        try:
            with rasterio.open(p8) as src, rasterio.open(pudm) as udm_src:
                xs, ys = transform("EPSG:4326", src.crs, [lon], [lat])
                x, y = xs[0], ys[0]

                if not (
                    src.bounds.left <= x <= src.bounds.right and
                    src.bounds.bottom <= y <= src.bounds.top
                ):
                    continue

                row, col = rowcol(src.transform, x, y)
                half = patch_size // 2
                r0 = max(0, row - half)
                c0 = max(0, col - half)

                if r0 + patch_size > src.height or c0 + patch_size > src.width:
                    continue

                window = Window(c0, r0, patch_size, patch_size)
                udm = udm_src.read([1,2,3,4,5,6], window=window)

                valid = (udm.sum(axis=0) > 0)
                if valid.sum() == 0:
                    continue

                clear_fraction = udm[0].mean()
                scored.append((basename, clear_fraction))

        except Exception as e:
            print(f"[{id_val}] Skipping {basename}: {e}")

    if len(scored) == 0:
        return {"id_dt": id_val, "status": "skipped", "note": "no_valid_images"}

    # -----------------------------
    # STEP 2: sort best → worst
    # -----------------------------
    scored.sort(key=lambda x: x[1], reverse=True)
    basenames_sorted = [b for b, _ in scored]

    # -----------------------------
    # STEP 3: build VRT stacks
    # -----------------------------
    analytic_vrts = []
    udm_vrts = []

    try:
        for b in basenames_sorted:
            src8     = rasterio.open(os.path.join(analytic_root, b))
            src_udm  = rasterio.open(os.path.join(udm_root, b))
            analytic_vrts.append(WarpedVRT(src8))
            udm_vrts.append(WarpedVRT(src_udm))

        # -----------------------------
        # STEP 4: mosaic (best-first)
        # -----------------------------
        mosaic_img, transform_out = merge(analytic_vrts, method="first")
        mosaic_udm, _             = merge(udm_vrts,      method="first")

        # -----------------------------
        # STEP 5: clip AOI
        # -----------------------------
        xs, ys = transform("EPSG:4326", analytic_vrts[0].crs, [lon], [lat])
        x, y   = xs[0], ys[0]
        row, col = rowcol(transform_out, x, y)

        half = patch_size // 2
        r0   = row - half
        c0   = col - half

        if r0 < 0 or c0 < 0 or \
           r0 + patch_size > mosaic_img.shape[1] or \
           c0 + patch_size > mosaic_img.shape[2]:
            return {"id_dt": id_val, "status": "skipped", "note": "patch_out_of_bounds"}

        patch_img = mosaic_img[:, r0:r0+patch_size, c0:c0+patch_size]
        patch_udm = mosaic_udm[:6, r0:r0+patch_size, c0:c0+patch_size]

        # -----------------------------
        # STEP 6: final clear %
        # -----------------------------
        clear_fraction = patch_udm[0].mean()
        coverage       = (patch_udm.sum(axis=0) > 0).mean()
        bad_pct        = (1 - clear_fraction) * 100

        # -----------------------------
        # STEP 7: save to cutoff folders
        # -----------------------------
        mosaic_window = Window(c0, r0, patch_size, patch_size)
        profile = {
            "driver":    "GTiff",
            "height":    patch_size,
            "width":     patch_size,
            "count":     patch_img.shape[0],
            "dtype":     "float32",
            "crs":       analytic_vrts[0].crs,
            "transform": rasterio.windows.transform(mosaic_window, transform_out),
            "compress":  "lzw"
        }

        saved_any = False
        for cutoff in CUTOFFS:
            if bad_pct <= cutoff:
                out_img = os.path.join(output_roots[cutoff], f"pl_{id_val}.tif")
                if not os.path.exists(out_img):
                    with rasterio.open(out_img, "w", **profile) as dst:
                        dst.write(patch_img.astype(np.float32))
                saved_any = True

        status = "saved" if saved_any else "skipped"
        note   = f"bad_pct={bad_pct:.1f}" if not saved_any else None

        return {
            "id_dt":       id_val,
            "status":      status,
            "files_used":  ",".join(basenames_sorted),
            "clear_pct":   float(clear_fraction),
            "bad_pct":     float(bad_pct),
            "coverage":    float(coverage),
            "note":        note
        }

    except Exception as e:
        return {
            "id_dt":  id_val,
            "status": "error",
            "note":   f"{e}\n{traceback.format_exc()}"
        }

    finally:
        for v in analytic_vrts + udm_vrts:
            try:
                v.close()
            except Exception:
                pass


# -----------------------------
# Build work list
# -----------------------------
def main():
    df = pd.read_csv('csvs/PL_images_0601.csv', index_col=0)
    df = df[~df['id_dt'].str.endswith('_aft')]
    df = df[['id_dt','id','date_sample','lat','lon','planet_id','cloud_cover',
             'ortho_analytic_4b','ortho_analytic_8b','ortho_visual','ortho_udm2']]

    img_dict = (
        df[df[img_type] == True]
        .assign(file_path=lambda d: d["planet_id"].astype(str) + ".tif")
        .groupby("id_dt")["file_path"]
        .apply(lambda x: x.dropna().tolist())
        .to_dict()
    )

    # Pre-compute lat/lon per id_val
    latlon = (
        df.groupby("id_dt")[["lat","lon"]]
        .mean()
        .to_dict("index")
    )

    work = [
        (id_val, paths, latlon[id_val]["lat"], latlon[id_val]["lon"])
        for id_val, paths in img_dict.items()
        if id_val in latlon
    ]

    print(f"Processing {len(work)} samples with {MAX_WORKERS} workers...\n")

    results = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_one, args): args[0] for args in work}
        for future in as_completed(futures):
            id_val = futures[future]
            try:
                result = future.result()
                results.append(result)
                status = result.get("status", "?")
                bad    = result.get("bad_pct")
                note   = result.get("note", "")
                if bad is not None:
                    print(f"[{status.upper()}] {id_val} — bad: {bad:.1f}%")
                else:
                    print(f"[{status.upper()}] {id_val} — {note}")
            except Exception as e:
                print(f"[ERROR] {id_val}: {e}")
                results.append({"id_dt": id_val, "status": "error", "note": str(e)})

    # -----------------------------
    # Save CSV
    # -----------------------------
    csv_path = os.path.join(analytic_root, "cloud_summary_0528.csv")
    if os.path.exists(csv_path):
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(analytic_root, f"cloud_summary_0528_{ts}.csv")
    pd.DataFrame(results).to_csv(csv_path, index=False)
    print(f"\nSaved CSV: {csv_path}")

    saved  = sum(1 for r in results if r.get("status") == "saved")
    skip   = sum(1 for r in results if r.get("status") == "skipped")
    errors = sum(1 for r in results if r.get("status") == "error")
    print(f"Done — saved: {saved}, skipped: {skip}, errors: {errors}")


if __name__ == "__main__":
    main()
