import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from rasterio.transform import rowcol
from rasterio.warp import transform
from concurrent.futures import ProcessPoolExecutor, as_completed

# -----------------------------
# CONFIG
# -----------------------------
output_dir = os.path.join(analytic_root, "pl8_0320")
os.makedirs(output_dir, exist_ok=True)

max_workers = max(1, os.cpu_count() - 1)

# -----------------------------
# WORKER FUNCTION
# -----------------------------
def process_one_id(id_val):

    try:
        paths = img_dict[id_val]

        lat = float(df.loc[df['id_dt'] == id_val, 'lat'].mean())
        lon = float(df.loc[df['id_dt'] == id_val, 'lon'].mean())

        scored = []

        # -----------------------------
        # STEP 1: score images
        # -----------------------------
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

                    clear = udm[0]
                    clear_fraction = clear.mean()

                    scored.append((basename, clear_fraction))

            except Exception:
                continue

        if len(scored) == 0:
            return None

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

        for b in basenames_sorted:
            p8 = os.path.join(analytic_root, b)
            pudm = os.path.join(udm_root, b)

            analytic_vrts.append(WarpedVRT(rasterio.open(p8)))
            udm_vrts.append(WarpedVRT(rasterio.open(pudm)))

        # -----------------------------
        # STEP 4: mosaic
        # -----------------------------
        mosaic_img, transform_out = merge(analytic_vrts, method="first")
        mosaic_udm, _ = merge(udm_vrts, method="first")

        # -----------------------------
        # STEP 5: clip AOI
        # -----------------------------
        xs, ys = transform("EPSG:4326", analytic_vrts[0].crs, [lon], [lat])
        x, y = xs[0], ys[0]

        row, col = rowcol(transform_out, x, y)

        half = patch_size // 2
        r0 = row - half
        c0 = col - half

        patch_img = mosaic_img[:, r0:r0+patch_size, c0:c0+patch_size]
        patch_udm = mosaic_udm[:6, r0:r0+patch_size, c0:c0+patch_size]

        # -----------------------------
        # STEP 6: metrics
        # -----------------------------
        clear = patch_udm[0]
        valid = (patch_udm.sum(axis=0) > 0)

        clear_fraction = clear.mean()
        coverage = valid.mean()

        print(f"{id_val} | clear={clear_fraction:.3f} | coverage={coverage:.3f}")

        # -----------------------------
        # STEP 7: save image
        # -----------------------------
        out_img = os.path.join(output_dir, f"{id_val}.tif")

        profile = {
            "driver": "GTiff",
            "height": patch_size,
            "width": patch_size,
            "count": patch_img.shape[0],
            "dtype": "float32",
            "crs": analytic_vrts[0].crs,
            "transform": transform_out,
            "compress": "lzw"
        }

        with rasterio.open(out_img, "w", **profile) as dst:
            dst.write(patch_img.astype(np.float32))

        return {
            "id_dt": id_val,
            "files_used": ",".join(basenames_sorted),
            "clear_pct": clear_fraction
        }

    except Exception as e:
        print(f"Error on {id_val}: {e}")
        return None


# -----------------------------
# PARALLEL EXECUTION
# -----------------------------
results = []

id_list = list(img_dict.keys())

with ProcessPoolExecutor(max_workers=max_workers) as executor:
    futures = {executor.submit(process_one_id, i): i for i in id_list}

    for future in as_completed(futures):
        res = future.result()
        if res is not None:
            results.append(res)

# -----------------------------
# SAVE CSV
# -----------------------------
csv_path = os.path.join(output_dir, "cloud_summary.csv")
pd.DataFrame(results).to_csv(csv_path, index=False)

print(f"\nSaved CSV: {csv_path}")