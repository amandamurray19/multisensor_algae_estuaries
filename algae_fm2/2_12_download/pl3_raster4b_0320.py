import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from rasterio.transform import rowcol
from rasterio.warp import transform
from rasterio.vrt import WarpedVRT
from concurrent.futures import ProcessPoolExecutor, as_completed

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv('csvs/PL_images_0216.csv', index_col=0)
df = df[~df['id_dt'].str.endswith('_aft')]
df = df[['id_dt','lat','lon','planet_id','ortho_analytic_8b','ortho_udm2']]

patch_size = 224
analytic_root = "/work/alm75/algae_fm/ortho_analytic_8b"
udm_root = "/work/alm75/algae_fm/ortho_udm2"

img_dict = (
    df[df["ortho_analytic_8b"] == True]
    .assign(file_path=lambda d: d["planet_id"].astype(str) + ".tif")
    .groupby("id_dt")["file_path"]
    .apply(list)
    .to_dict()
)

output_dir = os.path.join(analytic_root, "pl4_final")
os.makedirs(output_dir, exist_ok=True)

# -----------------------------
# WORKER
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

            with rasterio.open(p8) as src, rasterio.open(pudm) as udm_src:

                x, y = transform("EPSG:4326", src.crs, [lon], [lat])
                x, y = x[0], y[0]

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

                if (udm.sum(axis=0) > 0).sum() == 0:
                    continue

                clear_fraction = udm[0].mean()
                scored.append((basename, clear_fraction))

        if len(scored) == 0:
            return None

        # -----------------------------
        # STEP 2: sort best-first
        # -----------------------------
        scored.sort(key=lambda x: x[1], reverse=True)
        basenames_sorted = [b for b, _ in scored]

        # -----------------------------
        # STEP 3: build VRTs
        # -----------------------------
        datasets = []
        udm_datasets = []

        for b in basenames_sorted:
            datasets.append(rasterio.open(os.path.join(analytic_root, b)))
            udm_datasets.append(rasterio.open(os.path.join(udm_root, b)))

        analytic_vrts = [WarpedVRT(ds) for ds in datasets]
        udm_vrts = [WarpedVRT(ds) for ds in udm_datasets]

        # -----------------------------
        # STEP 4: compute window in VRT space
        # -----------------------------
        ref = analytic_vrts[0]

        x, y = transform("EPSG:4326", ref.crs, [lon], [lat])
        x, y = x[0], y[0]

        row, col = rowcol(ref.transform, x, y)

        half = patch_size // 2
        r0 = max(0, row - half)
        c0 = max(0, col - half)

        window = Window(c0, r0, patch_size, patch_size)

        # -----------------------------
        # STEP 5: read patches + manual merge
        # -----------------------------
        patches = []
        udm_patches = []

        for v_img, v_udm in zip(analytic_vrts, udm_vrts):
            patches.append(v_img.read(window=window))
            udm_patches.append(v_udm.read([1,2,3,4,5,6], window=window))

        final_img = patches[0].copy()
        final_udm = udm_patches[0].copy()

        valid = (final_udm.sum(axis=0) > 0)

        for i in range(1, len(patches)):
            new_valid = (udm_patches[i].sum(axis=0) > 0)
            fill = (~valid) & new_valid

            final_img[:, fill] = patches[i][:, fill]
            final_udm[:, fill] = udm_patches[i][:, fill]

            valid |= new_valid

        # -----------------------------
        # STEP 6: metrics
        # -----------------------------
        clear_fraction = final_udm[0].mean()

        print(f"{id_val} | clear={clear_fraction:.3f}")

        # -----------------------------
        # STEP 7: save image
        # -----------------------------
        out_img = os.path.join(output_dir, f"{id_val}.tif")

        profile = {
            "driver": "GTiff",
            "height": patch_size,
            "width": patch_size,
            "count": final_img.shape[0],
            "dtype": "float32",
            "crs": ref.crs,
            "transform": ref.transform,
            "compress": "lzw"
        }

        with rasterio.open(out_img, "w", **profile) as dst:
            dst.write(final_img.astype(np.float32))

        # cleanup
        for ds in datasets + udm_datasets:
            ds.close()

        return {
            "id_dt": id_val,
            "files_used": ",".join(basenames_sorted),
            "clear_pct": clear_fraction
        }

    except Exception as e:
        print(f"Error {id_val}: {e}")
        return None


# -----------------------------
# PARALLEL
# -----------------------------
results = []

with ProcessPoolExecutor(max_workers=2) as executor:
    futures = [executor.submit(process_one_id, i) for i in img_dict.keys()]

    for f in as_completed(futures):
        r = f.result()
        if r:
            results.append(r)

# -----------------------------
# SAVE CSV
# -----------------------------
pd.DataFrame(results).to_csv(
    os.path.join(output_dir, "cloud_summary.csv"),
    index=False
)

print("Done")