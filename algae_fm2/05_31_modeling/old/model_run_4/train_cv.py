"""
train_cv.py — model_run_3, spatial cross-validation
Usage: python train_cv.py --experiment exp01_frozen_nodense

CV loop structure:
- For each epoch, train and validate all folds
- Aggregate val predictions across folds after each epoch
- Early stopping based on aggregated metrics (AUC + BalAcc OR mean R2)
- Each fold maintains its own model/optimizer/scheduler state between epochs

Fixed across all experiments:
- Spatial CV using cv_group (KMeans, 10 folds)
- Global WeightedRandomSampler by cv_group x binary_sampling (no pos_weight — sampler handles class balance)
- Per-sample normalized multitask loss
- Landsat upsampled 40x40 -> 120x120 bilinear
- Data augmentation: random flip + 90 degree rotation
- Sensor averaging at validation time
- Optimizer: SGD, momentum=0.9, weight_decay=1e-5, nesterov=True
- Head lr: 1e-3, embed lr: 1e-4
- Scheduler: CosineAnnealingLR T_max=200
- Batch size: 8
"""

import warnings
warnings.filterwarnings("ignore", message=".*SamplesPerPixel.*")
import logging
logging.getLogger("rasterio").setLevel(logging.ERROR)

import argparse
import random
import os
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler
from sklearn.metrics import (roc_auc_score, mean_absolute_error, r2_score,
                             accuracy_score, balanced_accuracy_score, f1_score)
import thor_terratorch_ext  # noqa
from terratorch import BACKBONE_REGISTRY

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["PYTORCH_ALLOC_CONF"]   = "expandable_segments:True"

# ===============================
# Paths
# ===============================
RESULTS_DIR  = "/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/results_0608"
CSV_DIR      = "/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/csvs"
CKPT_DIR     = "/work/alm75/checkpoints"
CLOUD_PERC   = 10
CV_TYPE      = "split"
BASE_PATH    = f"/work/alm75/algae_052826/model_img_{CLOUD_PERC}pct"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CKPT_DIR,    exist_ok=True)

# ===============================
# Devices
# ===============================
device_s2   = torch.device("cuda:0")
device_s3   = torch.device("cuda:0")
device_pl   = torch.device("cuda:1")
device_head = torch.device("cuda:0")

# ===============================
# Experiment registry
# (unfreeze_mode, use_sensor_emb, use_dense,
#  use_uncertainty, reg_weight, tasks, pool_mode)
# ===============================
EXPERIMENTS = {
    "exp01_frozen_nodense":              ("none", False, False, False, 1.0, "all", "center_global"),
    "exp02_frozen_dense":                ("none", False, True,  False, 1.0, "all", "center_global"),
    "exp03_frozen_dense_uncertainty":    ("none", False, True,  True,  1.0, "all", "center_global"),
    "exp04_frozen_nodense_sensor_emb":   ("none", True,  False, False, 1.0, "all", "center_global"),
    "exp05_unfrozen_nodense":            ("embed_all", False, False, False, 1.0, "all", "center_global"),
    "exp06_unfrozen_dense":              ("embed_all", False, True,  False, 1.0, "all", "center_global"),
    "exp07_unfrozen_dense_uncertainty":  ("embed_all", False, True,  True,  1.0, "all", "center_global"),
    "exp08_unfrozen_dense_downweight_reg":("embed_all",False, True,  False, 0.3, "all", "center_global"),
    "exp09_unfrozen_dense_sensor_emb":   ("embed_all", True,  True,  False, 1.0, "all", "center_global"),
}

# ===============================
# Estuary classification map
# ===============================
CLASSIFICATION_MAP = {
    "Charleston Harbor":            "SouthAtlantic_Polyhaline",
    "Winyah Bay":                   "SouthAtlantic_Polyhaline",
    "St. Helena Sound":             "SouthAtlantic_Polyhaline",
    "Stono/North Edisto Rivers":    "SouthAtlantic_Polyhaline",
    "North/South Santee Rivers":    "SouthAtlantic_Polyhaline",
    "Savannah River":               "SouthAtlantic_Polyhaline",
    "Bogue Sound":                  "NC_Polyhaline",
    "Pamlico Sound":                "NC_Polyhaline",
    "Neuse River":                  "NC_Oligohaline",
    "New River":                    "NC_Oligohaline",
    "Pamlico/Pungo Rivers":         "NC_Oligohaline",
    "Albemarle Sound":              "NC_Transitional",
    "Chesapeake Bay Mainstem":      "Chesapeake_Mesohaline",
    "Tangier/Pocomoke Sound":       "Chesapeake_Mesohaline",
    "Eastern Bay":                  "Chesapeake_Mesohaline",
    "Rappahannock River":           "Chesapeake_Mesohaline",
    "York River":                   "Chesapeake_Mesohaline",
    "James River":                  "Chesapeake_Mesohaline",
    "Potomac River":                "Chesapeake_Mesohaline",
    "Patuxent River":               "Chesapeake_Mesohaline",
    "Severn River":                 "Chesapeake_Mesohaline",
    "Choptank River":               "Chesapeake_Mesohaline",
    "Chester River":                "Chesapeake_Mesohaline",
    "Lynnhaven River":              "Chesapeake_Mesohaline",
    "Honga River":                  "Chesapeake_Mesohaline",
    "Piankatank River/Mobjack Bay": "Chesapeake_Mesohaline",
    "Patapsco/Gunpowder Rivers":    "Chesapeake_Oligohaline",
    "Elk/Sassafras Rivers":         "Chesapeake_Oligohaline",
    "Susquehanna River":            "Chesapeake_Oligohaline",
    "Delaware Bay":                 "Delaware_Transitional",
    "Delaware Inland Bays":         "Delaware_Lagoon",
    "Maryland Inland Bays":         "Delaware_Lagoon",
}

# ===============================
# Build backbones
# ===============================
def build_backbones(unfreeze_mode):
    model_bands = [
        "COASTAL_AEROSOL", "BLUE", "GREEN", "RED",
        "RED_EDGE_1", "RED_EDGE_2", "RED_EDGE_3",
        "NIR_BROAD", "NIR_NARROW", "WATER_VAPOR", "SWIR_1", "SWIR_2",
    ]
    backbone = BACKBONE_REGISTRY.build(
        "thor_v1_base", pretrained=True, model_bands=model_bands,
        input_params=dict(ground_covers=[1200], flexivit_patch_size_seqs=[8]),
    ).to(device_s2)
    backbone.model.channels["S2:SWIR1"]["GSD"]       = 10
    backbone.model.channels["S2:CoastAerosal"]["GSD"] = 10
    backbone.model.channels["S2:RE1"]["GSD"]          = 10
    backbone.model.channels["S2:RE2"]["GSD"]          = 10
    backbone.model.channels["S2:RE3"]["GSD"]          = 10
    backbone.model.channels["S2:RE4"]["GSD"]          = 10
    backbone.model.channels["S2:WaterVapor"]["GSD"]   = 10
    backbone.model.channels["S2:SWIR2"]["GSD"]        = 10

    S3_bands = [
        "OA02_REFLECTANCE", "OA03_REFLECTANCE", "OA04_REFLECTANCE",
        "OA06_REFLECTANCE", "OA07_REFLECTANCE", "OA08_REFLECTANCE",
        "OA09_REFLECTANCE", "OA10_REFLECTANCE", "OA11_REFLECTANCE",
        "OA12_REFLECTANCE", "OA16_REFLECTANCE", "OA17_REFLECTANCE",
    ]
    backbone_3 = BACKBONE_REGISTRY.build(
        "thor_v1_base", pretrained=True, model_bands=S3_bands,
        input_params=dict(ground_covers=[1200], flexivit_patch_size_seqs=[2]),
    ).to(device_s3)
    for ch in [f"S3:Oa{i:02d}_reflectance" for i in range(1, 22)]:
        try:
            backbone_3.model.channels[ch]["GSD"] = 300
        except KeyError:
            pass

    model_bands_pl = [
        "COASTAL_AEROSOL", "BLUE", "GREEN", "RED", "RED_EDGE_1", "NIR_NARROW",
    ]
    backbone_pl = BACKBONE_REGISTRY.build(
        "thor_v1_base", pretrained=True, model_bands=model_bands_pl,
        input_params=dict(ground_covers=[1200], flexivit_patch_size_seqs=[50]),
    ).to(device_pl)
    backbone_pl.model.channels["S2:CoastAerosal"]["GSD"] = 3
    backbone_pl.model.channels["S2:Blue"]["GSD"]         = 3
    backbone_pl.model.channels["S2:Green"]["GSD"]        = 3
    backbone_pl.model.channels["S2:Red"]["GSD"]          = 3
    backbone_pl.model.channels["S2:RE1"]["GSD"]          = 3
    backbone_pl.model.channels["S2:RE4"]["GSD"]          = 3

    for bb in [backbone, backbone_3, backbone_pl]:
        for p in bb.parameters():
            p.requires_grad = False

    if unfreeze_mode == "embed_all":
        for bb in [backbone, backbone_3, backbone_pl]:
            for name, p in bb.named_parameters():
                if "patch_embed" in name or "band_embed" in name:
                    p.requires_grad = True

    return backbone, backbone_3, backbone_pl

# ===============================
# Band mapping
# ===============================
norm_stats = {}

def make_band_tensor(img, band_idx, norm_idx, sensor):
    means, stds = norm_stats[sensor]
    mean = means[norm_idx]
    std  = stds[norm_idx] if stds[norm_idx] != 0 else 1.0
    band = (img[band_idx] - mean) / std
    band = np.nan_to_num(band, nan=0.0)
    return torch.from_numpy(band).float().unsqueeze(0)

def band_dict_s2(img):
    s = "s2"
    return {
        "S2:CoastAerosal": make_band_tensor(img, 0,  0,  s),
        "S2:Blue":         make_band_tensor(img, 1,  1,  s),
        "S2:Green":        make_band_tensor(img, 2,  2,  s),
        "S2:Red":          make_band_tensor(img, 3,  3,  s),
        "S2:RE1":          make_band_tensor(img, 4,  4,  s),
        "S2:RE2":          make_band_tensor(img, 5,  5,  s),
        "S2:RE3":          make_band_tensor(img, 6,  6,  s),
        "S2:NIR":          make_band_tensor(img, 7,  7,  s),
        "S2:RE4":          make_band_tensor(img, 8,  8,  s),
        "S2:WaterVapor":   make_band_tensor(img, 9,  9,  s),
        "S2:SWIR1":        make_band_tensor(img, 10, 10, s),
        "S2:SWIR2":        make_band_tensor(img, 11, 11, s),
    }

def band_dict_ls(img):
    s = "ls"
    return {
        "S2:CoastAerosal": make_band_tensor(img, 0, 0, s),
        "S2:Blue":         make_band_tensor(img, 1, 1, s),
        "S2:Green":        make_band_tensor(img, 2, 2, s),
        "S2:Red":          make_band_tensor(img, 3, 3, s),
        "S2:RE4":          make_band_tensor(img, 4, 4, s),
        "S2:SWIR1":        make_band_tensor(img, 5, 5, s),
        "S2:SWIR2":        make_band_tensor(img, 6, 6, s),
    }

def band_dict_pl(img):
    s = "pl"
    return {
        "S2:CoastAerosal": make_band_tensor(img, 0, 0, s),
        "S2:Blue":         make_band_tensor(img, 1, 1, s),
        "S2:Green":        make_band_tensor(img, 3, 2, s),
        "S2:Red":          make_band_tensor(img, 5, 3, s),
        "S2:RE1":          make_band_tensor(img, 6, 4, s),
        "S2:RE4":          make_band_tensor(img, 7, 5, s),
    }

def band_dict_s3(img):
    s = "s3"
    return {
        "S3:Oa02_reflectance": make_band_tensor(img, 1,  1,  s),
        "S3:Oa03_reflectance": make_band_tensor(img, 2,  2,  s),
        "S3:Oa04_reflectance": make_band_tensor(img, 3,  3,  s),
        "S3:Oa06_reflectance": make_band_tensor(img, 5,  5,  s),
        "S3:Oa07_reflectance": make_band_tensor(img, 6,  6,  s),
        "S3:Oa08_reflectance": make_band_tensor(img, 7,  7,  s),
        "S3:Oa09_reflectance": make_band_tensor(img, 8,  8,  s),
        "S3:Oa10_reflectance": make_band_tensor(img, 9,  9,  s),
        "S3:Oa11_reflectance": make_band_tensor(img, 10, 10, s),
        "S3:Oa12_reflectance": make_band_tensor(img, 11, 11, s),
        "S3:Oa16_reflectance": make_band_tensor(img, 15, 15, s),
        "S3:Oa17_reflectance": make_band_tensor(img, 16, 16, s),
    }

# ===============================
# Augmentation
# ===============================
def augment(img):
    if random.random() > 0.5:
        img = np.flip(img, axis=2).copy()
    if random.random() > 0.5:
        img = np.flip(img, axis=1).copy()
    k = random.randint(0, 3)
    if k > 0:
        img = np.rot90(img, k=k, axes=(1, 2)).copy()
    return img

# ===============================
# Dataset
# ===============================
class Dataset(torch.utils.data.Dataset):
    def __init__(self, df, augment_data=False, return_embeddings=False):
        self.df                = df.reset_index(drop=True)
        self.augment_data      = augment_data
        self.return_embeddings = return_embeddings

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row    = self.df.iloc[idx]
        sensor = row["sensor"]
        path   = f"{BASE_PATH}/{sensor}_{row['id_dt']}.tif"

        with rasterio.open(path) as src:
            img = src.read().astype(np.float32)

        if sensor == "s3":
            img = img[:-1]

        if sensor == "ls":
            t   = torch.from_numpy(img).unsqueeze(0)
            img = F.interpolate(t, size=(120, 120), mode='bilinear',
                                align_corners=False).squeeze(0).numpy()

        if self.augment_data:
            img = augment(img)

        img = np.nan_to_num(img, nan=0.0)

        if   sensor == "ls": bd = band_dict_ls(img)
        elif sensor == "pl": bd = band_dict_pl(img)
        elif sensor == "s3": bd = band_dict_s3(img)
        else:                bd = band_dict_s2(img)

        H, W = img.shape[1], img.shape[2]

        def safe(x):
            return torch.tensor(float("nan")) if pd.isna(x) else torch.tensor(float(x))

        targets = {"binary": safe(row["binary"]),
                   "reg1":   safe(row["cell_count_log_fin"]),
                   "reg2":   safe(row["microcystin_log_fin"])}

        base = (bd, targets, H, W, sensor,
                str(row["id_dt"]), str(row["sensor"]),
                str(row["EST_NAME"]) if pd.notna(row["EST_NAME"]) else "")

        if self.return_embeddings:
            return base + (torch.tensor(row["sensor_idx"], dtype=torch.long),)
        return base

def custom_collate(batch):
    has_emb = len(batch[0]) == 9
    if has_emb:
        bd, tg, Hs, Ws, sns, ids, sb, ec, si = zip(*batch)
        return ({k: torch.stack([d[k] for d in bd]) for k in bd[0]},
                {k: torch.stack([t[k] for t in tg]) for k in tg[0]},
                torch.tensor(Hs), torch.tensor(Ws),
                list(sns), list(ids), list(sb), list(ec),
                torch.stack(list(si)))
    else:
        bd, tg, Hs, Ws, sns, ids, sb, ec = zip(*batch)
        return ({k: torch.stack([d[k] for d in bd]) for k in bd[0]},
                {k: torch.stack([t[k] for t in tg]) for k in tg[0]},
                torch.tensor(Hs), torch.tensor(Ws),
                list(sns), list(ids), list(sb), list(ec))

# ===============================
# Weighted sampler — by cv_group x binary_sampling
# ===============================
def make_sampler(df, global_counts):
    strata  = df["cv_group"].astype(str) + "_" + df["binary_sampling"].astype(str)
    weights = strata.map(lambda s: 1.0 / global_counts.get(s, 1.0)).values
    return WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.float32),
        num_samples=len(df),
        replacement=True)

# ===============================
# Model
# ===============================
class MultiTaskThor(nn.Module):
    def __init__(self, backbone_s2, backbone_s3, backbone_pl, feat_dim,
                 use_dense=False, use_sensor_emb=False,
                 num_sensors=0, use_uncertainty=False, pool_mode="center"):
        super().__init__()
        self.backbone_s2     = backbone_s2
        self.backbone_s3     = backbone_s3
        self.backbone_pl     = backbone_pl
        self.use_dense       = use_dense
        self.use_sensor_emb  = use_sensor_emb
        self.use_uncertainty = use_uncertainty
        self.pool_mode       = pool_mode

        emb_dim = 0
        if use_sensor_emb:
            self.sensor_emb = nn.Embedding(num_sensors, 8)
            emb_dim += 8

        backbone_out_dim = feat_dim * 2 if pool_mode == "center_global" else feat_dim
        total_dim = backbone_out_dim + emb_dim

        if use_dense:
            self.shared_dense = nn.Sequential(
                nn.Linear(total_dim, total_dim),
                nn.LayerNorm(total_dim),
                nn.GELU(),
                nn.Dropout(0.1),
            )

        h  = 256
        mk = lambda: nn.Sequential(nn.Linear(total_dim, h), nn.ReLU(),
                                   nn.Dropout(0.2), nn.Linear(h, 1))
        self.binary_head = mk()
        self.reg_head_1  = mk()
        self.reg_head_2  = mk()

        if use_uncertainty:
            self.log_var_bin = nn.Parameter(torch.tensor(0.0))
            self.log_var_r1  = nn.Parameter(torch.tensor(0.0))
            self.log_var_r2  = nn.Parameter(torch.tensor(0.0))

    def extract_feat(self, bb_out, H, W, patch_size):
        if isinstance(bb_out, dict):
            bb_out = next(v for v in bb_out.values() if isinstance(v, torch.Tensor))
        if bb_out.dim() == 2:
            return bb_out

        B, N, D = bb_out.shape
        h_p = H // patch_size
        w_p = W // patch_size
        sp  = h_p * w_p

        global_feat = bb_out.mean(dim=1)

        if self.pool_mode == "global":
            return global_feat

        if sp == 0 or N < sp or N % sp != 0:
            return global_feat
        ng = N // sp
        try:
            groups = bb_out.view(B, ng, sp, D)
        except Exception:
            return global_feat
        if h_p < 2 or w_p < 2:
            return global_feat

        r0, r1 = h_p//2-1, h_p//2
        c0, c1 = w_p//2-1, w_p//2
        cidx = [max(0, min(sp-1, r0*w_p+c0)), max(0, min(sp-1, r0*w_p+c1)),
                max(0, min(sp-1, r1*w_p+c0)), max(0, min(sp-1, r1*w_p+c1))]
        center_feat = groups[:, :, cidx, :].mean(dim=2).mean(dim=1)

        if self.pool_mode == "center_global":
            return torch.cat([center_feat, global_feat], dim=1)

        return center_feat

    def forward(self, band_dict, sensor, H, W, sensor_idx=None):
        sensor = str(sensor)
        H, W   = int(H), int(W)

        if sensor == "s3":
            bb, bb_device, gsd, patch_size = self.backbone_s3, device_s3, 300, 2
        elif sensor == "pl":
            bb, bb_device, gsd, patch_size = self.backbone_pl, device_pl, 3, 50
        else:
            bb, bb_device, gsd, patch_size = self.backbone_s2, device_s2, 10, 8

        band_dict = {k: v.to(bb_device) for k, v in band_dict.items()}
        bb_out = bb.model(band_dict, ground_cover=int(H * gsd),
                          metadata=None, return_channel_params=False)

        if isinstance(bb_out, dict):
            bb_out = {k: v.to(device_head) if isinstance(v, torch.Tensor) else v
                      for k, v in bb_out.items()}
        elif isinstance(bb_out, torch.Tensor):
            bb_out = bb_out.to(device_head)

        feat = self.extract_feat(bb_out, H, W, patch_size)

        if self.use_sensor_emb and sensor_idx is not None:
            feat = torch.cat([feat, self.sensor_emb(sensor_idx)], dim=1)

        if self.use_dense:
            feat = self.shared_dense(feat)

        return {"binary_logit": self.binary_head(feat).squeeze(-1),
                "reg1":         self.reg_head_1(feat).squeeze(-1),
                "reg2":         self.reg_head_2(feat).squeeze(-1)}

# ===============================
# Loss — per-sample normalized
# ===============================
def compute_loss(preds, targets, cfg, model=None):
    reg_weight = cfg["reg_weight"]
    use_uncert = cfg["use_uncertainty"]
    tasks      = cfg["tasks"]

    B = preds["binary_logit"].shape[0]
    per_sample_loss   = torch.zeros(B, device=device_head)
    per_sample_weight = torch.zeros(B, device=device_head)

    tbin = targets["binary"].to(device_head)
    mask = ~torch.isnan(tbin)
    if mask.any():
        b = F.binary_cross_entropy_with_logits(
            preds["binary_logit"],
            torch.nan_to_num(tbin, nan=0.0),
            reduction="none")
        if use_uncert:
            lv = model.log_var_bin
            per_sample_loss[mask]   += torch.exp(-lv) * b[mask] + lv
        else:
            per_sample_loss[mask]   += b[mask]
        per_sample_weight[mask] += 1.0

    if tasks != "binary_only":
        tr1  = targets["reg1"].to(device_head)
        mask = ~torch.isnan(tr1)
        if mask.any():
            r1 = F.mse_loss(preds["reg1"],
                            torch.nan_to_num(tr1, nan=0.0),
                            reduction="none")
            if use_uncert:
                lv = model.log_var_r1
                per_sample_loss[mask]   += torch.exp(-lv) * r1[mask] + lv
            else:
                per_sample_loss[mask]   += reg_weight * r1[mask]
            per_sample_weight[mask] += 1.0

    if tasks == "all":
        tr2  = targets["reg2"].to(device_head)
        mask = ~torch.isnan(tr2)
        if mask.any():
            r2 = F.mse_loss(preds["reg2"],
                            torch.nan_to_num(tr2, nan=0.0),
                            reduction="none")
            if use_uncert:
                lv = model.log_var_r2
                per_sample_loss[mask]   += torch.exp(-lv) * r2[mask] + lv
            else:
                per_sample_loss[mask]   += reg_weight * r2[mask]
            per_sample_weight[mask] += 1.0

    valid = per_sample_weight > 0
    if not valid.any():
        return None
    return (per_sample_loss[valid] / per_sample_weight[valid]).mean()

# ===============================
# Train one epoch for one fold
# ===============================
def train_one_epoch(model, train_loaders, train_dfs, optimizer, cfg, use_emb):
    model.train()
    train_loss, steps = 0, 0

    train_iters = {s: iter(l) for s, l in train_loaders.items()}
    total_steps = sum(len(l) for l in train_loaders.values())

    for _ in range(total_steps):
        keys    = list(train_loaders.keys())
        weights = [len(train_dfs[s]) for s in keys]
        choice  = random.choices(keys, weights=weights)[0]
        try:
            batch = next(train_iters[choice])
        except StopIteration:
            train_iters[choice] = iter(train_loaders[choice])
            batch = next(train_iters[choice])

        optimizer.zero_grad()

        if use_emb:
            bd, tg, H, W, sensor, _, _, _, si = batch
            si    = si.to(device_head)
            tg    = {k: v.to(device_head) for k, v in tg.items()}
            preds = model(bd, sensor[0], H[0], W[0], sensor_idx=si)
        else:
            bd, tg, H, W, sensor, _, _, _ = batch
            tg    = {k: v.to(device_head) for k, v in tg.items()}
            preds = model(bd, sensor[0], H[0], W[0])

        loss = compute_loss(preds, tg, cfg, model)
        if loss is None:
            continue
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        steps      += 1

    return train_loss / max(steps, 1)

# ===============================
# Validate one fold
# ===============================
def val_one_fold(model, val_loaders, cfg, fold):
    model.eval()
    val_loss, val_steps = 0, 0
    preds_by_id = {}
    use_emb = cfg["use_emb"]

    with torch.no_grad():
        for _, loader in val_loaders.items():
            for batch in loader:
                if use_emb:
                    bd, tg, H, W, sensor, id_dt, sb, ec, si = batch
                    si    = si.to(device_head)
                    preds = model(bd, sensor[0], H[0], W[0], sensor_idx=si)
                else:
                    bd, tg, H, W, sensor, id_dt, sb, ec = batch
                    preds = model(bd, sensor[0], H[0], W[0])

                tg   = {k: v.to(device_head) for k, v in tg.items()}
                loss = compute_loss(preds, tg, cfg, model)
                if loss is not None:
                    val_loss  += loss.item()
                    val_steps += 1

                probs = torch.sigmoid(preds["binary_logit"]).cpu().numpy()
                pr1   = preds["reg1"].cpu().numpy()
                pr2   = preds["reg2"].cpu().numpy()
                tbin  = tg["binary"].cpu().numpy()
                tr1   = tg["reg1"].cpu().numpy()
                tr2   = tg["reg2"].cpu().numpy()

                for i in range(len(probs)):
                    iid = id_dt[i]
                    if iid not in preds_by_id:
                        preds_by_id[iid] = {
                            "bp": [], "r1p": [], "r2p": [],
                            "tb": tbin[i], "tr1": tr1[i], "tr2": tr2[i],
                            "sensor": sb[i], "estuary": ec[i]}
                    preds_by_id[iid]["bp"].append(probs[i])
                    preds_by_id[iid]["r1p"].append(pr1[i])
                    preds_by_id[iid]["r2p"].append(pr2[i])

    val_loss /= max(val_steps, 1)
    records = []

    for iid, v in preds_by_id.items():
        ab = np.mean(v["bp"]); ar1 = np.mean(v["r1p"]); ar2 = np.mean(v["r2p"])
        if not np.isnan(v["tb"]):
            records.append({
                "fold":             fold,
                "id_dt":            iid,
                "sensor":           v["sensor"],
                "estuary_class":    v["estuary"],
                "y_true":           int(v["tb"]),
                "y_pred_prob":      float(ab),
                "pred_cell_count":  float(ar1),
                "pred_microcystin": float(ar2),
                "true_cell_count":  float(v["tr1"]) if not np.isnan(v["tr1"]) else np.nan,
                "true_microcystin": float(v["tr2"]) if not np.isnan(v["tr2"]) else np.nan,
            })

    return val_loss, records

# ===============================
# Aggregate metrics across folds
# ===============================
def aggregate_metrics(all_records):
    if not all_records:
        return None, None, None, None, None, None, None

    df = pd.DataFrame(all_records)
    yt = df["y_true"].values.astype(int)
    yp = df["y_pred_prob"].values
    yl = (yp > 0.5).astype(int)

    auc     = roc_auc_score(yt, yp) if len(set(yt)) > 1 else np.nan
    acc     = accuracy_score(yt, yl)
    bal_acc = balanced_accuracy_score(yt, yl)
    f1      = f1_score(yt, yl)

    yr1 = df["true_cell_count"].dropna()
    pr1 = df.loc[yr1.index, "pred_cell_count"]
    yr2 = df["true_microcystin"].dropna()
    pr2 = df.loc[yr2.index, "pred_microcystin"]

    r2_cc = r2_score(yr1, pr1) if len(yr1) > 1 else np.nan
    r2_mc = r2_score(yr2, pr2) if len(yr2) > 1 else np.nan

    return auc, acc, bal_acc, f1, r2_cc, r2_mc, df

# ===============================
# Main
# ===============================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True,
                        choices=list(EXPERIMENTS.keys()))
    args  = parser.parse_args()
    trial = args.experiment

    (unfreeze_mode, use_sensor_emb, use_dense,
     use_uncertainty, reg_weight, tasks, pool_mode) = EXPERIMENTS[trial]

    use_emb = use_sensor_emb

    print(f"\n{'='*60}")
    print(f"Experiment (CV): {trial}")
    print(f"  unfreeze={unfreeze_mode}, dense={use_dense}, uncertainty={use_uncertainty}")
    print(f"  sensor_emb={use_sensor_emb}, pool_mode={pool_mode}")
    print(f"  reg_weight={reg_weight}, tasks={tasks}")
    print(f"{'='*60}\n")

    # ---- Data ----
    df = pd.read_csv(f"{CSV_DIR}/model_data_withsplit_{CLOUD_PERC}pct_0528.csv")
    missing = ['3638_bef', '3636_bef', '3661_bef', '1814_bef']
    df = df[~((df['sensor'] == 's3') & (df['id_dt'].isin(missing)))]
    target_cols = ["binary", "cell_count_log_fin", "microcystin_log_fin"]
    df = df[df[target_cols].notna().any(axis=1)].reset_index(drop=True)
    df['estuary_class'] = df['EST_NAME'].map(CLASSIFICATION_MAP).fillna('Other')

    def get_binary_sampling(row):
        if row["data_type"] == "Microcystin":
            if pd.isna(row["microcystin"]): return 0
            return 1 if row["microcystin"] >= 2 else 0
        return int(row["binary"]) if not pd.isna(row["binary"]) else 0

    df["binary_sampling"] = df.apply(get_binary_sampling, axis=1)

    sensor_to_idx = {s: i for i, s in enumerate(sorted(df["sensor"].unique()))}
    df["sensor_idx"] = df["sensor"].map(sensor_to_idx)

    stats_df = pd.read_csv(
        f"{CSV_DIR}/sensor_band_stats_{CLOUD_PERC}pct_{CV_TYPE}_0528.csv")
    for sensor in stats_df["sensor"].unique():
        sd = stats_df[stats_df["sensor"] == sensor].sort_values("band")
        norm_stats[sensor] = (sd["mean"].values, sd["std"].values)

    cfg = {"use_emb": use_emb, "use_uncertainty": use_uncertainty,
           "reg_weight": reg_weight, "tasks": tasks}

    folds = sorted(df["cv_group"].unique())
    print(f"Running {len(folds)} folds: {folds}")

    # ---- Probe feat_dim once using the full dataset ----
    # (same for all folds since backbone config is fixed)
    backbone_probe, backbone_3_probe, backbone_pl_probe = build_backbones(unfreeze_mode)
    probe_df  = df[df["sensor"] == "s2"].head(8).reset_index(drop=True)
    if len(probe_df) == 0:
        probe_df = df.head(8).reset_index(drop=True)
    probe_loader = torch.utils.data.DataLoader(
        Dataset(probe_df, augment_data=False, return_embeddings=False),
        batch_size=8, shuffle=False, collate_fn=custom_collate)
    probe_batch = next(iter(probe_loader))
    bd_p, _, H_p, W_p, sn_p = probe_batch[0], probe_batch[1], probe_batch[2], probe_batch[3], probe_batch[4]
    sn_p = sn_p[0]
    if sn_p == "s3":
        bb_p, bb_dev_p, gsd_p = backbone_3_probe, device_s3, 300
    elif sn_p == "pl":
        bb_p, bb_dev_p, gsd_p = backbone_pl_probe, device_pl, 3
    else:
        bb_p, bb_dev_p, gsd_p = backbone_probe, device_s2, 10
    bd_p_gpu = {k: v.to(bb_dev_p) for k, v in bd_p.items()}
    with torch.no_grad():
        out_p = bb_p.model(bd_p_gpu, ground_cover=int(H_p[0] * gsd_p),
                           metadata=None, return_channel_params=False)
        if isinstance(out_p, dict):
            out_p = next(v for v in out_p.values() if isinstance(v, torch.Tensor))
        feat_dim = out_p.mean(dim=1).shape[-1]
    del backbone_probe, backbone_3_probe, backbone_pl_probe
    torch.cuda.empty_cache()
    print(f"feat_dim: {feat_dim}")

    # ---- Build per-fold data structures and initialize checkpoints ----
    # Models are NOT kept in memory — saved to disk after each epoch
    fold_meta = {}
    for fold in folds:
        train_df = df[df["cv_group"] != fold].reset_index(drop=True)
        val_df   = df[df["cv_group"] == fold].reset_index(drop=True)

        print(f"Fold {fold}: train={len(train_df)}, val={len(val_df)}")

        train_df["stratum"] = (train_df["cv_group"].astype(str) + "_" +
                               train_df["binary_sampling"].astype(str))
        global_counts = train_df["stratum"].value_counts()

        train_dfs = {s: train_df[train_df["sensor"] == s].reset_index(drop=True)
                     for s in train_df["sensor"].unique()}
        val_dfs   = {s: val_df[val_df["sensor"] == s].reset_index(drop=True)
                     for s in val_df["sensor"].unique()}

        train_loaders = {
            s: torch.utils.data.DataLoader(
                Dataset(d, augment_data=True, return_embeddings=use_emb),
                batch_size=8,
                sampler=make_sampler(d, global_counts),
                collate_fn=custom_collate,
                num_workers=4, pin_memory=True)
            for s, d in train_dfs.items() if len(d) > 0}
        val_loaders = {
            s: torch.utils.data.DataLoader(
                Dataset(d, augment_data=False, return_embeddings=use_emb),
                batch_size=8, shuffle=False,
                collate_fn=custom_collate,
                num_workers=4, pin_memory=True)
            for s, d in val_dfs.items() if len(d) > 0}

        # Initialize fresh model and save initial checkpoint
        backbone, backbone_3, backbone_pl = build_backbones(unfreeze_mode)
        model = MultiTaskThor(
            backbone, backbone_3, backbone_pl, feat_dim,
            use_dense=use_dense,
            use_sensor_emb=use_sensor_emb,
            num_sensors=len(sensor_to_idx),
            use_uncertainty=use_uncertainty,
            pool_mode=pool_mode,
        )
        model.binary_head = model.binary_head.to(device_head)
        model.reg_head_1  = model.reg_head_1.to(device_head)
        model.reg_head_2  = model.reg_head_2.to(device_head)
        if use_dense:
            model.shared_dense = model.shared_dense.to(device_head)
        if use_sensor_emb:
            model.sensor_emb   = model.sensor_emb.to(device_head)

        head_params = (list(model.binary_head.parameters()) +
                       list(model.reg_head_1.parameters()) +
                       list(model.reg_head_2.parameters()))
        if use_dense:
            head_params += list(model.shared_dense.parameters())
        if use_sensor_emb:
            head_params += list(model.sensor_emb.parameters())
        if use_uncertainty:
            head_params += [model.log_var_bin, model.log_var_r1, model.log_var_r2]

        embed_params = [p for bb in [backbone, backbone_3, backbone_pl]
                        for n, p in bb.named_parameters() if p.requires_grad]

        param_groups = [{"params": head_params, "lr": 1e-3}]
        if embed_params:
            param_groups.append({"params": embed_params, "lr": 1e-4})

        optimizer = torch.optim.SGD(param_groups, momentum=0.9,
                                    weight_decay=1e-5, nesterov=True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=200)

        # Save initial checkpoint to disk
        ckpt_path = f"{CKPT_DIR}/{trial}_fold{fold}.pt"
        torch.save({
            "model_state":     model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
        }, ckpt_path)

        # Free GPU memory immediately
        del model, backbone, backbone_3, backbone_pl
        torch.cuda.empty_cache()

        fold_meta[fold] = {
            "train_loaders": train_loaders,
            "train_dfs":     train_dfs,
            "val_loaders":   val_loaders,
            "ckpt_path":     ckpt_path,
        }

        print(f"Fold {fold}: train={len(train_df)}, val={len(val_df)}")

    # ---- Epoch loop ----
    history          = []
    best_val_records = []
    best_auc         = -np.inf
    best_bal_acc     = -np.inf
    best_mean_r2     = -np.inf
    patience_counter = 0
    patience         = 40
    num_epochs       = 200

    save_path = f"{RESULTS_DIR}/cv_training_log_{trial}.csv"
    print(f"\nSaving to: {save_path}")

    for epoch in range(num_epochs):
        print(f"\n{'='*50}")
        print(f"EPOCH {epoch+1}")
        print(f"{'='*50}")

        epoch_records      = []
        epoch_train_losses = []

        for fold in folds:
            fm = fold_meta[fold]

            # Load backbone + model + optimizer + scheduler from checkpoint
            backbone, backbone_3, backbone_pl = build_backbones(unfreeze_mode)
            model = MultiTaskThor(
                backbone, backbone_3, backbone_pl, feat_dim,
                use_dense=use_dense,
                use_sensor_emb=use_sensor_emb,
                num_sensors=len(sensor_to_idx),
                use_uncertainty=use_uncertainty,
                pool_mode=pool_mode,
            )
            model.binary_head = model.binary_head.to(device_head)
            model.reg_head_1  = model.reg_head_1.to(device_head)
            model.reg_head_2  = model.reg_head_2.to(device_head)
            if use_dense:
                model.shared_dense = model.shared_dense.to(device_head)
            if use_sensor_emb:
                model.sensor_emb   = model.sensor_emb.to(device_head)

            head_params = (list(model.binary_head.parameters()) +
                           list(model.reg_head_1.parameters()) +
                           list(model.reg_head_2.parameters()))
            if use_dense:
                head_params += list(model.shared_dense.parameters())
            if use_sensor_emb:
                head_params += list(model.sensor_emb.parameters())
            if use_uncertainty:
                head_params += [model.log_var_bin, model.log_var_r1, model.log_var_r2]

            embed_params = [p for bb in [backbone, backbone_3, backbone_pl]
                            for n, p in bb.named_parameters() if p.requires_grad]

            param_groups = [{"params": head_params, "lr": 1e-3}]
            if embed_params:
                param_groups.append({"params": embed_params, "lr": 1e-4})

            optimizer = torch.optim.SGD(param_groups, momentum=0.9,
                                        weight_decay=1e-5, nesterov=True)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=200)
            
            ckpt = torch.load(fm["ckpt_path"], map_location="cpu")
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            
            # Move optimizer state to the correct device per parameter
            for group in optimizer.param_groups:
                for p in group["params"]:
                    if p in optimizer.state:
                        for k, v in optimizer.state[p].items():
                            if isinstance(v, torch.Tensor):
                                optimizer.state[p][k] = v.to(p.device)
                                

            # Train one epoch
            train_loss = train_one_epoch(
                model=model,
                train_loaders=fm["train_loaders"],
                train_dfs=fm["train_dfs"],
                optimizer=optimizer,
                cfg=cfg,
                use_emb=use_emb,
            )
            epoch_train_losses.append(train_loss)

            # Validate
            val_loss, fold_records = val_one_fold(
                model=model,
                val_loaders=fm["val_loaders"],
                cfg=cfg,
                fold=fold,
            )

            for r in fold_records:
                r["epoch"] = epoch + 1
            epoch_records.extend(fold_records)

            scheduler.step()
            print(f"  Fold {fold}: train_loss={train_loss:.4f}, "
                  f"val_loss={val_loss:.4f}, n_val={len(fold_records)}")

            # Save updated checkpoint and free GPU memory
            torch.save({
                "model_state":     model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
            }, fm["ckpt_path"])

            del model, backbone, backbone_3, backbone_pl, optimizer, scheduler
            torch.cuda.empty_cache()

        # Aggregate across folds
        auc, acc, bal_acc, f1, r2_cc, r2_mc, _ = aggregate_metrics(epoch_records)
        mean_train_loss = np.mean(epoch_train_losses)
        mean_r2 = np.nanmean([r2_cc, r2_mc])

        print(f"\nEpoch {epoch+1} aggregated:")
        print(f"  Train Loss (mean): {mean_train_loss:.4f}")
        print(f"  AUC:               {auc:.4f}")
        print(f"  Balanced Acc:      {bal_acc:.4f}")
        print(f"  F1:                {f1:.4f}")
        print(f"  R2 cell_count:     {r2_cc:.4f}")
        print(f"  R2 microcystin:    {r2_mc:.4f}")

        history.append({
            "epoch":            epoch + 1,
            "train_loss_mean":  mean_train_loss,
            "auc":              auc,
            "accuracy":         acc,
            "balanced_accuracy":bal_acc,
            "f1":               f1,
            "r2_cell_count":    r2_cc,
            "r2_microcystin":   r2_mc,
            "mean_r2":          mean_r2,
        })
        pd.DataFrame(history).to_csv(save_path, index=False)

        # Early stopping on aggregated metrics
        improved_cls = (not np.isnan(auc)) and auc > best_auc and bal_acc > best_bal_acc
        improved_r2  = not np.isnan(mean_r2) and mean_r2 > best_mean_r2

        if improved_cls:
            best_auc = auc; best_bal_acc = bal_acc
            print("  ✅ New best classification (AUC + BalAcc)")
            best_val_records = [{**r, "best_criterion": "cls"}
                                for r in epoch_records]
            pd.DataFrame(best_val_records).to_csv(
                f"{RESULTS_DIR}/cv_val_predictions_{trial}.csv", index=False)

        if improved_r2:
            best_mean_r2 = mean_r2
            print(f"  ✅ New best R2 ({mean_r2:.4f})")
            if not improved_cls:
                best_val_records = [{**r, "best_criterion": "r2"}
                                    for r in epoch_records]
            pd.DataFrame(best_val_records).to_csv(
                f"{RESULTS_DIR}/cv_val_predictions_{trial}.csv", index=False)

        if improved_cls or improved_r2:
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"  Patience: {patience_counter}/{patience}")
            if patience_counter >= patience:
                print("🛑 Early stopping")
                break

    # ---- Final summary ----
    print(f"\n{'='*60}")
    print(f"CV COMPLETE — {trial}")
    best = pd.DataFrame(history).sort_values("auc", ascending=False).iloc[0]
    print(f"Best epoch: {int(best['epoch'])}  "
          f"AUC: {best['auc']:.4f}  "
          f"BalAcc: {best['balanced_accuracy']:.4f}  "
          f"R2_cc: {best['r2_cell_count']:.4f}  "
          f"R2_mc: {best['r2_microcystin']:.4f}")

    # Clean up fold checkpoints
    for fold in folds:
        ckpt_path = fold_meta[fold]["ckpt_path"]
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)
    print("Checkpoints cleaned up.")


if __name__ == "__main__":
    main()