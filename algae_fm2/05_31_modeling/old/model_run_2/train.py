"""
train.py — model_run_2, 20 experiments
Usage: python train.py --experiment exp01_frozen_nodense

Fixed across all experiments:
- Balancing by estuary_class x binary (pos/neg) only, not by sensor
- No pos_weight (balancing handles class imbalance)
- Multitask: binary + cell_count + microcystin (unless experiment drops one)
- Landsat upsampled 40x40 -> 120x120 bilinear
- Data augmentation: random flip + 90 degree rotation
- Sensor averaging at validation time
- Early stopping: AUC + balanced accuracy must both improve (patience=40)
- Optimizer: SGD, momentum=0.9, weight_decay=1e-5, nesterov=True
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
from sklearn.metrics import (roc_auc_score, mean_absolute_error, r2_score,
                             accuracy_score, balanced_accuracy_score, f1_score)
import thor_terratorch_ext  # noqa
from terratorch import BACKBONE_REGISTRY

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["PYTORCH_ALLOC_CONF"]   = "expandable_segments:True"

# ===============================
# Paths
# ===============================
RESULTS_DIR = "/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/results_0605"
CSV_DIR     = "/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/csvs"
CLOUD_PERC  = 10
CV_TYPE     = "split"
BASE_PATH   = f"/work/alm75/algae_052826/model_img_{CLOUD_PERC}pct"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ===============================
# Devices
# ===============================
device_s2   = torch.device("cuda:0")
device_s3   = torch.device("cuda:0")
device_pl   = torch.device("cuda:1")
device_head = torch.device("cuda:0")

# ===============================
# Experiment registry
# Each entry:
# (unfreeze_mode, use_sensor_emb, use_estuary_emb, use_dense,
#  use_uncertainty, reg_weight, loss_type, tasks, label_smoothing,
#  uncertainty_reg_only, spectral_jitter, ft_lr)
#
# unfreeze_mode: "none" | "embed_all" | "full"
# reg_weight: float multiplier on regression tasks (1.0 = equal)
# loss_type: "bce" | "focal" | "huber"  (huber applies to regression only)
# tasks: "all" | "binary_only" | "cellcount_only" | "microcystin_only"
# label_smoothing: float (0.0 = off)
# uncertainty_reg_only: if True, only reg tasks use uncertainty, binary is fixed
# ===============================
EXPERIMENTS = {
    # Freezing / dense checks
    "exp01_frozen_nodense":               ("none",      False, False, False, False, 1.0, "bce", "all",             0.0,  False, False, False),
    "exp02_unfrozen_nodense":             ("embed_all", False, False, False, False, 1.0, "bce", "all",             0.0,  False, False, False),
    "exp03_frozen_dense":                 ("none",      False, False, True,  False, 1.0, "bce", "all",             0.0,  False, False, False),
    "exp04_unfrozen_dense":               ("embed_all", False, False, True,  False, 1.0, "bce", "all",             0.0,  False, False, False),
    # Uncertainty
    "exp05_frozen_dense_uncertainty":     ("none",      False, False, True,  True,  1.0, "bce", "all",             0.0,  False, False, False),
    "exp06_unfrozen_dense_uncertainty":   ("embed_all", False, False, True,  True,  1.0, "bce", "all",             0.0,  False, False, False),
    # Embeddings
    "exp07_sensor_emb":                   ("embed_all", True,  False, True,  False, 1.0, "bce", "all",             0.0,  False, False, False),
    "exp08_estuary_emb":                  ("embed_all", False, True,  True,  False, 1.0, "bce", "all",             0.0,  False, False, False),
    "exp09_sensor_estuary_emb":           ("embed_all", True,  True,  True,  False, 1.0, "bce", "all",             0.0,  False, False, False),
    # Loss function
    "exp10_focal_loss":                   ("embed_all", False, False, True,  False, 1.0, "focal","all",            0.0,  False, False, False),
    "exp11_label_smoothing":              ("embed_all", False, False, True,  False, 1.0, "bce", "all",             0.1,  False, False, False),
    "exp12_huber_loss":                   ("embed_all", False, False, True,  False, 1.0, "huber","all",            0.0,  False, False, False),
    # Regression targets
    "exp13_binary_only":                  ("embed_all", False, False, True,  False, 1.0, "bce", "binary_only",     0.0,  False, False, False),
    "exp14_cellcount_only":               ("embed_all", False, False, True,  False, 1.0, "bce", "cellcount_only",  0.0,  False, False, False),
    "exp15_microcystin_only":             ("embed_all", False, False, True,  False, 1.0, "bce", "microcystin_only",0.0,  False, False, False),
    "exp16_regression_upweight":          ("embed_all", False, False, True,  False, 2.0, "bce", "all",             0.0,  False, False, False),
    "exp17_regression_downweight":        ("embed_all", False, False, True,  False, 0.5, "bce", "all",             0.0,  False, False, False),
    "exp18_uncertainty_regression_only":  ("embed_all", False, False, True,  True,  1.0, "bce", "all",             0.0,  True,  False, False),
    # Combined
    "exp19_dense_focal_estuary_unfrozen": ("embed_all", False, True,  True,  False, 1.0, "focal","all",            0.0,  False, False, False),
    "exp20_dense_huber_uncertainty":      ("embed_all", False, False, True,  True,  1.0, "huber","all",            0.0,  False, False, False),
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
    elif unfreeze_mode == "full":
        for bb in [backbone, backbone_3, backbone_pl]:
            for p in bb.parameters():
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
def augment(img, spectral_jitter=False):
    if random.random() > 0.5:
        img = np.flip(img, axis=2).copy()
    if random.random() > 0.5:
        img = np.flip(img, axis=1).copy()
    k = random.randint(0, 3)
    if k > 0:
        img = np.rot90(img, k=k, axes=(1, 2)).copy()
    if spectral_jitter:
        noise = np.random.normal(1.0, 0.02,
                                 size=(img.shape[0], 1, 1)).astype(np.float32)
        img = img * noise
    return img


# ===============================
# Balanced sampling — by estuary_class x binary only
# ===============================
def balance_per_estuary_class(df):
    dfs = []
    for estuary, group in df.groupby("estuary_class"):
        pos = group[group["binary"] == 1]
        neg = group[group["binary"] == 0]
        if len(pos) == 0 or len(neg) == 0:
            dfs.append(group)
            continue
        n = min(len(pos), len(neg))
        dfs.append(pd.concat([
            pos.sample(n=n, replace=len(pos) < n),
            neg.sample(n=n, replace=len(neg) < n)]))
    return pd.concat(dfs).sample(frac=1).reset_index(drop=True)


# ===============================
# Dataset
# ===============================
class Dataset(torch.utils.data.Dataset):
    def __init__(self, df, augment_data=False, return_embeddings=False,
                 spectral_jitter=False):
        self.df                = df.reset_index(drop=True)
        self.augment_data      = augment_data
        self.return_embeddings = return_embeddings
        self.spectral_jitter   = spectral_jitter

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
            img = augment(img, spectral_jitter=self.spectral_jitter)

        img = np.nan_to_num(img, nan=0.0)

        if   sensor == "ls": bd = band_dict_ls(img)
        elif sensor == "pl": bd = band_dict_pl(img)
        elif sensor == "s3": bd = band_dict_s3(img)
        else:                bd = band_dict_s2(img)

        H, W = img.shape[1], img.shape[2]

        def safe(x):
            return (torch.tensor(float("nan")) if pd.isna(x)
                    else torch.tensor(float(x)))

        targets = {"binary": safe(row["binary"]),
                   "reg1":   safe(row["cell_count_log_fin"]),
                   "reg2":   safe(row["microcystin_log_fin"])}

        base = (bd, targets, H, W, sensor,
                str(row["id_dt"]), str(row["sensor"]),
                str(row["EST_NAME"]) if pd.notna(row["EST_NAME"]) else "")

        if self.return_embeddings:
            return base + (torch.tensor(row["sensor_idx"],  dtype=torch.long),
                           torch.tensor(row["estuary_idx"], dtype=torch.long))
        return base


def custom_collate(batch):
    has_emb = len(batch[0]) == 10
    if has_emb:
        bd, tg, Hs, Ws, sns, ids, sb, ec, si, ei = zip(*batch)
        return ({k: torch.stack([d[k] for d in bd]) for k in bd[0]},
                {k: torch.stack([t[k] for t in tg]) for k in tg[0]},
                torch.tensor(Hs), torch.tensor(Ws),
                list(sns), list(ids), list(sb), list(ec),
                torch.stack(list(si)), torch.stack(list(ei)))
    else:
        bd, tg, Hs, Ws, sns, ids, sb, ec = zip(*batch)
        return ({k: torch.stack([d[k] for d in bd]) for k in bd[0]},
                {k: torch.stack([t[k] for t in tg]) for k in tg[0]},
                torch.tensor(Hs), torch.tensor(Ws),
                list(sns), list(ids), list(sb), list(ec))


# ===============================
# extract_feat
# ===============================
def extract_feat(bb_out, H, W, patch_size):
    if isinstance(bb_out, dict):
        bb_out = next(v for v in bb_out.values() if isinstance(v, torch.Tensor))
    if bb_out.dim() == 2:
        return bb_out
    B, N, D = bb_out.shape
    h_p = H // patch_size
    w_p = W // patch_size
    sp  = h_p * w_p
    if sp == 0 or N < sp or N % sp != 0:
        return bb_out.mean(dim=1)
    ng = N // sp
    try:
        groups = bb_out.view(B, ng, sp, D)
    except Exception:
        return bb_out.mean(dim=1)
    if h_p < 2 or w_p < 2:
        return bb_out.mean(dim=1)
    r0, r1 = h_p//2-1, h_p//2
    c0, c1 = w_p//2-1, w_p//2
    cidx = [max(0, min(sp-1, r0*w_p+c0)), max(0, min(sp-1, r0*w_p+c1)),
            max(0, min(sp-1, r1*w_p+c0)), max(0, min(sp-1, r1*w_p+c1))]
    return groups[:, :, cidx, :].mean(dim=2).mean(dim=1)


# ===============================
# Backbone routing
# ===============================
def route_backbone(model, sensor):
    if sensor == "s3":
        return model.backbone_s3, device_s3, 300, 2
    elif sensor == "pl":
        return model.backbone_pl, device_pl, 3, 50
    else:
        return model.backbone_s2, device_s2, 10, 8


# ===============================
# Model
# ===============================
class MultiTaskThor(nn.Module):
    def __init__(self, backbone_s2, backbone_s3, backbone_pl, feat_dim,
                 use_dense=False, use_sensor_emb=False, use_estuary_emb=False,
                 num_sensors=0, num_estuaries=0, use_uncertainty=False,
                 uncertainty_reg_only=False):
        super().__init__()
        self.backbone_s2          = backbone_s2
        self.backbone_s3          = backbone_s3
        self.backbone_pl          = backbone_pl
        self.use_dense            = use_dense
        self.use_sensor_emb       = use_sensor_emb
        self.use_estuary_emb      = use_estuary_emb
        self.use_uncertainty      = use_uncertainty
        self.uncertainty_reg_only = uncertainty_reg_only

        emb_dim = 0
        if use_sensor_emb:
            self.sensor_emb = nn.Embedding(num_sensors, 8)
            emb_dim += 8
        if use_estuary_emb:
            self.estuary_emb = nn.Embedding(num_estuaries, 16)
            emb_dim += 16

        total_dim = feat_dim + emb_dim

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
            if uncertainty_reg_only:
                # Only regression tasks have learned variance; binary is fixed
                self.log_var_r1 = nn.Parameter(torch.tensor(0.0))
                self.log_var_r2 = nn.Parameter(torch.tensor(0.0))
            else:
                self.log_var_bin = nn.Parameter(torch.tensor(0.0))
                self.log_var_r1  = nn.Parameter(torch.tensor(0.0))
                self.log_var_r2  = nn.Parameter(torch.tensor(0.0))

    def forward(self, band_dict, sensor, H, W,
                sensor_idx=None, estuary_idx=None):
        sensor = str(sensor)
        H, W   = int(H), int(W)
        bb, bb_device, gsd, patch_size = route_backbone(self, sensor)
        band_dict = {k: v.to(bb_device) for k, v in band_dict.items()}

        bb_out = bb.model(band_dict, ground_cover=int(H * gsd),
                          metadata=None, return_channel_params=False)

        if isinstance(bb_out, dict):
            bb_out = {k: v.to(device_head) if isinstance(v, torch.Tensor) else v
                      for k, v in bb_out.items()}
        elif isinstance(bb_out, torch.Tensor):
            bb_out = bb_out.to(device_head)

        feat = extract_feat(bb_out, H, W, patch_size)

        if self.use_sensor_emb and sensor_idx is not None:
            feat = torch.cat([feat, self.sensor_emb(sensor_idx)], dim=1)
        if self.use_estuary_emb and estuary_idx is not None:
            feat = torch.cat([feat, self.estuary_emb(estuary_idx)], dim=1)

        if self.use_dense:
            feat = self.shared_dense(feat)

        return {"binary_logit": self.binary_head(feat).squeeze(-1),
                "reg1":         self.reg_head_1(feat).squeeze(-1),
                "reg2":         self.reg_head_2(feat).squeeze(-1)}


# ===============================
# Loss
# ===============================
def focal_loss(pred, target, gamma=2.0):
    bce  = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
    prob = torch.sigmoid(pred)
    p_t  = prob * target + (1 - prob) * (1 - target)
    return ((1 - p_t) ** gamma * bce).mean()


def compute_loss(preds, targets, cfg, model=None):
    use_uncertainty      = cfg["use_uncertainty"]
    uncertainty_reg_only = cfg["uncertainty_reg_only"]
    loss_type            = cfg["loss_type"]
    reg_weight           = cfg["reg_weight"]
    label_smoothing      = cfg["label_smoothing"]
    tasks                = cfg["tasks"]

    def masked_binary(pred, target):
        mask = ~torch.isnan(target)
        if mask.sum() == 0:
            return None
        t = target[mask]
        p = pred[mask]
        if label_smoothing > 0:
            t = t * (1 - label_smoothing) + 0.5 * label_smoothing
        if loss_type == "focal":
            return focal_loss(p, t)
        return F.binary_cross_entropy_with_logits(p, t)

    def masked_reg(pred, target):
        mask = ~torch.isnan(target)
        if mask.sum() == 0:
            return None
        p, t = pred[mask], target[mask]
        if loss_type == "huber":
            return F.huber_loss(p, t, delta=1.0)
        return F.mse_loss(p, t)

    b  = masked_binary(preds["binary_logit"], targets["binary"].to(device_head))
    r1 = masked_reg(preds["reg1"], targets["reg1"].to(device_head)) if tasks != "microcystin_only" else None
    r2 = masked_reg(preds["reg2"], targets["reg2"].to(device_head)) if tasks != "cellcount_only"   else None

    # Drop tasks not in scope
    if tasks == "binary_only":
        r1, r2 = None, None

    if use_uncertainty and model is not None:
        total = torch.tensor(0.0, device=device_head)
        if uncertainty_reg_only:
            # Binary fixed weight 1.0, reg tasks use learned variance
            if b  is not None: total = total + b
            if r1 is not None: total = total + torch.exp(-model.log_var_r1) * r1 + model.log_var_r1
            if r2 is not None: total = total + torch.exp(-model.log_var_r2) * r2 + model.log_var_r2
        else:
            pairs = [(b, model.log_var_bin), (r1, model.log_var_r1), (r2, model.log_var_r2)]
            for loss, lv in pairs:
                if loss is not None:
                    total = total + torch.exp(-lv) * loss + lv
        return total if total != 0 else None
    else:
        losses = []
        if b  is not None: losses.append(b)
        if r1 is not None: losses.append(reg_weight * r1)
        if r2 is not None: losses.append(reg_weight * r2)
        if not losses:
            return None
        # Normalize by number of non-null tasks for this sample so a sample
        # with only binary is not downweighted vs one with all three labels
        return sum(losses) / len(losses)


# ===============================
# Validation
# ===============================
def run_val(model, val_loaders, cfg):
    model.eval()
    val_loss, val_steps = 0, 0
    preds_by_id = {}

    with torch.no_grad():
        for _, loader in val_loaders.items():
            for batch in loader:
                if cfg["use_emb"]:
                    bd, tg, H, W, sensor, id_dt, sb, ec, si, ei = batch
                    si = si.to(device_head)
                    ei = ei.to(device_head)
                    preds = model(bd, sensor[0], H[0], W[0],
                                  sensor_idx=si, estuary_idx=ei)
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
    yb, pb, yr1, pr1_, yr2, pr2_, records = [], [], [], [], [], [], []

    for iid, v in preds_by_id.items():
        ab  = np.mean(v["bp"])
        ar1 = np.mean(v["r1p"])
        ar2 = np.mean(v["r2p"])
        if not np.isnan(v["tb"]):
            yb.append(v["tb"]); pb.append(ab)
            records.append({"id_dt": iid, "sensor": v["sensor"],
                            "estuary_class": v["estuary"],
                            "y_true": int(v["tb"]), "y_pred_prob": float(ab)})
        if not np.isnan(v["tr1"]): yr1.append(v["tr1"]); pr1_.append(ar1)
        if not np.isnan(v["tr2"]): yr2.append(v["tr2"]); pr2_.append(ar2)

    yt  = np.array(yb).astype(int)
    yp  = np.array(pb)
    auc = roc_auc_score(yt, yp) if len(set(yt)) > 1 else np.nan
    yl  = (yp > 0.5).astype(int)

    return dict(
        val_loss=val_loss,
        auc=auc,
        accuracy=accuracy_score(yt, yl),
        balanced_accuracy=balanced_accuracy_score(yt, yl),
        f1=f1_score(yt, yl),
        mae_cell_count=mean_absolute_error(yr1, pr1_) if yr1 else np.nan,
        mae_microcystin=mean_absolute_error(yr2, pr2_) if yr2 else np.nan,
        r2_cell_count=r2_score(yr1, pr1_) if len(yr1) > 1 else np.nan,
        r2_microcystin=r2_score(yr2, pr2_) if len(yr2) > 1 else np.nan,
    ), records


# ===============================
# Main
# ===============================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True,
                        choices=list(EXPERIMENTS.keys()))
    args  = parser.parse_args()
    trial = args.experiment

    (unfreeze_mode, use_sensor_emb, use_estuary_emb, use_dense,
     use_uncertainty, reg_weight, loss_type, tasks,
     label_smoothing, uncertainty_reg_only,
     spectral_jitter, ft_lr) = EXPERIMENTS[trial]

    use_emb = use_sensor_emb or use_estuary_emb

    print(f"\n{'='*60}")
    print(f"Experiment: {trial}")
    print(f"  unfreeze={unfreeze_mode}, dense={use_dense}, "
          f"uncertainty={use_uncertainty}, reg_only_uncert={uncertainty_reg_only}")
    print(f"  sensor_emb={use_sensor_emb}, estuary_emb={use_estuary_emb}")
    print(f"  loss={loss_type}, tasks={tasks}, reg_weight={reg_weight}, "
          f"label_smoothing={label_smoothing}")
    print(f"{'='*60}\n")

    # ---- Data ----
    df = pd.read_csv(
        f"{CSV_DIR}/model_data_withsplit_{CLOUD_PERC}pct_0528.csv")
    missing = ['3638_bef', '3636_bef', '3661_bef', '1814_bef']
    df = df[~((df['sensor'] == 's3') & (df['id_dt'].isin(missing)))]
    target_cols = ["binary", "cell_count_log_fin", "microcystin_log_fin"]
    df = df[df[target_cols].notna().any(axis=1)].reset_index(drop=True)
    df['estuary_class'] = df['EST_NAME'].map(CLASSIFICATION_MAP).fillna('Other')

    sensor_to_idx  = {s: i for i, s in enumerate(sorted(df["sensor"].unique()))}
    estuary_to_idx = {e: i for i, e in enumerate(sorted(df["estuary_class"].unique()))}
    df["sensor_idx"]  = df["sensor"].map(sensor_to_idx)
    df["estuary_idx"] = df["estuary_class"].map(estuary_to_idx)

    stats_df = pd.read_csv(
        f"{CSV_DIR}/sensor_band_stats_{CLOUD_PERC}pct_{CV_TYPE}_0528.csv")
    for sensor in stats_df["sensor"].unique():
        sd = stats_df[stats_df["sensor"] == sensor].sort_values("band")
        norm_stats[sensor] = (sd["mean"].values, sd["std"].values)

    train_df_raw = df[df["split"] == "train"].reset_index(drop=True)
    val_df       = df[df["split"] == "val"].reset_index(drop=True)

    # Balance by estuary_class x binary (no pos_weight)
    train_df = balance_per_estuary_class(train_df_raw)

    print(f"Train (after balancing): {len(train_df)}, Val: {len(val_df)}")
    pos = (train_df["binary"] == 1).sum()
    neg = (train_df["binary"] == 0).sum()
    print(f"Pos: {pos}, Neg: {neg} (no pos_weight applied)")

    train_dfs = {s: train_df[train_df["sensor"] == s].reset_index(drop=True)
                 for s in train_df["sensor"].unique()}
    val_dfs   = {s: val_df[val_df["sensor"] == s].reset_index(drop=True)
                 for s in val_df["sensor"].unique()}

    train_loaders = {
        s: torch.utils.data.DataLoader(
            Dataset(d, augment_data=True, return_embeddings=use_emb,
                    spectral_jitter=spectral_jitter),
            batch_size=8, shuffle=True, collate_fn=custom_collate,
            num_workers=4, pin_memory=True)
        for s, d in train_dfs.items() if len(d) > 0}
    val_loaders = {
        s: torch.utils.data.DataLoader(
            Dataset(d, augment_data=False, return_embeddings=use_emb),
            batch_size=8, shuffle=False, collate_fn=custom_collate,
            num_workers=4, pin_memory=True)
        for s, d in val_dfs.items() if len(d) > 0}

    # ---- Backbones ----
    backbone, backbone_3, backbone_pl = build_backbones(unfreeze_mode)

    # ---- feat_dim probe ----
    first_s = next(iter(train_loaders))
    sample  = next(iter(train_loaders[first_s]))
    bd, _, H, W = sample[0], sample[1], sample[2], sample[3]
    sn = sample[4][0]
    if sn == "s3":
        bb_probe, bb_dev, gsd_probe = backbone_3, device_s3, 300
    elif sn == "pl":
        bb_probe, bb_dev, gsd_probe = backbone_pl, device_pl, 3
    else:
        bb_probe, bb_dev, gsd_probe = backbone, device_s2, 10

    bd_gpu = {k: v.to(bb_dev) for k, v in bd.items()}
    with torch.no_grad():
        out = bb_probe.model(bd_gpu, ground_cover=int(H[0] * gsd_probe),
                             metadata=None, return_channel_params=False)
        if isinstance(out, dict):
            out = next(v for v in out.values() if isinstance(v, torch.Tensor))
        feat_dim = out.mean(dim=1).shape[-1]

    # ---- Model ----
    model = MultiTaskThor(
        backbone, backbone_3, backbone_pl, feat_dim,
        use_dense=use_dense,
        use_sensor_emb=use_sensor_emb,
        use_estuary_emb=use_estuary_emb,
        num_sensors=len(sensor_to_idx),
        num_estuaries=len(estuary_to_idx),
        use_uncertainty=use_uncertainty,
        uncertainty_reg_only=uncertainty_reg_only,
    )
    model.binary_head = model.binary_head.to(device_head)
    model.reg_head_1  = model.reg_head_1.to(device_head)
    model.reg_head_2  = model.reg_head_2.to(device_head)
    if use_dense:
        model.shared_dense = model.shared_dense.to(device_head)
    if use_sensor_emb:
        model.sensor_emb   = model.sensor_emb.to(device_head)
    if use_estuary_emb:
        model.estuary_emb  = model.estuary_emb.to(device_head)

    # ---- Optimizer ----
    head_params = (list(model.binary_head.parameters()) +
                   list(model.reg_head_1.parameters()) +
                   list(model.reg_head_2.parameters()))
    if use_dense:
        head_params += list(model.shared_dense.parameters())
    if use_sensor_emb:
        head_params += list(model.sensor_emb.parameters())
    if use_estuary_emb:
        head_params += list(model.estuary_emb.parameters())
    if use_uncertainty:
        if uncertainty_reg_only:
            head_params += [model.log_var_r1, model.log_var_r2]
        else:
            head_params += [model.log_var_bin, model.log_var_r1, model.log_var_r2]

    embed_params = [p for bb in [backbone, backbone_3, backbone_pl]
                    for n, p in bb.named_parameters()
                    if p.requires_grad and unfreeze_mode != "full"]
    all_bb_params = [p for bb in [backbone, backbone_3, backbone_pl]
                     for p in bb.parameters()
                     if p.requires_grad and unfreeze_mode == "full"]

    head_lr = 1e-4 if ft_lr else 1e-3
    bb_lr   = 1e-5 if ft_lr else 1e-4

    param_groups = [{"params": head_params, "lr": head_lr}]
    if all_bb_params:
        param_groups.append({"params": all_bb_params, "lr": bb_lr})
    elif embed_params:
        param_groups.append({"params": embed_params,  "lr": bb_lr})

    optimizer = torch.optim.SGD(param_groups, momentum=0.9,
                                weight_decay=1e-5, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=200)

    # ---- cfg dict passed to loss and val ----
    cfg = {
        "use_emb":              use_emb,
        "use_uncertainty":      use_uncertainty,
        "uncertainty_reg_only": uncertainty_reg_only,
        "loss_type":            loss_type,
        "reg_weight":           reg_weight,
        "label_smoothing":      label_smoothing,
        "tasks":                tasks,
    }

    # ---- Training ----
    save_path        = f"{RESULTS_DIR}/training_log_{trial}.csv"
    history          = []
    best_auc         = -np.inf
    best_bal_acc     = -np.inf
    patience_counter = 0
    patience         = 40
    num_epochs       = 200

    print(f"Saving to: {save_path}")

    for epoch in range(num_epochs):
        print(f"\n=== Epoch {epoch+1} ===")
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
                bd, tg, H, W, sensor, _, _, _, si, ei = batch
                si = si.to(device_head); ei = ei.to(device_head)
                tg = {k: v.to(device_head) for k, v in tg.items()}
                preds = model(bd, sensor[0], H[0], W[0],
                              sensor_idx=si, estuary_idx=ei)
            else:
                bd, tg, H, W, sensor, _, _, _ = batch
                tg = {k: v.to(device_head) for k, v in tg.items()}
                preds = model(bd, sensor[0], H[0], W[0])

            loss = compute_loss(preds, tg, cfg, model)
            if loss is None:
                continue

            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            steps      += 1

        train_loss /= max(steps, 1)
        metrics, val_records = run_val(model, val_loaders, cfg)

        print(f"Train Loss:      {train_loss:.4f}")
        print(f"Val Loss:        {metrics['val_loss']:.4f}")
        print(f"AUC:             {metrics['auc']:.4f}")
        print(f"Balanced Acc:    {metrics['balanced_accuracy']:.4f}")
        print(f"F1:              {metrics['f1']:.4f}")
        print(f"MAE cell_count:  {metrics['mae_cell_count']:.4f} | "
              f"R2: {metrics['r2_cell_count']:.4f}")
        print(f"MAE microcystin: {metrics['mae_microcystin']:.4f} | "
              f"R2: {metrics['r2_microcystin']:.4f}")

        row = {"epoch": epoch+1, "train_loss": train_loss}
        row.update(metrics)
        history.append(row)
        pd.DataFrame(history).to_csv(save_path, index=False)

        auc     = metrics["auc"]
        bal_acc = metrics["balanced_accuracy"]

        if (not np.isnan(auc)) and auc > best_auc and bal_acc > best_bal_acc:
            best_auc = auc; best_bal_acc = bal_acc
            patience_counter = 0
            print("✅ New best model")
            vdf = pd.DataFrame([{**r, "epoch": epoch+1} for r in val_records])
            vdf.to_csv(
                f"{RESULTS_DIR}/val_predictions_{trial}.csv", index=False)
        else:
            patience_counter += 1
            print(f"Patience: {patience_counter}/{patience}")
            if patience_counter >= patience:
                print("🛑 Early stopping")
                break

        scheduler.step()


if __name__ == "__main__":
    main()