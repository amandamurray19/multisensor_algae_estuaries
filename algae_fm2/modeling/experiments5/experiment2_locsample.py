#### THIS ONE has sensor and estuary embeddings
# ===============================
# COMPLETE TRAINING CELL
# Backbone frozen + validation + metrics
# ===============================
trial_name = 'experiment2_locsample'

import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import rasterio
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

x = torch.tensor([1.0]).cuda()
print(x)
from sklearn.metrics import roc_auc_score, mean_absolute_error
from sklearn.metrics import r2_score

# Register THOR
import thor_terratorch_ext  # noqa
from terratorch import BACKBONE_REGISTRY

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ===============================
# 1a) Build THOR Backbone 1
# ===============================

model_bands = [
    "COASTAL_AEROSOL",
    "BLUE",
    "GREEN",
    "RED",
    "RED_EDGE_1",
    "RED_EDGE_2",
    "RED_EDGE_3",
    "NIR_BROAD",
    "NIR_NARROW",
    "WATER_VAPOR",
    "SWIR_1",
    "SWIR_2",
]

backbone = BACKBONE_REGISTRY.build(
    "thor_v1_base",
    pretrained=True,
    model_bands=model_bands,
    input_params=dict(
        ground_covers=[2240],
        flexivit_patch_size_seqs=[16],
    ),
).to(device)
backbone.model.channels["S2:SWIR1"]["GSD"] = 10
backbone.model.channels["S2:CoastAerosal"]["GSD"] = 10
backbone.model.channels["S2:RE1"]["GSD"] = 10
backbone.model.channels["S2:RE2"]["GSD"] = 10
backbone.model.channels["S2:RE3"]["GSD"] = 10
backbone.model.channels["S2:RE4"]["GSD"] = 10
backbone.model.channels["S2:WaterVapor"]["GSD"] = 10
backbone.model.channels["S2:SWIR1"]["GSD"] = 10
backbone.model.channels["S2:SWIR2"]["GSD"] = 10
# Freeze backbone
for p in backbone.parameters():
    p.requires_grad = False

backbone.eval()

# ===============================
# 1b) Build THOR Backbone 1
# ===============================

S3_bands = [
    # "OA01_REFLECTANCE",
    "OA02_REFLECTANCE",
    "OA03_REFLECTANCE",
    "OA04_REFLECTANCE",
    "OA06_REFLECTANCE",
    "OA07_REFLECTANCE",
    "OA08_REFLECTANCE",
    "OA09_REFLECTANCE",
    "OA10_REFLECTANCE",
    "OA11_REFLECTANCE",
    "OA12_REFLECTANCE",
    # "OA13_REFLECTANCE",
    # "OA14_REFLECTANCE",
    # "OA15_REFLECTANCE",
    "OA16_REFLECTANCE",
    "OA17_REFLECTANCE",
    # "OA18_REFLECTANCE",
    # "OA19_REFLECTANCE",
    # "OA20_REFLECTANCE",
    # "OA21_REFLECTANCE",
]

backbone_3 = BACKBONE_REGISTRY.build(
    "thor_v1_base",
    pretrained=True,
    model_bands=S3_bands,
    input_params=dict(
        ground_covers=[4800],
        flexivit_patch_size_seqs=[2],
    ),
).to(device)

backbone_3.model.channels["S3:Oa01_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa02_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa03_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa04_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa05_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa06_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa07_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa08_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa09_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa10_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa11_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa12_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa13_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa14_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa15_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa16_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa17_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa18_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa19_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa20_reflectance"]["GSD"] = 300
backbone_3.model.channels["S3:Oa21_reflectance"]["GSD"] = 300

# Freeze backbone
for p in backbone_3.parameters():
    p.requires_grad = False

# ===============================
# 1b) Build PL Backbone 1
# ===============================
model_bands_pl = [
    "COASTAL_AEROSOL",
    "BLUE",
    "GREEN",
    "RED",
    "RED_EDGE_1",
    # "RED_EDGE_2",
    # "RED_EDGE_3",
    # "NIR_BROAD",
    "NIR_NARROW",
    # "WATER_VAPOR",
    # "SWIR_1",
    # "SWIR_2",
]

backbone_pl = BACKBONE_REGISTRY.build(
    "thor_v1_base",
    pretrained=True,
    model_bands=model_bands_pl,
    input_params=dict(
        ground_covers=[672],
        flexivit_patch_size_seqs=[16],
    ),
).to(device)

backbone_pl.model.channels["S2:CoastAerosal"]["GSD"] = 3
backbone_pl.model.channels["S2:Blue"]["GSD"] = 3
backbone_pl.model.channels["S2:Green"]["GSD"] = 3
backbone_pl.model.channels["S2:Red"]["GSD"] = 3
backbone_pl.model.channels["S2:RE1"]["GSD"] = 3
backbone_pl.model.channels["S2:RE4"]["GSD"] = 3

# Freeze backbone
for p in backbone_pl.parameters():
    p.requires_grad = False
    
def unfreeze_embeddings(backbone):
    for name, p in backbone.named_parameters():
        if "patch_embed" in name or "band_embed" in name:
            p.requires_grad = True

# apply to both
unfreeze_embeddings(backbone)
unfreeze_embeddings(backbone_3)
unfreeze_embeddings(backbone_pl)

# ===============================
# 2) Band Mapping
# ===============================

def make_band_tensor(img, band_idx, sensor):
    means, stds = norm_stats[sensor]

    mean = means[band_idx]
    std = stds[band_idx] if stds[band_idx] != 0 else 1.0

    band = (img[band_idx] - mean) / std
    band = np.nan_to_num(band, nan=0.0)

    return torch.from_numpy(band).float().unsqueeze(0)

def band_dict_ls(img):
    sensor = "ls"
    return {
        "S2:CoastAerosal": make_band_tensor(img, 0, sensor),
        "S2:Blue": make_band_tensor(img, 1, sensor),
        "S2:Green": make_band_tensor(img, 2, sensor),
        "S2:Red": make_band_tensor(img, 3, sensor),
        "S2:RE4": make_band_tensor(img, 4, sensor),
        "S2:SWIR1": make_band_tensor(img, 5, sensor),
        "S2:SWIR2": make_band_tensor(img, 6, sensor),
    }

def band_dict_pl4(img):
    sensor = "pl4"
    return {
        "S2:Blue": make_band_tensor(img, 0, sensor),
        "S2:Green": make_band_tensor(img, 1, sensor),
        "S2:Red": make_band_tensor(img, 2, sensor),
        "S2:RE4": make_band_tensor(img, 3, sensor),
    }

def band_dict_pl8(img):
    sensor = "pl8"
    return {
        "S2:CoastAerosal": make_band_tensor(img, 0, sensor),
        "S2:Blue": make_band_tensor(img, 1, sensor),
        "S2:Green": make_band_tensor(img, 3, sensor),
        "S2:Red": make_band_tensor(img, 5, sensor),
        "S2:RE1": make_band_tensor(img, 6, sensor),
        "S2:RE4": make_band_tensor(img, 7, sensor),
    }
    
def band_dict_s2(img):
    sensor = "s2"
    return {
        "S2:CoastAerosal": make_band_tensor(img, 0, sensor),
        "S2:Blue": make_band_tensor(img, 1, sensor),
        "S2:Green": make_band_tensor(img, 2, sensor),
        "S2:Red": make_band_tensor(img, 3, sensor),
        "S2:RE1": make_band_tensor(img, 4, sensor),
        "S2:RE2": make_band_tensor(img, 5, sensor),
        "S2:RE3": make_band_tensor(img, 6, sensor),
        "S2:NIR": make_band_tensor(img, 7, sensor),
        "S2:RE4": make_band_tensor(img, 8, sensor),
        "S2:WaterVapor": make_band_tensor(img, 9, sensor),
        "S2:SWIR1": make_band_tensor(img, 10, sensor),
        "S2:SWIR2": make_band_tensor(img, 11, sensor),
    }
S3_bands = [
    # "OA01_REFLECTANCE",
    "OA02_REFLECTANCE",
    "OA03_REFLECTANCE",
    "OA04_REFLECTANCE",
    "OA06_REFLECTANCE",
    "OA07_REFLECTANCE",
    "OA08_REFLECTANCE",
    "OA09_REFLECTANCE",
    "OA10_REFLECTANCE",
    "OA11_REFLECTANCE",
    "OA12_REFLECTANCE",
    # "OA13_REFLECTANCE",
    # "OA14_REFLECTANCE",
    # "OA15_REFLECTANCE",
    "OA16_REFLECTANCE",
    "OA17_REFLECTANCE",
    # "OA18_REFLECTANCE",
    # "OA19_REFLECTANCE",
    # "OA20_REFLECTANCE",
    # "OA21_REFLECTANCE",
]
def band_dict_s3(img):
    sensor = "s3"
    return {
        "S3:Oa02_reflectance": make_band_tensor(img, 0, sensor),
        "S3:Oa03_reflectance": make_band_tensor(img, 1, sensor),
        "S3:Oa04_reflectance": make_band_tensor(img, 2, sensor),
        "S3:Oa06_reflectance": make_band_tensor(img, 3, sensor),
        "S3:Oa07_reflectance": make_band_tensor(img, 4, sensor),
        "S3:Oa08_reflectance": make_band_tensor(img, 5, sensor),
        "S3:Oa09_reflectance": make_band_tensor(img, 6, sensor),
        "S3:Oa10_reflectance": make_band_tensor(img, 7, sensor),
        "S3:Oa11_reflectance": make_band_tensor(img, 8, sensor),
        "S3:Oa12_reflectance": make_band_tensor(img, 9, sensor),
        "S3:Oa16_reflectance": make_band_tensor(img, 10, sensor),
        "S3:Oa17_reflectance": make_band_tensor(img, 11, sensor),
    }

# ===============================
# 3) Model
# ===============================
# class MultiTaskThor(nn.Module):

#     def __init__(self, backbone_s2, backbone_s3, feat_dim):
#         super().__init__()

#         self.backbone_s2 = backbone_s2
#         self.backbone_s3 = backbone_s3

#         self.binary_head = nn.Linear(feat_dim, 1)
#         self.reg_head_1 = nn.Linear(feat_dim, 1)
#         self.reg_head_2 = nn.Linear(feat_dim, 1)
#         self.reg_head_3 = nn.Linear(feat_dim, 1)

#         self.log_var_bin = nn.Parameter(torch.tensor(0.0))
#         self.log_var_r1 = nn.Parameter(torch.tensor(0.0))
#         self.log_var_r2 = nn.Parameter(torch.tensor(0.0))
#         self.log_var_r3 = nn.Parameter(torch.tensor(0.0))

class BinaryTaskThor(nn.Module):

    def __init__(self, backbone_s2, backbone_s3, backbone_pl, feat_dim,
                 num_sensors, num_estuaries):
        super().__init__()

        self.backbone_s2 = backbone_s2
        self.backbone_s3 = backbone_s3
        self.backbone_pl = backbone_pl

        # ---- Embeddings ----
        self.sensor_emb = nn.Embedding(num_sensors, 8)
        self.estuary_emb = nn.Embedding(num_estuaries, 16)

        total_feat_dim = feat_dim + 8 + 16

        hidden = 256

        self.binary_head = nn.Sequential(
            nn.Linear(total_feat_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    def extract_feat(self, bb_out, H, W, patch_size=16):
    
        if isinstance(bb_out, dict):
            bb_out = next(v for v in bb_out.values() if isinstance(v, torch.Tensor))
    
        # If already pooled
        if bb_out.dim() == 2:
            return bb_out
    
        B, N, D = bb_out.shape
    
        # Estimate patch grid safely
        h_patches = H // patch_size
        w_patches = W // patch_size
    
        spatial = h_patches * w_patches
    
        # 🚨 SAFETY: if mismatch, fallback
        if spatial == 0 or N < spatial or N % spatial != 0:
            return bb_out.mean(dim=1)
    
        num_groups = N // spatial
    
        try:
            groups = bb_out.view(B, num_groups, spatial, D)
        except:
            return bb_out.mean(dim=1)
    
        # 🚨 SAFETY: ensure valid center indices
        if h_patches < 2 or w_patches < 2:
            return bb_out.mean(dim=1)
    
        r0 = h_patches // 2 - 1
        r1 = h_patches // 2
        c0 = w_patches // 2 - 1
        c1 = w_patches // 2
    
        center_idx = [
            r0 * w_patches + c0,
            r0 * w_patches + c1,
            r1 * w_patches + c0,
            r1 * w_patches + c1,
        ]
    
        # 🚨 SAFETY: clamp indices
        center_idx = [max(0, min(spatial - 1, idx)) for idx in center_idx]
    
        selected = groups[:, :, center_idx, :]
        per_group = selected.mean(dim=2)
        feat = per_group.mean(dim=1)
    
        return feat
            
    def forward(self, band_dict, sensor, H, W, sensor_idx, estuary_idx):
    
        sensor = str(sensor)
        H = int(H)
        W = int(W)
    
        if sensor == "s3":
            bb = self.backbone_s3
            gsd = 300
        elif sensor == "ls":
            bb = self.backbone_s2
            gsd = 10
        elif sensor in ["pl4", "pl8"]:
            bb = self.backbone_pl
            gsd = 3
        else:
            bb = self.backbone_s2
            gsd = 10
    
        ground_cover = int(H * gsd)
    
        bb_out = bb.model(
            band_dict,
            ground_cover=ground_cover,
            metadata=None,
            return_channel_params=False
        )
    
        feat = self.extract_feat(bb_out, H, W)
    
        # ---- embeddings ----
        sensor_vec = self.sensor_emb(sensor_idx)
        estuary_vec = self.estuary_emb(estuary_idx)
    
        # ensure correct shape
        if sensor_vec.dim() == 1:
            sensor_vec = sensor_vec.unsqueeze(0)
        if estuary_vec.dim() == 1:
            estuary_vec = estuary_vec.unsqueeze(0)
    
        feat = torch.cat([feat, sensor_vec, estuary_vec], dim=1)
    
        return {
            "binary_logit": self.binary_head(feat).squeeze(-1)
        }
        
    def binary_loss(self, preds, targets):
    
        pred = preds["binary_logit"]
        target = targets["binary"]
    
        mask = ~torch.isnan(target)
        if mask.sum() == 0:
            return None
    
        pred = pred[mask]
        target = target[mask]
    
        return F.binary_cross_entropy_with_logits(
            pred,
            target,
            pos_weight=pos_weight
        )

# ===============================
# 4) Dataset and Norm Stats
# ===============================
BASE_PATH = "/work/alm75/algae_fm/model_img"

df = pd.read_csv("../model_data_withsplit_0317.csv", index_col=0)

# ---- Define binary target ----
df.loc[
    (df['cell_count'] >= 20000) | (df['microcystin'] >= 2),
    'binary'
] = 1

classification_map = {
    # --- South Atlantic (SC/GA) ---
    "Charleston Harbor": "SouthAtlantic_Polyhaline",
    "Winyah Bay": "SouthAtlantic_Polyhaline",
    "St. Helena Sound": "SouthAtlantic_Polyhaline",
    "Stono/North Edisto Rivers": "SouthAtlantic_Polyhaline",
    "North/South Santee Rivers": "SouthAtlantic_Polyhaline",
    "Savannah River": "SouthAtlantic_Polyhaline",

    # --- NC Coastal (Albemarle-Pamlico) ---
    "Bogue Sound": "NC_Polyhaline",
    "Pamlico Sound": "NC_Polyhaline",
    "Neuse River": "NC_Oligohaline",
    "New River": "NC_Oligohaline",
    "Pamlico/Pungo Rivers": "NC_Oligohaline",
    "Albemarle Sound": "NC_Transitional",

    # --- Chesapeake Bay System ---
    "Chesapeake Bay Mainstem": "Chesapeake_Mesohaline",
    "Tangier/Pocomoke Sound": "Chesapeake_Mesohaline",
    "Eastern Bay": "Chesapeake_Mesohaline",
    "Rappahannock River": "Chesapeake_Mesohaline",
    "York River": "Chesapeake_Mesohaline",
    "James River": "Chesapeake_Mesohaline",
    "Potomac River": "Chesapeake_Mesohaline",
    "Patuxent River": "Chesapeake_Mesohaline",
    "Severn River": "Chesapeake_Mesohaline",
    "Choptank River": "Chesapeake_Mesohaline",
    "Chester River": "Chesapeake_Mesohaline",
    "Lynnhaven River": "Chesapeake_Mesohaline",
    "Honga River": "Chesapeake_Mesohaline",
    "Piankatank River/Mobjack Bay": "Chesapeake_Mesohaline",
    "Patapsco/Gunpowder Rivers": "Chesapeake_Oligohaline",
    "Elk/Sassafras Rivers": "Chesapeake_Oligohaline",
    "Susquehanna River": "Chesapeake_Oligohaline",

    # --- Delaware System ---
    "Delaware Bay": "Delaware_Transitional",
    "Delaware Inland Bays": "Delaware_Lagoon",
    "Maryland Inland Bays": "Delaware_Lagoon",
}

df['estuary_class'] = df['EST_NAME'].map(classification_map)
df['estuary_class'] = df['estuary_class'].fillna('Other')

# ---- Keep only valid targets ----
df = df[df["binary"].notna()].reset_index(drop=True)

# ---- Validate S3 tiles ----
def is_valid_s3(row):
    if row["sensor"] != "s3":
        return True
    
    path = f"{BASE_PATH}/{row['sensor']}_{row['id_dt']}.tif"
    try:
        with rasterio.open(path) as src:
            H, W = src.height, src.width
        return (H == 16 and W == 16)
    except:
        return False

df = df[df.apply(is_valid_s3, axis=1)].reset_index(drop=True)

# ---- Encode categorical variables ----
sensor_to_idx = {s: i for i, s in enumerate(sorted(df["sensor"].unique()))}
estuary_to_idx = {e: i for i, e in enumerate(sorted(df["estuary_class"].unique()))}

df["sensor_idx"] = df["sensor"].map(sensor_to_idx)
df["estuary_idx"] = df["estuary_class"].map(estuary_to_idx)

num_sensors = len(sensor_to_idx)
num_estuaries = len(estuary_to_idx)

print("Sensors:", sensor_to_idx)
print("Estuaries:", num_estuaries)


# ---- Load normalization stats ----
stats_df = pd.read_csv("../sensor_band_stats_train_0317.csv")

norm_stats = {}
for sensor in stats_df["sensor"].unique():
    sensor_df = stats_df[stats_df["sensor"] == sensor].sort_values("band")
    norm_stats[sensor] = (
        sensor_df["mean"].values,
        sensor_df["std"].values,
    )

# ===============================
# Dataset
# ===============================
class Dataset(torch.utils.data.Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sensor = row["sensor"]
        path = f"{BASE_PATH}/{sensor}_{row['id_dt']}.tif"

        with rasterio.open(path) as src:
            img = src.read().astype(np.float32)

        img = np.nan_to_num(img, nan=0.0)

        # ---- Band mapping ----
        if sensor == "ls":
            band_dict = band_dict_ls(img)
        elif sensor == "pl4":
            band_dict = band_dict_pl4(img)
        elif sensor == "pl8":
            band_dict = band_dict_pl8(img)
        elif sensor == "s3":
            band_dict = band_dict_s3(img)
        else:
            band_dict = band_dict_s2(img)

        H, W = img.shape[1], img.shape[2]

        # ---- Target ----
        binary = row["binary"]
        if pd.isna(binary):
            binary = float("nan")

        targets = {
            "binary": torch.tensor(binary, dtype=torch.float32)
        }
    
        return band_dict, targets, H, W, sensor, \
               torch.tensor(row["sensor_idx"], dtype=torch.long), \
               torch.tensor(row["estuary_idx"], dtype=torch.long), \
               row["id_dt"], row["sensor"], row["estuary_class"]

# ===============================
# Train / Validation Split
# ===============================
# train_df = df[df["split"] == "train"].reset_index(drop=True)
val_df   = df[df["split"] == "val"].reset_index(drop=True)

# NOTE: Can change this back if only want balanced per estuary
# def balance_per_estuary(df):
#     balanced_dfs = []

#     for estuary, group in df.groupby("estuary_class"):
#         pos = group[group["binary"] == 1]
#         neg = group[group["binary"] == 0]

#         if len(pos) == 0 or len(neg) == 0:
#             balanced_dfs.append(group)
#             continue
            
#         n = min(len(pos), len(neg))

#         pos_sampled = pos.sample(n=n, replace=len(pos) < n, random_state=42)
#         neg_sampled = neg.sample(n=n, replace=len(neg) < n, random_state=42)

#         balanced = pd.concat([pos_sampled, neg_sampled])
#         balanced_dfs.append(balanced)

#     return pd.concat(balanced_dfs).sample(frac=1, random_state=42).reset_index(drop=True)
# train_df = balance_per_estuary(
#     df[df["split"] == "train"].reset_index(drop=True)
# )

def balance_per_estuary_sensor(df):
    balanced_dfs = []

    for (sensor, estuary), group in df.groupby(["sensor", "estuary_class"]):
        pos = group[group["binary"] == 1]
        neg = group[group["binary"] == 0]

        if len(pos) == 0 or len(neg) == 0:
            balanced_dfs.append(group)
            continue

        n = min(len(pos), len(neg))

        pos_sampled = pos.sample(n=n, replace=len(pos) < n)
        neg_sampled = neg.sample(n=n, replace=len(neg) < n)

        balanced = pd.concat([pos_sampled, neg_sampled])
        balanced_dfs.append(balanced)

    return pd.concat(balanced_dfs).sample(frac=1).reset_index(drop=True)
train_df = balance_per_estuary_sensor(
    df[df["split"] == "train"].reset_index(drop=True)
)

print("Train size:", len(train_df))
print("Val size:", len(val_df))

# ---- Compute class imbalance (AFTER split) ----
pos = (train_df["binary"] == 1).sum()
neg = (train_df["binary"] == 0).sum()

pos_weight = torch.tensor([neg / max(pos, 1)], dtype=torch.float32).to(device)

print(f"Pos: {pos}, Neg: {neg}, pos_weight: {pos_weight.item():.2f}")

# ===============================
# Split by sensor
# ===============================
train_dfs = {
    s: train_df[train_df["sensor"] == s].reset_index(drop=True)
    for s in train_df["sensor"].unique()
}

val_dfs = {
    s: val_df[val_df["sensor"] == s].reset_index(drop=True)
    for s in val_df["sensor"].unique()
}

# ===============================
# DataLoaders
# ===============================
train_loaders = {
    s: torch.utils.data.DataLoader(
        Dataset(df_s),
        batch_size=8,
        shuffle=True
    )
    for s, df_s in train_dfs.items()
    if len(df_s) > 0
}

val_loaders = {
    s: torch.utils.data.DataLoader(
        Dataset(df_s),
        batch_size=8,
        shuffle=False
    )
    for s, df_s in val_dfs.items()
    if len(df_s) > 0
}

# ===============================
# 5) Initialize Model
# ===============================
first_sensor = next(iter(train_loaders.keys()))
sample_loader = train_loaders[first_sensor]

sample = next(iter(sample_loader))

band_dict, _, H, W, sensor, _, _, _, _, _ = sample

band_dict = {k: v.to(device) for k, v in band_dict.items()}

sensor_name = sensor[0]

# ---- MATCH FORWARD LOGIC EXACTLY ----
if sensor_name == "s3":
    bb = backbone_3
    gsd = 300
elif sensor_name == "ls":
    bb = backbone
    gsd = 10
elif sensor_name in ["pl4", "pl8"]:
    bb = backbone_pl
    gsd = 3
else:
    bb = backbone
    gsd = 10

with torch.no_grad():
    bb_out = bb.model(
        band_dict,
        ground_cover=int(H[0] * gsd),
        metadata=None,
        return_channel_params=False
    )

    if isinstance(bb_out, dict):
        bb_out = next(v for v in bb_out.values() if isinstance(v, torch.Tensor))

    feat_dim = bb_out.mean(dim=1).shape[-1]
    
model = BinaryTaskThor(
    backbone, backbone_3, backbone_pl,
    feat_dim,
    num_sensors,
    num_estuaries
).to(device)

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=5e-4,
    momentum=0.9,
    weight_decay=1e-5,
    nesterov=True
)


# ===============================
# 6) Training Loop
# ===============================
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
import os

history = []
save_path = f"training_log_{trial_name}.csv"

print("Saving training log to:", os.path.abspath(save_path))

num_epochs = 200
patience = 40
best_auc = -np.inf
best_bal_acc = -np.inf
patience_counter = 0

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=num_epochs
)

for epoch in range(num_epochs):
    val_records = []
    
    print(f"\n=== Epoch {epoch+1} ===")

    # ---- TRAIN ----
    model.train()
    train_loss = 0
    steps = 0

    train_iters = {s: iter(loader) for s, loader in train_loaders.items()}
    total_steps = sum(len(loader) for loader in train_loaders.values())

    for step in range(total_steps):

        sensor_keys = list(train_loaders.keys())
        # weights = [len(train_dfs[s]) for s in sensor_keys]
        # sensor_choice = random.choices(sensor_keys, weights=weights)[0]
        sensor_choice = random.choice(sensor_keys)

        try:
            band_dict, targets, H, W, sensor, sensor_idx, estuary_idx, _, _, _ = next(train_iters[sensor_choice])
        except StopIteration:
            train_iters[sensor_choice] = iter(train_loaders[sensor_choice])
            band_dict, targets, H, W, sensor, sensor_idx, estuary_idx, _, _, _ = next(train_iters[sensor_choice])

        optimizer.zero_grad()

        band_dict = {k: v.to(device) for k, v in band_dict.items()}
        targets = {k: v.to(device) for k, v in targets.items()}

        sensor_idx = sensor_idx.to(device)
        estuary_idx = estuary_idx.to(device)

        preds = model(
            band_dict,
            sensor=sensor[0],
            H=H[0],
            W=W[0],
            sensor_idx=sensor_idx,
            estuary_idx=estuary_idx
        )

        loss = model.binary_loss(preds, targets)

        if loss is None:
            continue

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        steps += 1

    train_loss /= max(steps, 1)

    # ---- VALIDATE ----
    model.eval()
    val_loss = 0
    val_steps = 0

    y_true_bin, y_pred_bin = [], []

    with torch.no_grad():
        for sensor_name, loader in val_loaders.items():
            for band_dict, targets, H, W, sensor, sensor_idx, estuary_idx, id_dt, sensor_batch, estuary_class in loader:
        
                band_dict = {k: v.to(device) for k, v in band_dict.items()}
                targets = {k: v.to(device) for k, v in targets.items()}

                sensor_idx = sensor_idx.to(device)
                estuary_idx = estuary_idx.to(device)

                preds = model(
                    band_dict,
                    sensor=sensor[0],
                    H=H[0],
                    W=W[0],
                    sensor_idx=sensor_idx,
                    estuary_idx=estuary_idx
                )

                loss = model.binary_loss(preds, targets)

                if loss is not None:
                    val_loss += loss.item()
                    val_steps += 1
                
                probs = torch.sigmoid(preds["binary_logit"]).detach().cpu().numpy()
                true_vals = targets["binary"].cpu().numpy()
                
                for i in range(len(probs)):
                    if not np.isnan(true_vals[i]):
                        y_true_bin.append(true_vals[i])
                        y_pred_bin.append(probs[i])
                
                        val_records.append({
                            "epoch": epoch + 1,
                            "id_dt": id_dt[i],
                            "sensor": sensor_batch[i],
                            "estuary_class": estuary_class[i],
                            "y_true": int(true_vals[i]),
                            "y_pred_prob": float(probs[i]),
                        })
                                        
    val_loss /= max(val_steps, 1)

    # ---- METRICS ----
    y_true = np.array(y_true_bin).astype(int)
    y_pred_prob = np.array(y_pred_bin)

    auc = roc_auc_score(y_true, y_pred_prob) if len(set(y_true)) > 1 else np.nan

    threshold = 0.5
    y_pred_label = (y_pred_prob > threshold).astype(int)

    acc = accuracy_score(y_true, y_pred_label)
    bal_acc = balanced_accuracy_score(y_true, y_pred_label)
    f1 = f1_score(y_true, y_pred_label)

    print(f"Train Loss: {train_loss:.4f}")
    print(f"Val Loss: {val_loss:.4f}")
    print(f"AUC: {auc:.4f}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Balanced Acc: {bal_acc:.4f}")
    print(f"F1: {f1:.4f}")

    # ---- SAVE LOG ----
    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "auc": auc,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "f1": f1,
    })

    pd.DataFrame(history).to_csv(save_path, index=False)
    
    # ---- EARLY STOPPING (AUC + BAL ACC must BOTH improve) ----
    improved = False
    
    if (not np.isnan(auc)) and (auc > best_auc) and (bal_acc > best_bal_acc):
        best_auc = auc
        best_bal_acc = bal_acc
        patience_counter = 0
        improved = True
    
        # torch.save(model.state_dict(), f"best_model_{trial_name}.pt")
        print("✅ Saved new best model (AUC + BalAcc improved)")

        val_df_out = pd.DataFrame(val_records)
        val_df_out.to_csv(f"val_predictions_{trial_name}.csv", index=False)
        
    else:
        patience_counter += 1
        print(f"Patience: {patience_counter}/{patience}")
    
        if patience_counter >= patience:
            print("🛑 Early stopping triggered")
            break
        
    scheduler.step()