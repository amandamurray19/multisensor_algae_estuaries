# ===============================
# OPTUNA WRAPPER
# ===============================
import optuna
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import rasterio
import os
from sklearn.metrics import roc_auc_score, mean_absolute_error
from sklearn.metrics import r2_score
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import thor_terratorch_ext  # noqa
from terratorch import BACKBONE_REGISTRY

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
# ===============================
# 2) Band Mapping
# ===============================

def make_band_tensor(img, band_idx, sensor, normalize=True):

    if normalize:
        means, stds = norm_stats[sensor]

        mean = means[band_idx]
        std = stds[band_idx] if stds[band_idx] != 0 else 1.0

        band = (img[band_idx] - mean) / std
    else:
        band = img[band_idx]

        if band.max() > 1:
            band = band / 100000.0
        
        band = np.nan_to_num(band, nan=0.0)

    band = np.nan_to_num(band, nan=0.0)

    return torch.from_numpy(band).float().unsqueeze(0)

def band_dict_ls(img, normalize):
    sensor = "ls"
    return {
        "S2:CoastAerosal": make_band_tensor(img, 0, sensor, normalize),
        "S2:Blue": make_band_tensor(img, 1, sensor, normalize),
        "S2:Green": make_band_tensor(img, 2, sensor, normalize),
        "S2:Red": make_band_tensor(img, 3, sensor, normalize),
        "S2:RE4": make_band_tensor(img, 4, sensor, normalize),
        "S2:SWIR1": make_band_tensor(img, 5, sensor, normalize),
        "S2:SWIR2": make_band_tensor(img, 6, sensor, normalize),
    }

def band_dict_pl4(img, normalize):
    sensor = "pl4"
    return {
        "S2:Blue": make_band_tensor(img, 0, sensor, normalize),
        "S2:Green": make_band_tensor(img, 1, sensor, normalize),
        "S2:Red": make_band_tensor(img, 2, sensor, normalize),
        "S2:RE4": make_band_tensor(img, 3, sensor, normalize),
    }

def band_dict_pl8(img, normalize):
    sensor = "pl8"
    return {
        "S2:CoastAerosal": make_band_tensor(img, 0, sensor, normalize),
        "S2:Blue": make_band_tensor(img, 1, sensor, normalize),
        "S2:Green": make_band_tensor(img, 3, sensor, normalize),
        "S2:Red": make_band_tensor(img, 5, sensor, normalize),
        "S2:RE1": make_band_tensor(img, 6, sensor, normalize),
        "S2:RE4": make_band_tensor(img, 7, sensor, normalize),
    }
    
def band_dict_s2(img, normalize):
    sensor = "s2"
    return {
        "S2:CoastAerosal": make_band_tensor(img, 0, sensor, normalize),
        "S2:Blue": make_band_tensor(img, 1, sensor, normalize),
        "S2:Green": make_band_tensor(img, 2, sensor, normalize),
        "S2:Red": make_band_tensor(img, 3, sensor, normalize),
        "S2:RE1": make_band_tensor(img, 4, sensor, normalize),
        "S2:RE2": make_band_tensor(img, 5, sensor, normalize),
        "S2:RE3": make_band_tensor(img, 6, sensor, normalize),
        "S2:NIR": make_band_tensor(img, 7, sensor, normalize),
        "S2:RE4": make_band_tensor(img, 8, sensor, normalize),
        "S2:WaterVapor": make_band_tensor(img, 9, sensor, normalize),
        "S2:SWIR1": make_band_tensor(img, 10, sensor, normalize),
        "S2:SWIR2": make_band_tensor(img, 11, sensor, normalize),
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
def band_dict_s3(img, normalize):
    sensor = "s3"
    return {
        "S3:Oa02_reflectance": make_band_tensor(img, 0, sensor, normalize),
        "S3:Oa03_reflectance": make_band_tensor(img, 1, sensor, normalize),
        "S3:Oa04_reflectance": make_band_tensor(img, 2, sensor, normalize),
        "S3:Oa06_reflectance": make_band_tensor(img, 3, sensor, normalize),
        "S3:Oa07_reflectance": make_band_tensor(img, 4, sensor, normalize),
        "S3:Oa08_reflectance": make_band_tensor(img, 5, sensor, normalize),
        "S3:Oa09_reflectance": make_band_tensor(img, 6, sensor, normalize),
        "S3:Oa10_reflectance": make_band_tensor(img, 7, sensor, normalize),
        "S3:Oa11_reflectance": make_band_tensor(img, 8, sensor, normalize),
        "S3:Oa12_reflectance": make_band_tensor(img, 9, sensor, normalize),
        "S3:Oa16_reflectance": make_band_tensor(img, 10, sensor, normalize),
        "S3:Oa17_reflectance": make_band_tensor(img, 11, sensor, normalize),
    }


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

def objective(trial):

    trial_name = f"trial_{trial.number}"

    # ===============================
    # HYPERPARAMETERS (Optuna)
    # ===============================
    patch_size_pls2 = trial.suggest_categorical("patch_size_pls2", [8, 16])
    unfreeze_bool = trial.suggest_categorical("unfreeze_bool", [True, False])
    sensor_embed_len = trial.suggest_categorical("sensor_embed_len", [2, 4, 8, 16])
    estuary_embed_len = trial.suggest_categorical("estuary_embed_len", [2, 4, 8, 16])
    batch_size_ = trial.suggest_categorical("batch_size", [4, 8])
    hidden = trial.suggest_categorical("hidden", [64, 128, 256])
    dropout = trial.suggest_categorical("dropout", [0.2, 0.3, 0.4, 0.5, 0.6])
    lr_main = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    momentum_ = trial.suggest_float("momentum", 0.85, 0.99)
    weight_decay_ = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    center_pixels = trial.suggest_categorical("center_pixels", [True, False])
    normalize = trial.suggest_categorical("normalize", [True, False])
    # ===============================
    # BUILD BACKBONES (UNCHANGED)
    # ===============================
    model_bands = [
        "COASTAL_AEROSOL","BLUE","GREEN","RED",
        "RED_EDGE_1","RED_EDGE_2","RED_EDGE_3",
        "NIR_BROAD","NIR_NARROW","WATER_VAPOR","SWIR_1","SWIR_2",
    ]

    backbone = BACKBONE_REGISTRY.build(
        "thor_v1_base",
        pretrained=True,
        model_bands=model_bands,
        input_params=dict(
            ground_covers=[2240],
            flexivit_patch_size_seqs=[patch_size_pls2],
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
    
    for p in backbone.parameters():
        p.requires_grad = False

    # ---- S3 backbone ----
    S3_bands = [
        "OA02_REFLECTANCE","OA03_REFLECTANCE","OA04_REFLECTANCE",
        "OA06_REFLECTANCE","OA07_REFLECTANCE","OA08_REFLECTANCE",
        "OA09_REFLECTANCE","OA10_REFLECTANCE","OA11_REFLECTANCE",
        "OA12_REFLECTANCE","OA16_REFLECTANCE","OA17_REFLECTANCE",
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

    for p in backbone_3.parameters():
        p.requires_grad = False

    # ---- PL backbone ----
    model_bands_pl = [
        "COASTAL_AEROSOL","BLUE","GREEN","RED","RED_EDGE_1","NIR_NARROW",
    ]

    backbone_pl = BACKBONE_REGISTRY.build(
        "thor_v1_base",
        pretrained=True,
        model_bands=model_bands_pl,
        input_params=dict(
            ground_covers=[672],
            flexivit_patch_size_seqs=[patch_size_pls2],
        ),
    ).to(device)

    backbone_pl.model.channels["S2:CoastAerosal"]["GSD"] = 3
    backbone_pl.model.channels["S2:Blue"]["GSD"] = 3
    backbone_pl.model.channels["S2:Green"]["GSD"] = 3
    backbone_pl.model.channels["S2:Red"]["GSD"] = 3
    backbone_pl.model.channels["S2:RE1"]["GSD"] = 3
    backbone_pl.model.channels["S2:RE4"]["GSD"] = 3
    
    for p in backbone_pl.parameters():
        p.requires_grad = False

    def unfreeze_embeddings(backbone):
        for name, p in backbone.named_parameters():
            if "patch_embed" in name or "band_embed" in name:
                p.requires_grad = True

    if unfreeze_bool:
        unfreeze_embeddings(backbone)
        unfreeze_embeddings(backbone_3)
        unfreeze_embeddings(backbone_pl)

    # ===============================
    # (KEEP ALL YOUR BAND_DICT + DATASET CODE EXACTLY HERE)
    # ===============================
    class Dataset(torch.utils.data.Dataset):
        def __init__(self, df, normalize):
            self.df = df.reset_index(drop=True)
            self.normalize = normalize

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
                band_dict = band_dict_ls(img, self.normalize)
            elif sensor == "pl4":
                band_dict = band_dict_pl4(img, self.normalize)
            elif sensor == "pl8":
                band_dict = band_dict_pl8(img, self.normalize)
            elif sensor == "s3":
                band_dict = band_dict_s3(img, self.normalize)
            else:
                band_dict = band_dict_s2(img, self.normalize)
    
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
                   torch.tensor(row["estuary_idx"], dtype=torch.long)

    # ===============================
    # TRAIN / VAL SPLIT (UNCHANGED)
    # ===============================
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df   = df[df["split"] == "val"].reset_index(drop=True)

    pos = (train_df["binary"] == 1).sum()
    neg = (train_df["binary"] == 0).sum()
    pos_weight = torch.tensor([neg / max(pos, 1)], dtype=torch.float32).to(device)

    train_dfs = {
        s: train_df[train_df["sensor"] == s].reset_index(drop=True)
        for s in train_df["sensor"].unique()
    }

    val_dfs = {
        s: val_df[val_df["sensor"] == s].reset_index(drop=True)
        for s in val_df["sensor"].unique()
    }

    train_loaders = {
        s: torch.utils.data.DataLoader(
            Dataset(df_s, normalize=normalize),
            batch_size=batch_size_,
            shuffle=True
        )
        for s, df_s in train_dfs.items()
        if len(df_s) > 0
    }

    val_loaders = {
        s: torch.utils.data.DataLoader(
            Dataset(df_s, normalize=normalize),
            batch_size=batch_size_,
            shuffle=False
        )
        for s, df_s in val_dfs.items()
        if len(df_s) > 0
    }
    
    class BinaryTaskThor(nn.Module):
    
        def __init__(self, backbone_s2, backbone_s3, backbone_pl, feat_dim,
                 num_sensors, num_estuaries, center_pixels,
                 sensor_embed_len, estuary_embed_len, hidden, dropout):
            super().__init__()
            self.center_pixels = center_pixels
            
            self.backbone_s2 = backbone_s2
            self.backbone_s3 = backbone_s3
            self.backbone_pl = backbone_pl
    
            # ---- Embeddings ----
            self.sensor_emb = nn.Embedding(num_sensors, sensor_embed_len)
            self.estuary_emb = nn.Embedding(num_estuaries, estuary_embed_len)
            
            total_feat_dim = feat_dim + sensor_embed_len + estuary_embed_len
    
            hidden = hidden
    
            self.binary_head = nn.Sequential(
                nn.Linear(total_feat_dim, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1),
            )
    
        def extract_feat(self, bb_out, H, W, patch_size=16):
        
            if isinstance(bb_out, dict):
                bb_out = next(v for v in bb_out.values() if isinstance(v, torch.Tensor))
        
            if bb_out.dim() == 2:
                return bb_out
        
            if not self.center_pixels:
                return bb_out.mean(dim=1)   # 🔥 full image pooling
    
            else:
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
    # MODEL INIT (UNCHANGED)
    # ===============================
    first_sensor = next(iter(train_loaders.keys()))
    sample_loader = train_loaders[first_sensor]
    sample = next(iter(sample_loader))

    band_dict, _, H, W, sensor, _, _ = sample
    band_dict = {k: v.to(device) for k, v in band_dict.items()}

    sensor_name = sensor[0]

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
        num_estuaries,
        center_pixels,
        sensor_embed_len, estuary_embed_len, hidden, dropout
    ).to(device)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr_main,
        momentum=momentum_,
        weight_decay=weight_decay_,
        nesterov=True
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=100
    )

    # ===============================
    # TRAIN LOOP (UNCHANGED + PRUNING)
    # ===============================
    num_epochs = 100
    best_metric = -np.inf
    
    patience = 15
    patience_counter = 0
    min_delta = 1e-4
    
    scaler = torch.cuda.amp.GradScaler()
    for epoch in range(num_epochs):

        model.train()

        train_iters = {s: iter(loader) for s, loader in train_loaders.items()}
        total_steps = sum(len(loader) for loader in train_loaders.values())

        for step in range(total_steps):

            sensor_keys = list(train_loaders.keys())
            weights = [len(train_dfs[s]) for s in sensor_keys]
            sensor_choice = random.choices(sensor_keys, weights=weights)[0]

            try:
                batch = next(train_iters[sensor_choice])
            except StopIteration:
                train_iters[sensor_choice] = iter(train_loaders[sensor_choice])
                batch = next(train_iters[sensor_choice])

            band_dict, targets, H, W, sensor, sensor_idx, estuary_idx = batch

            optimizer.zero_grad()

            band_dict = {k: v.to(device) for k, v in band_dict.items()}
            targets = {k: v.to(device) for k, v in targets.items()}
            sensor_idx = sensor_idx.to(device)
            estuary_idx = estuary_idx.to(device)
            
            with torch.cuda.amp.autocast():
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
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.empty_cache()
        # ===============================
        # VALIDATION (UNCHANGED)
        # ===============================
        model.eval()
        y_true_bin, y_pred_bin = [], []

        with torch.no_grad(), torch.cuda.amp.autocast():
            for sensor_name, loader in val_loaders.items():
                for batch in loader:

                    band_dict, targets, H, W, sensor, sensor_idx, estuary_idx = batch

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

                    true_vals = targets["binary"].cpu().numpy()
                    pred_vals = torch.sigmoid(preds["binary_logit"]).cpu().numpy()

                    for t, p in zip(true_vals, pred_vals):
                        if not np.isnan(t):
                            y_true_bin.append(t)
                            y_pred_bin.append(p)

        if len(y_true_bin) == 0:
            auc = 0.0
        else:
            y_true = np.array(y_true_bin).astype(int)
            y_pred = np.array(y_pred_bin)

            if len(set(y_true)) < 2:
                auc = 0.5
            else:
                auc = roc_auc_score(y_true, y_pred)

        print(
            f"[Trial {trial.number}] Epoch {epoch+1} | "
            f"AUC: {auc:.4f} | Best: {best_metric:.4f} | "
            f"Patience: {patience_counter}/{patience}"
        )
        # ---- Optuna reporting (with warmup) ----
        if epoch > 5:
            trial.report(auc, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
            
        # ---- patience logic ----
        if auc > best_metric + min_delta:
            best_metric = auc
            patience_counter = 0
        else:
            patience_counter += 1
    
        scheduler.step()
    
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
            
    return best_metric


# ===============================
# RUN STUDY + SAVE CSV
# ===============================
study = optuna.create_study(direction="maximize")

study.optimize(objective, n_trials=50)

# SAVE ALL TRIALS
df_trials = study.trials_dataframe()

df_trials["center_pixels"] = df_trials["params_center_pixels"]
df_trials["normalize"] = df_trials["params_normalize"]

df_trials.to_csv("optuna_trials_full.csv", index=False)

print("Saved → optuna_trials_full.csv")
print("Best params:", study.best_trial.params)
print("Best AUC:", study.best_value)