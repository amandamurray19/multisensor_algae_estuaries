# ===============================
# COMPLETE TRAINING CELL
# Backbone frozen + validation + metrics
# ===============================
trial_name = '3_regonly_bs1_accum8_frozen'
patch_size = 8
lr = 5e-5
batch_size = 1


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

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

print(torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
    x = torch.tensor([1.0], device="cuda")# ===============================
# COMPLETE TRAINING CELL
# Backbone frozen + validation + metrics
# ===============================
trial_name = '1_regonly_bs1_frozen'
patch_size = 8
lr = 5e-5
batch_size = 1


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

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

print(torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
    x = torch.tensor([1.0], device="cuda")
    print(x)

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
        flexivit_patch_size_seqs=[patch_size],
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
# 2) Band Mapping
# ===============================

def make_band_tensor(img, band_idx, sensor):
    means, stds = norm_stats[sensor]

    mean = means[band_idx]
    std = stds[band_idx] if stds[band_idx] != 0 else 1.0

    band = (img[band_idx] - mean) / std
    band = np.nan_to_num(band, nan=0.0)

    return torch.from_numpy(band).float().unsqueeze(0)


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
#         self.log_var_r3 = nn.Parameter(torch.tensor(0.0))


class SingleTaskThor(nn.Module):

    def __init__(self, backbone_s2, feat_dim):
        super().__init__()

        self.backbone_s2 = backbone_s2

        hidden = 256
        sensor_dim = 2  # small embedding (2–4 is fine)

        # ✅ sensor embedding (pl8 vs s2)
        self.sensor_embed = nn.Embedding(num_embeddings=2, embedding_dim=sensor_dim)

        # ✅ head now takes extra sensor features
        self.reg_head = nn.Sequential(
            nn.Linear(feat_dim + sensor_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    def extract_feat(self, bb_out, H, W, patch_size=8):

        if isinstance(bb_out, dict):
            bb_out = next(v for v in bb_out.values() if isinstance(v, torch.Tensor))

        if bb_out.dim() == 2:
            return bb_out

        B, N, D = bb_out.shape

        h_patches = H // patch_size
        w_patches = W // patch_size
        spatial = h_patches * w_patches

        if spatial == 0 or N < spatial or N % spatial != 0:
            return bb_out.mean(dim=1)

        num_groups = N // spatial

        try:
            groups = bb_out.view(B, num_groups, spatial, D)
        except Exception:
            return bb_out.mean(dim=1)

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

        center_idx = [max(0, min(spatial - 1, idx)) for idx in center_idx]

        selected = groups[:, :, center_idx, :]
        per_group = selected.mean(dim=2)
        feat = per_group.mean(dim=1)

        return feat

    def forward(self, band_dict, sensor, H, W):
    
        H = int(H[0]) if isinstance(H, torch.Tensor) else int(H)
        W = int(W[0]) if isinstance(W, torch.Tensor) else int(W)
    
        bb = self.backbone_s2
        gsd = 10
        ground_cover = int(H * gsd)
    
        with torch.no_grad():
            bb_out = bb.model(
                band_dict,
                ground_cover=ground_cover,
                metadata=None,
                return_channel_params=False
            )
    
        feat = self.extract_feat(bb_out, H, W)  # (B, D)
    
        # ✅ FIX: per-sample sensor handling
        # sensor is a list like ["pl8", "s2", "pl8", ...]
        sensor_ids = [
            0 if s == "pl8" else 1
            for s in sensor
        ]
    
        sensor_ids = torch.tensor(sensor_ids, device=feat.device)  # (B,)
    
        # (B, sensor_dim)
        sensor_feat = self.sensor_embed(sensor_ids)
    
        # concat
        feat = torch.cat([feat, sensor_feat], dim=-1)
    
        return self.reg_head(feat).squeeze(-1)

    def loss(self, preds, targets):
        mask = ~torch.isnan(targets)

        if mask.sum() == 0:
            return torch.tensor(0.0, device=preds.device)

        return F.smooth_l1_loss(preds[mask], targets[mask], beta=0.75)

# ===============================
# 4) Dataset and Norm Stats
# ===============================
BASE_PATH = "/work/alm75/algae_fm/model_img"

df = pd.read_csv('/hpc/home/alm75/ondemand/algae_fm2/modeling/model_data_withsplit_0317_withcc.csv')
df = df[df['cell_count'].notna()]
df = df[df['sensor'] == 'pl8']
df = df[df['clear_pct']>95]

target_cols = ["cell_count_log_fin"]

df = df[df["sensor"].isin(["pl8","s2"])]

df = df[df[target_cols].notna().any(axis=1)].reset_index(drop=True)

stats_df = pd.read_csv("../sensor_band_stats_train_0317.csv")

norm_stats = {}
for sensor in stats_df["sensor"].unique():
    sensor_df = stats_df[stats_df["sensor"] == sensor].sort_values("band")
    norm_stats[sensor] = (
        sensor_df["mean"].values,
        sensor_df["std"].values,
    )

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

        if sensor == "pl8":
            band_dict = band_dict_pl8(img)
        else:  # sensor == "s2"
            band_dict = band_dict_s2(img)

        H, W = img.shape[1], img.shape[2]

        if pd.isna(row["cell_count_log_fin"]):
            target = torch.tensor(float("nan"), dtype=torch.float32)
        else:
            target = torch.tensor(float(row["cell_count_log_fin"]), dtype=torch.float32)

        return band_dict, target, H, W, sensor
        
# Train / Validation Split
# -------------------------------

train_df = df[df["split"] == "train"].reset_index(drop=True)
val_df = df[df["split"] == "val"].reset_index(drop=True)

print("Train size:", len(train_df))
print("Val size:", len(val_df))

train_loader = torch.utils.data.DataLoader(
    Dataset(train_df),
    batch_size=batch_size,
    shuffle=True)

val_loader = torch.utils.data.DataLoader(
    Dataset(val_df),
    batch_size=batch_size,
    shuffle=False)

# ===============================
# 5) Initialize Model
# ===============================
sample = next(iter(train_loader))
band_dict, _, H, W, sensor = sample

band_dict = {k: v.to(device) for k, v in band_dict.items()}

with torch.no_grad():
    bb_out = backbone.model(
        band_dict,
        ground_cover=int(H[0] * 10),
        metadata=None,
        return_channel_params=False
    )
    if isinstance(bb_out, dict):
        bb_out = next(v for v in bb_out.values() if isinstance(v, torch.Tensor))

    feat_dim = bb_out.mean(dim=1).shape[-1]

# ✅ use your new single-task model
model = SingleTaskThor(backbone, feat_dim).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=lr)


# ===============================
# 6) Training Loop
# ===============================
history = []
save_path = f"training_log_{trial_name}.csv"

num_epochs = 150

for epoch in range(num_epochs):

    # ---- TRAIN ----
    model.train()
    train_loss = 0
    steps = 0

    for band_dict, targets, H, W, sensor in train_loader:

        optimizer.zero_grad()

        band_dict = {k: v.to(device) for k, v in band_dict.items()}
        targets = targets.to(device)

        preds = model(
            band_dict,
            sensor=sensor,   # ✅ full list
            H=H,
            W=W
        )

        loss = model.loss(preds, targets)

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

    y_true, y_pred = [], []

    with torch.no_grad():

        for band_dict, targets, H, W, sensor in val_loader:

            band_dict = {k: v.to(device) for k, v in band_dict.items()}
            targets = targets.to(device)

            preds = model(
                band_dict,
                sensor=sensor,   # ✅ full list
                H=H,
                W=W
            )

            loss = model.loss(preds, targets)

            if loss is not None:
                val_loss += loss.item()
                val_steps += 1

            # collect metrics
            t = targets.cpu().numpy()
            p = preds.cpu().numpy()

            for ti, pi in zip(t, p):
                if not np.isnan(ti):
                    y_true.append(ti)
                    y_pred.append(pi)

    val_loss /= max(val_steps, 1)

    # ---- METRICS ----
    mae = mean_absolute_error(y_true, y_pred) if len(y_true) > 0 else np.nan
    r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else np.nan

    print(f"\nEpoch {epoch+1}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Val Loss: {val_loss:.4f}")
    print(f"MAE: {mae:.4f} | R2: {r2:.4f}")

    epoch_log = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "mae": mae,
        "r2": r2,
    }

    history.append(epoch_log)

    pd.DataFrame(history).to_csv(save_path, index=False)
    print(x)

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
        flexivit_patch_size_seqs=[patch_size],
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
# 2) Band Mapping
# ===============================

def make_band_tensor(img, band_idx, sensor):
    means, stds = norm_stats[sensor]

    mean = means[band_idx]
    std = stds[band_idx] if stds[band_idx] != 0 else 1.0

    band = (img[band_idx] - mean) / std
    band = np.nan_to_num(band, nan=0.0)

    return torch.from_numpy(band).float().unsqueeze(0)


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
#         self.log_var_r3 = nn.Parameter(torch.tensor(0.0))


class SingleTaskThor(nn.Module):

    def __init__(self, backbone_s2, feat_dim):
        super().__init__()

        self.backbone_s2 = backbone_s2

        hidden = 256
        sensor_dim = 4  # small embedding (2–4 is fine)

        # ✅ sensor embedding (pl8 vs s2)
        self.sensor_embed = nn.Embedding(num_embeddings=2, embedding_dim=sensor_dim)

        # ✅ head now takes extra sensor features
        self.reg_head = nn.Sequential(
            nn.Linear(feat_dim + sensor_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    def extract_feat(self, bb_out, H, W, patch_size=8):

        if isinstance(bb_out, dict):
            bb_out = next(v for v in bb_out.values() if isinstance(v, torch.Tensor))

        if bb_out.dim() == 2:
            return bb_out

        B, N, D = bb_out.shape

        h_patches = H // patch_size
        w_patches = W // patch_size
        spatial = h_patches * w_patches

        if spatial == 0 or N < spatial or N % spatial != 0:
            return bb_out.mean(dim=1)

        num_groups = N // spatial

        try:
            groups = bb_out.view(B, num_groups, spatial, D)
        except Exception:
            return bb_out.mean(dim=1)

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

        center_idx = [max(0, min(spatial - 1, idx)) for idx in center_idx]

        selected = groups[:, :, center_idx, :]
        per_group = selected.mean(dim=2)
        feat = per_group.mean(dim=1)

        return feat

    def forward(self, band_dict, sensor, H, W):
    
        H = int(H[0]) if isinstance(H, torch.Tensor) else int(H)
        W = int(W[0]) if isinstance(W, torch.Tensor) else int(W)
    
        bb = self.backbone_s2
        gsd = 10
        ground_cover = int(H * gsd)
    
        with torch.no_grad():
            bb_out = bb.model(
                band_dict,
                ground_cover=ground_cover,
                metadata=None,
                return_channel_params=False
            )
    
        feat = self.extract_feat(bb_out, H, W)  # (B, D)
    
        # ✅ FIX: per-sample sensor handling
        # sensor is a list like ["pl8", "s2", "pl8", ...]
        sensor_ids = [
            0 if s == "pl8" else 1
            for s in sensor
        ]
    
        sensor_ids = torch.tensor(sensor_ids, device=feat.device)  # (B,)
    
        # (B, sensor_dim)
        sensor_feat = self.sensor_embed(sensor_ids)
    
        # concat
        feat = torch.cat([feat, sensor_feat], dim=-1)
    
        return self.reg_head(feat).squeeze(-1)

    def loss(self, preds, targets):
        mask = ~torch.isnan(targets)

        if mask.sum() == 0:
            return torch.tensor(0.0, device=preds.device)

        return F.smooth_l1_loss(preds[mask], targets[mask], beta=0.75)

# ===============================
# 4) Dataset and Norm Stats
# ===============================
BASE_PATH = "/work/alm75/algae_fm/model_img"

df = pd.read_csv("../model_data_withsplit_0317.csv", index_col=0)

target_cols = ["cell_count_log_fin"]

df = df[df["sensor"].isin(["pl8","s2"])]

df = df[df[target_cols].notna().any(axis=1)].reset_index(drop=True)

stats_df = pd.read_csv("../sensor_band_stats_train_0317.csv")

norm_stats = {}
for sensor in stats_df["sensor"].unique():
    sensor_df = stats_df[stats_df["sensor"] == sensor].sort_values("band")
    norm_stats[sensor] = (
        sensor_df["mean"].values,
        sensor_df["std"].values,
    )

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

        if sensor == "pl8":
            band_dict = band_dict_pl8(img)
        else:  # sensor == "s2"
            band_dict = band_dict_s2(img)

        H, W = img.shape[1], img.shape[2]

        if pd.isna(row["cell_count_log_fin"]):
            target = torch.tensor(float("nan"), dtype=torch.float32)
        else:
            target = torch.tensor(float(row["cell_count_log_fin"]), dtype=torch.float32)

        return band_dict, target, H, W, sensor
        
# Train / Validation Split
# -------------------------------

train_df = df[df["split"] == "train"].reset_index(drop=True)
val_df = df[df["split"] == "val"].reset_index(drop=True)

print("Train size:", len(train_df))
print("Val size:", len(val_df))

train_loader = torch.utils.data.DataLoader(
    Dataset(train_df),
    batch_size=batch_size,
    shuffle=True)

val_loader = torch.utils.data.DataLoader(
    Dataset(val_df),
    batch_size=batch_size,
    shuffle=False)

# ===============================
# 5) Initialize Model
# ===============================
sample = next(iter(train_loader))
band_dict, _, H, W, sensor = sample

band_dict = {k: v.to(device) for k, v in band_dict.items()}

with torch.no_grad():
    bb_out = backbone.model(
        band_dict,
        ground_cover=int(H[0] * 10),
        metadata=None,
        return_channel_params=False
    )
    if isinstance(bb_out, dict):
        bb_out = next(v for v in bb_out.values() if isinstance(v, torch.Tensor))

    feat_dim = bb_out.mean(dim=1).shape[-1]

# ✅ use your new single-task model
model = SingleTaskThor(backbone, feat_dim).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=lr)


# ===============================
# 6) Training Loop
# ===============================
history = []
save_path = f"training_log_{trial_name}.csv"

num_epochs = 150

accum_steps = 8  # simulate batch size 8

for epoch in range(num_epochs):

    # ---- TRAIN ----
    model.train()
    train_loss = 0
    steps = 0

    optimizer.zero_grad()

    for step, (band_dict, targets, H, W, sensor) in enumerate(train_loader):

        band_dict = {k: v.to(device) for k, v in band_dict.items()}
        targets = targets.to(device)

        preds = model(
            band_dict,
            sensor=sensor,
            H=H,
            W=W
        )

        loss = model.loss(preds, targets)

        if loss is None:
            continue

        # ✅ normalize for accumulation
        loss = loss / accum_steps
        loss.backward()

        # ✅ step every accum_steps
        if (step + 1) % accum_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

        # keep logging in original scale
        train_loss += loss.item() * accum_steps
        steps += 1

    # ✅ handle leftover gradients
    if (step + 1) % accum_steps != 0:
        optimizer.step()
        optimizer.zero_grad()

    train_loss /= max(steps, 1)

    # ---- VALIDATE ----
    model.eval()
    val_loss = 0
    val_steps = 0

    y_true, y_pred = [], []

    with torch.no_grad():

        for band_dict, targets, H, W, sensor in val_loader:

            band_dict = {k: v.to(device) for k, v in band_dict.items()}
            targets = targets.to(device)

            preds = model(
                band_dict,
                sensor=sensor,
                H=H,
                W=W
            )

            loss = model.loss(preds, targets)

            if loss is not None:
                val_loss += loss.item()
                val_steps += 1

            # collect metrics
            t = targets.cpu().numpy()
            p = preds.cpu().numpy()

            for ti, pi in zip(t, p):
                if not np.isnan(ti):
                    y_true.append(ti)
                    y_pred.append(pi)

    val_loss /= max(val_steps, 1)

    # ---- METRICS ----
    mae = mean_absolute_error(y_true, y_pred) if len(y_true) > 0 else np.nan
    r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else np.nan

    print(f"\nEpoch {epoch+1}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Val Loss: {val_loss:.4f}")
    print(f"MAE: {mae:.4f} | R2: {r2:.4f}")

    epoch_log = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "mae": mae,
        "r2": r2,
    }

    history.append(epoch_log)

    pd.DataFrame(history).to_csv(save_path, index=False)