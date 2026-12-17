# ===============================
# COMPLETE TRAINING CELL
# Backbone frozen + validation + metrics
# ===============================
trial_name = 'baseline_with_s3_3backbones_SGD_overweightcc'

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

class BinaryThor(nn.Module):

    def __init__(self, backbone_s2, backbone_s3, backbone_pl, feat_dim):
        super().__init__()

        self.backbone_s2 = backbone_s2
        self.backbone_s3 = backbone_s3
        self.backbone_pl = backbone_pl

        hidden = 256

        self.binary_head = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    def extract_feat(self, bb_out, H, W, patch_size=16):

        if isinstance(bb_out, dict):
            bb_out = next(v for v in bb_out.values() if isinstance(v, torch.Tensor))

        if bb_out.dim() == 2:
            return bb_out

        return bb_out.mean(dim=1)

    def forward(self, band_dict, sensor, H, W):

        sensor = str(sensor)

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

        return self.binary_head(feat).squeeze(-1)

    def loss(self, logits, targets, weights=None):
        mask = ~torch.isnan(targets)
        if mask.sum() == 0:
            return None
    
        loss = F.binary_cross_entropy_with_logits(
            logits[mask],
            targets[mask],
            reduction='none',
            pos_weight=pos_weight
        )
    
        if weights is not None:
            loss = loss * weights[mask]
    
        return loss.mean()

# ===============================
# 4) Dataset and Norm Stats
# ===============================
BASE_PATH = "/work/alm75/algae_fm/model_img"

df = pd.read_csv("../model_data_withsplit_0317.csv", index_col=0)

target_cols = ["binary", "cell_count_log_fin", "microcystin_log_fin", "chl_a_log_fin"]


df = df[df[target_cols].notna().any(axis=1)].reset_index(drop=True)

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

        def safe(x):
            if pd.isna(x):
                return torch.tensor(float("nan"))
            return torch.tensor(float(x))

        targets = {
            "binary": safe(row["binary"])
        }
        weight = 1.0 if row["priority"] == 1 else 0.5
        
        return band_dict, targets, H, W, sensor, torch.tensor(weight, dtype=torch.float32)
        
# Train / Validation Split
# -------------------------------

train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "val"]

print("Train size:", len(train_df))
print("Val size:", len(val_df))
pos = (train_df["binary"] == 1).sum()
neg = (train_df["binary"] == 0).sum()

pos_weight = torch.tensor([neg / max(pos, 1)]).to(device)

print(f"Pos: {pos}, Neg: {neg}, pos_weight: {pos_weight.item():.2f}")

import random

# Split train by sensor
train_dfs = {
    s: train_df[train_df["sensor"] == s].reset_index(drop=True)
    for s in train_df["sensor"].unique()
}

val_dfs = {
    s: val_df[val_df["sensor"] == s].reset_index(drop=True)
    for s in val_df["sensor"].unique()
}

# Split each sensor train set by whether cell count is available
train_dfs_split = {}

for s, df_s in train_dfs.items():
    has_cell = df_s[df_s["cell_count_log_fin"].notna()].reset_index(drop=True)
    no_cell = df_s[df_s["cell_count_log_fin"].isna()].reset_index(drop=True)

    train_dfs_split[s] = {
        "has_cell": has_cell,
        "no_cell": no_cell,
    }

# Create nested loaders per sensor / subset
train_loaders = {}

for s, splits in train_dfs_split.items():
    train_loaders[s] = {}

    if len(splits["has_cell"]) > 0:
        train_loaders[s]["has_cell"] = torch.utils.data.DataLoader(
            Dataset(splits["has_cell"]),
            batch_size=8,
            shuffle=True
        )

    if len(splits["no_cell"]) > 0:
        train_loaders[s]["no_cell"] = torch.utils.data.DataLoader(
            Dataset(splits["no_cell"]),
            batch_size=8,
            shuffle=True
        )

val_loaders = {
    s: torch.utils.data.DataLoader(
        Dataset(df_s),
        batch_size=8,
        shuffle=False
    )
    for s, df_s in val_dfs.items()
}
# ===============================
# 5) Initialize Model
# ===============================
first_sensor = next(iter(train_loaders.keys()))
first_subset = next(iter(train_loaders[first_sensor].keys()))
sample_loader = train_loaders[first_sensor][first_subset]

sample = next(iter(sample_loader))

band_dict, _, H, W, sensor, __ = sample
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
    
model = BinaryThor(backbone, backbone_3, backbone_pl, feat_dim).to(device)
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=1e-2,
    momentum=0.9,
    weight_decay=1e-4,
    nesterov=True
)


# ===============================
# 6) Training Loop
# ===============================
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

history = []
save_path = f"training_log_{trial_name}.csv"

num_epochs = 150
patience = 20
best_f1 = -np.inf
patience_counter = 0

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=num_epochs
)

for epoch in range(num_epochs):

    print(f"\n=== Epoch {epoch+1} ===")

    # ---- TRAIN ----
    model.train()
    train_loss = 0
    steps = 0

    train_iters = {
        s: {subset: iter(loader) for subset, loader in train_loaders[s].items()}
        for s in train_loaders
    }

    total_steps = sum(
        len(loader)
        for sensor_dict in train_loaders.values()
        for loader in sensor_dict.values()
    )

    for step in range(total_steps):

        sensor_keys = list(train_loaders.keys())
        weights = [len(train_dfs[s]) for s in sensor_keys]
        sensor_choice = random.choices(sensor_keys, weights=weights)[0]

        available_subsets = list(train_loaders[sensor_choice].keys())

        if "has_cell" in available_subsets and "no_cell" in available_subsets:
            subset_choice = random.choices(["has_cell", "no_cell"], weights=[0.5, 0.5])[0]
        else:
            subset_choice = available_subsets[0]

        try:
            band_dict, targets, H, W, sensor, sample_weights = next(
                train_iters[sensor_choice][subset_choice]
            )
        except StopIteration:
            train_iters[sensor_choice][subset_choice] = iter(
                train_loaders[sensor_choice][subset_choice]
            )
            band_dict, targets, H, W, sensor, sample_weights = next(
                train_iters[sensor_choice][subset_choice]
            )

        optimizer.zero_grad()

        band_dict = {k: v.to(device) for k, v in band_dict.items()}
        targets = {k: v.to(device) for k, v in targets.items()}
        sample_weights = sample_weights.to(device)

        logits = model(
            band_dict,
            sensor=sensor[0],
            H=H[0],
            W=W[0]
        )

        mask = ~torch.isnan(targets["binary"])
        if mask.sum() == 0:
            continue

        logits_m = logits[mask]
        targets_m = targets["binary"][mask]
        weights_m = sample_weights[mask].view(-1)

        loss = F.binary_cross_entropy_with_logits(
            logits_m,
            targets_m,
            reduction='none',
            pos_weight=pos_weight
        )

        loss = (loss * weights_m).mean()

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
            for band_dict, targets, H, W, sensor in loader:

                band_dict = {k: v.to(device) for k, v in band_dict.items()}
                targets = {k: v.to(device) for k, v in targets.items()}

                logits = model(
                    band_dict,
                    sensor=sensor[0],
                    H=H[0],
                    W=W[0]
                )

                mask = ~torch.isnan(targets["binary"])

                if mask.sum() > 0:
                    val_loss += F.binary_cross_entropy_with_logits(
                        logits[mask],
                        targets["binary"][mask]
                    ).item()
                    val_steps += 1

                true_vals = targets["binary"].cpu().numpy()
                pred_vals = torch.sigmoid(logits).detach().cpu().numpy()

                for t, p in zip(true_vals, pred_vals):
                    if not np.isnan(t):
                        y_true_bin.append(t)
                        y_pred_bin.append(p)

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

    # ---- EARLY STOPPING ----
    if f1 > best_f1:
        best_f1 = f1
        patience_counter = 0

        torch.save(model.state_dict(), f"best_model_{trial_name}.pt")
        print("✅ Saved new best model")

    else:
        patience_counter += 1
        print(f"Patience: {patience_counter}/{patience}")

        if patience_counter >= patience:
            print("🛑 Early stopping triggered")
            break

    # ---- LOGGING ----
    epoch_log = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "auc": auc,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "f1": f1,
    }

    history.append(epoch_log)
    pd.DataFrame(history).to_csv(save_path, index=False)

    scheduler.step()

print(f"\n✅ Training complete. Best F1: {best_f1:.4f}")