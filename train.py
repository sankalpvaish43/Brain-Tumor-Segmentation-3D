"""
Train a 3D SegResNet on a small BraTS subset and save the best weights.

Run (on Kaggle / any GPU machine):
    python train.py

Big idea:
    1. Load MRI volumes (4 channels) and the tumor label.
    2. Convert the label into 3 overlapping regions (TC, WT, ET).
    3. Train on random 96^3 patches (a full brain is too big for GPU memory).
    4. After each epoch, test on full volumes with sliding-window inference.
    5. Save the weights whenever validation Dice improves.
"""

import os
import glob

import torch
from tqdm import tqdm


from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from monai.networks.nets import SegResNet
from monai.transforms import (
    Activations,
    AsDiscrete,
    Compose,
    ConvertToMultiChannelBasedOnBratsClassesd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    Spacingd,
    EnsureChannelFirstd,
)

import config


def find_cases():
    """Return a list of dicts: {"image": [4 files], "label": file} - one per case."""
    case_folders = sorted(glob.glob(os.path.join(config.DATA_DIR, "*")))
    cases = []
    for folder in case_folders:
        if not os.path.isdir(folder):
            continue
        case_id = os.path.basename(folder)

        image_files = []
        for modality in config.MODALITIES:
            path = os.path.join(folder, f"{case_id}_{modality}.nii.gz")
            image_files.append(path)
        label_file = os.path.join(folder, f"{case_id}_seg.nii.gz")

        # Skip a case if any file is missing.
        if all(os.path.exists(p) for p in image_files + [label_file]):
            cases.append({"image": image_files, "label": label_file})

    return cases[: config.NUM_CASES]


def get_transforms():
    """Preprocessing + augmentation. Validation has no random augmentation."""
    train_transforms = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys="image"),  # image list becomes 4 channels
            ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),  # label -> TC, WT, ET
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(
                keys=["image", "label"],
                pixdim=(1.0, 1.0, 1.0),
                mode=("bilinear", "nearest"),
            ),
            NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=config.PATCH_SIZE,
                pos=1,
                neg=1,
                num_samples=2,
            ),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
            RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
            EnsureTyped(keys=["image", "label"]),
        ]
    )

    val_transforms = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys="image"),
            ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(
                keys=["image", "label"],
                pixdim=(1.0, 1.0, 1.0),
                mode=("bilinear", "nearest"),
            ),
            NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
            EnsureTyped(keys=["image", "label"]),
        ]
    )
    return train_transforms, val_transforms


def build_model(device):
    """SegResNet: a residual 3D U-Net style network from MONAI (about 4.7M params)."""
    model = SegResNet(
        blocks_down=[1, 2, 2, 4],
        blocks_up=[1, 1, 1],
        init_filters=16,
        in_channels=len(config.MODALITIES),
        out_channels=config.NUM_OUTPUT_CHANNELS,
        dropout_prob=0.2,
    )
    return model.to(device)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    cases = find_cases()
    if len(cases) == 0:
        raise SystemExit(f"No cases found in '{config.DATA_DIR}'. Check config.DATA_DIR.")
    print("Cases found:", len(cases))

    # Split into train / validation.
    split = int(len(cases) * (1 - config.VAL_FRACTION))
    train_cases = cases[:split]
    val_cases = cases[split:]
    print(f"Train: {len(train_cases)}  Val: {len(val_cases)}")

    train_transforms, val_transforms = get_transforms()

    # cache_rate < 1.0 keeps RAM usage manageable on Kaggle.
    train_ds = CacheDataset(train_cases, transform=train_transforms, cache_rate=0.3, num_workers=2)
    val_ds = CacheDataset(val_cases, transform=val_transforms, cache_rate=0.3, num_workers=2)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)

    model = build_model(device)
    loss_function = DiceLoss(smooth_nr=0, smooth_dr=1e-5, squared_pred=True, sigmoid=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.MAX_EPOCHS)

    dice_metric = DiceMetric(include_background=True, reduction="mean_batch")
    post_pred = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])

    os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)
    best_dice = -1.0

    for epoch in range(config.MAX_EPOCHS):
        # ---------- training ----------
        model.train()
        epoch_loss = 0.0
        steps = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.MAX_EPOCHS}"):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            steps += 1
        scheduler.step()
        print(f"  train loss: {epoch_loss / max(steps, 1):.4f}")


        # ---------- validation ----------

        model.eval()
        with torch.no_grad():
            for val_batch in val_loader:
                val_images = val_batch["image"].to(device)
                val_labels = val_batch["label"].to(device)

                # Full volume does not fit in GPU memory, so predict it patch by patch.
                val_outputs = sliding_window_inference(
                    val_images, roi_size=config.PATCH_SIZE, sw_batch_size=1, predictor=model, overlap=0.5
                )
                val_outputs = [post_pred(x) for x in decollate_batch(val_outputs)]
                dice_metric(y_pred=val_outputs, y=val_labels)

            per_region_dice = dice_metric.aggregate()  # one Dice per region
            dice_metric.reset()

        mean_dice = per_region_dice.mean().item()
        print(
            "  val dice -> "
            f"TC {per_region_dice[0]:.3f} | WT {per_region_dice[1]:.3f} | ET {per_region_dice[2]:.3f} "
            f"| mean {mean_dice:.3f}"
        )

        # Save only when it improves, so the file on disk is always the best model.
        if mean_dice > best_dice:
            best_dice = mean_dice
            torch.save(model.state_dict(), config.MODEL_PATH)
            print(f"  saved new best model (mean dice {best_dice:.3f})")

    print("Done. Best validation mean Dice:", round(best_dice, 4))

    


if __name__ == "__main__":
    main()
