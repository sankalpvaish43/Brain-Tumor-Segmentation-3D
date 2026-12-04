"""
Inference: load the saved model once, then segment a case.

Used by the backend. Can also be run alone for a quick test:
    python predict.py path/t1.nii.gz path/t1ce.nii.gz path/t2.nii.gz path/flair.nii.gz
"""

import sys

import nibabel as nib
import numpy as np
import torch

from monai.inferers import sliding_window_inference
from monai.networks.nets import SegResNet
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
)

import config

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Same preprocessing as validation in train.py, but WITHOUT Spacingd, so the
# output mask stays on the same voxel grid as the uploaded scan (after RAS reorientation).
PREPROCESS = Compose(
    [
        LoadImaged(keys="image"),
        EnsureChannelFirstd(keys="image"),
        Orientationd(keys="image", axcodes="RAS"),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        EnsureTyped(keys="image"),
    ]
)


def load_model():
    """Build the network and load the trained weights. Call this ONCE at startup."""
    model = SegResNet(
        blocks_down=[1, 2, 2, 4],
        blocks_up=[1, 1, 1],
        init_filters=16,
        in_channels=len(config.MODALITIES),
        out_channels=config.NUM_OUTPUT_CHANNELS,
        dropout_prob=0.2,
    )
    state = torch.load(config.MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model


def segment_case(model, modality_paths):
    """
    modality_paths: list of 4 file paths in config.MODALITIES order (t1, t1ce, t2, flair).

    Returns a dict with:
        "image"  : FLAIR volume (H, W, D) float array, for display
        "mask"   : integer label volume (H, W, D): 0 background, 1 edema, 2 necrotic/non-enhancing, 3 enhancing
        "volumes": dict of region name -> volume in cm^3
    """
    data = PREPROCESS({"image": modality_paths})
    image = data["image"].unsqueeze(0).to(DEVICE)  # shape (1, 4, H, W, D)

    with torch.no_grad():
        logits = sliding_window_inference(
            image, roi_size=config.PATCH_SIZE, sw_batch_size=1, predictor=model, overlap=0.5
        )
        probs = torch.sigmoid(logits)[0].cpu().numpy()  # (3, H, W, D)

    binary = probs > 0.5
    tc, wt, et = binary[0], binary[1], binary[2]

    # Build one display mask from the three overlapping regions.
    # Order of painting matters: later lines overwrite earlier ones.
    mask = np.zeros(wt.shape, dtype=np.uint8)
    mask[wt] = 1             # whole tumor (mostly edema) -> label 1
    mask[tc] = 2             # tumor core (necrotic/non-enhancing) -> label 2
    mask[et] = 3             # enhancing tumor -> label 3

    # Voxel size in mm^3 comes from the affine matrix of the original file.
    # We use the FLAIR file (last one) because it is only used to read the voxel size.
    affine = nib.load(modality_paths[-1]).affine
    voxel_size = np.abs(np.linalg.det(affine[:3, :3]))  # mm^3 per voxel
    mm3_to_cm3 = 1.0 / 1000.0

    volumes = {
        "Whole Tumor": float(wt.sum() * voxel_size * mm3_to_cm3),
        "Tumor Core": float(tc.sum() * voxel_size * mm3_to_cm3),
        "Enhancing Tumor": float(et.sum() * voxel_size * mm3_to_cm3),
    }

    flair = data["image"][-1].cpu().numpy()  # normalized FLAIR, good enough for display
    return {"image": flair, "mask": mask, "volumes": volumes}


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("Usage: python predict.py t1 t1ce t2 flair")
    loaded_model = load_model()
    result = segment_case(loaded_model, sys.argv[1:5])
    print("Volumes (cm3):", result["volumes"])
