"""Shared settings used by training, inference, backend and frontend."""

# Where the BraTS cases live. Each case is a folder containing 4 modality files + 1 label file.
# Example layout (BraTS 2021 naming):
#   data/BraTS2021_00000/BraTS2021_00000_t1.nii.gz
#   data/BraTS2021_00000/BraTS2021_00000_t1ce.nii.gz
#   data/BraTS2021_00000/BraTS2021_00000_t2.nii.gz
#   data/BraTS2021_00000/BraTS2021_00000_flair.nii.gz
#   data/BraTS2021_00000/BraTS2021_00000_seg.nii.gz
DATA_DIR = "data"

# Order matters: the model sees the 4 modalities as 4 input channels in this order.
MODALITIES = ["t1", "t1ce", "t2", "flair"]

# Where the trained weights are saved / loaded from.
MODEL_PATH = "models/segresnet_best.pth"

# Training settings (small on purpose so it fits a free Kaggle T4 GPU).
NUM_CASES = 100          # use only a subset of BraTS
VAL_FRACTION = 0.2       # 20% of cases are used for validation
PATCH_SIZE = (96, 96, 96)  # 3D patch the model trains on
BATCH_SIZE = 1
MAX_EPOCHS = 40
LEARNING_RATE = 1e-4

# Output classes. We predict 3 BraTS regions as separate yes/no channels:
#   channel 0 = Tumor Core (TC), channel 1 = Whole Tumor (WT), channel 2 = Enhancing Tumor (ET)
NUM_OUTPUT_CHANNELS = 3
REGION_NAMES = ["Tumor Core", "Whole Tumor", "Enhancing Tumor"]
