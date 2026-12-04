# Brain Tumor Segmentation (Minor Project)

Train one 3D model on a BraTS subset, save it, serve it with FastAPI, view results in Streamlit.

## Files
- `config.py`    : all settings (data path, epochs, patch size)
- `train.py`     : TRAIN THIS (run on a GPU, e.g. Kaggle)
- `predict.py`   : loads the saved model and segments a case
- `backend.py`   : FastAPI server
- `frontend.py`  : Streamlit app

## Step 1: Train on Kaggle (free GPU)
1. Go to kaggle.com -> Create -> New Notebook.
2. Right side: Settings -> Accelerator -> GPU T4 x2 (or P100). Turn Internet ON.
3. Add data: search "BraTS 2021" and add a dataset that has one folder per case,
   with files like `BraTS2021_00000_t1.nii.gz`, `_t1ce`, `_t2`, `_flair`, `_seg`.
   If the dataset is a .tar file, extract it first.
4. Upload `config.py` and `train.py` (Add Data -> Upload) or paste them into cells.
5. In the first cell run:  `!pip install monai nibabel tqdm`
6. In `config.py` set `DATA_DIR` to the dataset folder, for example
   `/kaggle/input/<dataset-name>/...`
   and set `MODEL_PATH = "/kaggle/working/segresnet_best.pth"`
7. Run:  `!python train.py`
8. When it finishes, download `segresnet_best.pth` from the Output tab.

## Step 2: Run the app on your computer
```
pip install -r requirements.txt
mkdir models
# put segresnet_best.pth inside the models folder
uvicorn backend:app --port 8000
streamlit run frontend.py      # in a second terminal
```
Upload the four scans of one BraTS case and click "Run segmentation".

## Notes
- `ConvertToMultiChannelBasedOnBratsClassesd` in train.py expects BraTS 2021 style labels (1, 2, 4).
  BraTS 2024 uses different label numbers, so use 2021 data or change the label conversion.
- Not for clinical use.
