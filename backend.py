"""
FastAPI backend.

Run:
    uvicorn backend:app --reload --port 8000

Endpoints:
    GET  /health    -> {"status": "ok"}
    POST /predict   -> upload 4 NIfTI files, get volumes + the mask file back as base64
"""

import base64
import io
import os
import shutil
import tempfile

import nibabel as nib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

import config
import predict

app = FastAPI(title="Brain Tumor Segmentation API")

# Load the model ONCE when the server starts, not on every request.
# (Loading takes seconds; predicting reuses the same loaded model.)
model = None


@app.on_event("startup")
def startup():
    global model
    if not os.path.exists(config.MODEL_PATH):
        print(f"WARNING: model file not found at {config.MODEL_PATH}. /predict will fail until you add it.")
        return
    model = predict.load_model()
    print("Model loaded on", predict.DEVICE)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
async def predict_case(
    t1: UploadFile = File(...),
    t1ce: UploadFile = File(...),
    t2: UploadFile = File(...),
    flair: UploadFile = File(...),
):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Train first and place the .pth file.")

    uploads = {"t1": t1, "t1ce": t1ce, "t2": t2, "flair": flair}
    temp_dir = tempfile.mkdtemp()
    try:
        # Save each upload to disk, because MONAI/nibabel read from file paths.
        paths = []
        for name in config.MODALITIES:
            file_path = os.path.join(temp_dir, f"{name}.nii.gz")
            with open(file_path, "wb") as out:
                shutil.copyfileobj(uploads[name].file, out)
            paths.append(file_path)

        try:
            result = predict.segment_case(model, paths)
        except Exception as error:
            raise HTTPException(status_code=400, detail=f"Could not process the scans: {error}")

        # Pack image + mask as .npy bytes -> base64 so they travel inside JSON.
        return {
            "volumes_cm3": result["volumes"],
            "image_b64": _array_to_b64(result["image"].astype(np.float16)),
            "mask_b64": _array_to_b64(result["mask"]),
            "shape": list(result["mask"].shape),
        }
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _array_to_b64(array):
    buffer = io.BytesIO()
    np.save(buffer, array)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
