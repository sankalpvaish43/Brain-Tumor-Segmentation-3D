"""
Streamlit frontend.

Run (backend must already be running):
    streamlit run frontend.py
"""

import base64
import io

import matplotlib.pyplot as plt
import numpy as np
import requests
import streamlit as st

BACKEND_URL = "http://localhost:8000"

# Colors for the overlay: 1 = edema, 2 = necrotic/non-enhancing core, 3 = enhancing tumor.
LABEL_COLORS = {1: (1.0, 1.0, 0.0), 2: (1.0, 0.0, 0.0), 3: (0.0, 0.6, 1.0)}
LABEL_NAMES = {1: "Edema (yellow)", 2: "Tumor core (red)", 3: "Enhancing (blue)"}


def b64_to_array(text):
    return np.load(io.BytesIO(base64.b64decode(text)))


def make_overlay(slice_image, slice_mask, alpha):
    """Return an RGB image: grayscale MRI with colored tumor regions on top."""
    low, high = np.percentile(slice_image, [1, 99])
    gray = np.clip((slice_image - low) / (high - low + 1e-8), 0, 1)
    rgb = np.stack([gray, gray, gray], axis=-1)

    for label, color in LABEL_COLORS.items():
        region = slice_mask == label
        for channel in range(3):
            rgb[..., channel][region] = (1 - alpha) * rgb[..., channel][region] + alpha * color[channel]
    return rgb


st.set_page_config(page_title="Brain Tumor Segmentation", layout="wide")
st.title("Brain Tumor Segmentation")
st.caption("Research / educational demo. Not for clinical use.")

# ---------- upload ----------
st.subheader("1. Upload the four MRI scans (.nii.gz)")
columns = st.columns(4)
t1 = columns[0].file_uploader("T1", type=["gz"], key="t1")
t1ce = columns[1].file_uploader("T1c", type=["gz"], key="t1ce")
t2 = columns[2].file_uploader("T2", type=["gz"], key="t2")
flair = columns[3].file_uploader("FLAIR", type=["gz"], key="flair")

if st.button("Run segmentation", disabled=not all([t1, t1ce, t2, flair])):
    with st.spinner("Running the model... this can take a minute on CPU."):
        files = {
            "t1": (t1.name, t1.getvalue()),
            "t1ce": (t1ce.name, t1ce.getvalue()),
            "t2": (t2.name, t2.getvalue()),
            "flair": (flair.name, flair.getvalue()),
        }
        try:
            response = requests.post(f"{BACKEND_URL}/predict", files=files, timeout=600)
        except requests.exceptions.ConnectionError:
            st.error("Cannot reach the backend. Start it with: uvicorn backend:app --port 8000")
            st.stop()

    if response.status_code != 200:
        st.error(f"Backend error: {response.json().get('detail', response.text)}")
        st.stop()

    data = response.json()
    # Keep results in session_state so the slider does not trigger a new prediction.
    st.session_state["image"] = b64_to_array(data["image_b64"]).astype(np.float32)
    st.session_state["mask"] = b64_to_array(data["mask_b64"])
    st.session_state["volumes"] = data["volumes_cm3"]

# ---------- results ----------
if "mask" in st.session_state:
    image = st.session_state["image"]
    mask = st.session_state["mask"]
    volumes = st.session_state["volumes"]

    st.subheader("2. Tumor volumes")
    volume_columns = st.columns(len(volumes))
    for column, (name, value) in zip(volume_columns, volumes.items()):
        column.metric(name, f"{value:.1f} cm³")

    st.subheader("3. Explore slices")
    control_columns = st.columns(3)
    view = control_columns[0].selectbox("View", ["Axial", "Coronal", "Sagittal"])
    alpha = control_columns[1].slider("Overlay strength", 0.0, 1.0, 0.5)

    axis = {"Sagittal": 0, "Coronal": 1, "Axial": 2}[view]
    number_of_slices = image.shape[axis]

    # Start on the slice that has the most tumor, so the user sees something right away.
    tumor_per_slice = (mask > 0).sum(axis=tuple(i for i in range(3) if i != axis))
    default_slice = int(np.argmax(tumor_per_slice)) if tumor_per_slice.max() > 0 else number_of_slices // 2
    slice_index = control_columns[2].slider("Slice", 0, number_of_slices - 1, default_slice)

    slice_image = np.take(image, slice_index, axis=axis)
    slice_mask = np.take(mask, slice_index, axis=axis)

    figure, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(np.rot90(slice_image), cmap="gray")
    axes[0].set_title("MRI (FLAIR)")
    axes[1].imshow(np.rot90(make_overlay(slice_image, slice_mask, alpha)))
    axes[1].set_title("Prediction overlay")
    for axis_plot in axes:
        axis_plot.axis("off")
    st.pyplot(figure)

    st.caption(" | ".join(LABEL_NAMES.values()))
