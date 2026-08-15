import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image
import os
import numpy as np
import cv2

# ======================================================
# ENV CONFIG
# ======================================================
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from transformers import AutoTokenizer
from multi_model import MultimodalPneumoniaModel

st.set_page_config(
    page_title="Stage 2 Multimodal Diagnosis UI",
    page_icon="𫆁",
    layout="centered"
)

# ======================================================
# GRAD-CAM ENGINE
# ======================================================
class DenseNetGradCAM:
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.features = None
        self.hook_layers()

    def hook_layers(self):
        target_layer = self.model.densenet.features.denseblock4

        def forward_hook(module, input, output):
            self.features = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    def generate_heatmap(self, image_tensor, input_ids, attention_mask):
        self.model.zero_grad()
        prob = self.model.forward_stage2(image_tensor, input_ids, attention_mask)
        prob.backward()

        gradients = self.gradients.cpu().data.numpy()[0]
        features = self.features.cpu().data.numpy()[0]
        weights = np.mean(gradients, axis=(1, 2))

        heatmap = np.zeros(features.shape[1:], dtype=np.float32)

        for i, w in enumerate(weights):
            heatmap += w * features[i, :, :]

        heatmap = np.maximum(heatmap, 0)

        prob_val = prob.item()

        if np.max(heatmap) > 0:
            heatmap /= np.max(heatmap)
            heatmap *= prob_val

        return heatmap, prob_val


def overlay_heatmap(original_image, heatmap):
    img_array = np.array(original_image.convert("RGB"))
    img_array = cv2.resize(img_array, (224, 224))

    heatmap_resized = cv2.resize(heatmap, (224, 224))

    heatmap_clamped = np.clip(heatmap_resized, 0, 1)
    heatmap_colored = cv2.applyColorMap(
        np.uint8(255 * heatmap_clamped),
        cv2.COLORMAP_JET
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    return cv2.addWeighted(img_array, 0.6, heatmap_colored, 0.4, 0)


# ======================================================
# LOADERS
# ======================================================
@st.cache_resource
def load_tokenizer():
    path = "/Users/Zhuanz/Desktop/final model/biobert_best"
    if not os.path.exists(path):
        st.error(f"Missing tokenizer path: {path}")
        st.stop()
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


@st.cache_resource
def load_model_pipeline():
    model = MultimodalPneumoniaModel(shared_dim=512)
    checkpoint_path = "stage2_fused_pneumonia.pth"

    if not os.path.exists(checkpoint_path):
        st.error("Checkpoint not found")
        st.stop()

    state_dict = torch.load(checkpoint_path, map_location="cpu")

    filtered_state = {}
    for k, v in state_dict.items():
        new_key = k.replace("model.", "") if k.startswith("model.") else k
        filtered_state[new_key] = v

    model.load_state_dict(filtered_state, strict=True)
    model.eval()
    return model


tokenizer = load_tokenizer()
model = load_model_pipeline()

st.success("🎉 Multimodal Diagnosis Engine Online!")


# ======================================================
# PREPROCESS
# ======================================================
def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    return transform(image.convert("RGB")).unsqueeze(0)


# ======================================================
# UI
# ======================================================
st.title("𫆁 Stage 2 Multimodal Diagnosis Engine")

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("X-ray Input")
    uploaded_file = st.file_uploader("Upload Chest X-ray", type=["png", "jpg", "jpeg"])
    if uploaded_file:
        img = Image.open(uploaded_file)
        st.image(img, use_container_width=True)

with col2:
    st.subheader("Clinical Notes")
    clinical_notes = st.text_area("Enter Observations", height=200)

st.divider()

threshold = st.sidebar.slider(
    "Decision Threshold",
    0.1, 0.9, 0.5, 0.05
)


# ======================================================
# INFERENCE
# ======================================================
if st.button("Run Diagnostic Analysis", type="primary"):

    if not uploaded_file or not clinical_notes.strip():
        st.warning("Please provide both image and text.")
    else:
        with st.spinner("Running model inference..."):

            image_tensor = preprocess_image(img)
            image_tensor.requires_grad_()

            text_tokens = tokenizer(
                clinical_notes,
                padding="max_length",
                truncation=True,
                max_length=256,
                return_tensors="pt"
            )

            cam = DenseNetGradCAM(model)

            heatmap, probability = cam.generate_heatmap(
                image_tensor,
                text_tokens["input_ids"],
                text_tokens["attention_mask"]
            )

            # ======================
            # RESULT (SIMPLIFIED)
            # ======================
            st.header("Diagnosis Result")

            if probability >= threshold:
                st.error("🚨 PNEUMONIA DETECTED")
            else:
                st.success("✅ NORMAL / NO PNEUMONIA")

            # ======================
            # VISUALIZATION
            # ======================
            st.divider()
            st.subheader("Explainability Map")

            result_img = overlay_heatmap(img, heatmap)

            c1, c2 = st.columns(2)

            with c1:
                st.image(img, caption="Original")

            with c2:
                st.image(result_img, caption="Grad-CAM Heatmap")