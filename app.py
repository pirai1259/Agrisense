import numpy as np
import streamlit as st
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    CLIPModel,
    CLIPProcessor,
    MobileNetV2ImageProcessor,
)

st.set_page_config(page_title="AgriSense", page_icon="🌿", layout="centered")

DISEASE_MODEL = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
CLIP_MODEL = "openai/clip-vit-base-patch32"

LEAF_THRESHOLD = 0.60      # minimum CLIP probability that the photo is a plant leaf
DISEASE_THRESHOLD = 0.70   # minimum classifier confidence to report a result

GATE_LABELS = [
    "a close-up photo of a plant leaf",       # index 0 = the only accepted class
    "a photo of a person or a human face",
    "a photo of an animal",
    "a photo of a hand or body part",
    "a photo of an object, a room, a building or a screen",
    "a photo of food or fruit only, with no leaf",
]


class DiseaseClassifier:
    """Loads the model directly (no transformers pipeline) so a missing or odd
    preprocessor config in the model repo cannot crash the app."""

    def __init__(self, repo):
        self.model = AutoModelForImageClassification.from_pretrained(repo)
        self.model.eval()
        try:
            self.processor = AutoImageProcessor.from_pretrained(repo)
        except Exception:
            self.processor = MobileNetV2ImageProcessor()  # standard MobileNetV2 preprocessing

    def __call__(self, img, top_k=5):
        inputs = self.processor(images=img, return_tensors="pt")
        with torch.no_grad():
            probs = self.model(**inputs).logits[0].softmax(dim=0)
        scores, idx = probs.topk(min(top_k, probs.numel()))
        id2label = self.model.config.id2label
        return [
            {"label": id2label[int(i)], "score": float(s)}
            for s, i in zip(scores, idx)
        ]


@st.cache_resource(show_spinner="Loading models (first run takes a minute)...")
def load_models():
    classifier = DiseaseClassifier(DISEASE_MODEL)
    try:
        clip = CLIPModel.from_pretrained(CLIP_MODEL)
        processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
        clip.eval()
    except Exception:  # low-memory host: fall back to a colour heuristic
        clip, processor = None, None
    return classifier, clip, processor


def green_fraction(img):
    """Fallback gate: share of pixels that look like leaf tissue (green/yellow/brown-green)."""
    small = img.resize((128, 128)).convert("HSV")
    px = np.asarray(small).reshape(-1, 3).astype(float)
    h, s, v = px[:, 0] * 360 / 255, px[:, 1] / 255, px[:, 2] / 255
    leaf = (h >= 30) & (h <= 170) & (s > 0.15) & (v > 0.15)
    return float(leaf.mean())


def leaf_probability(img, clip, processor):
    if clip is None:
        frac = green_fraction(img)
        return min(1.0, frac / 0.35), "something that is not a leaf"
    inputs = processor(text=GATE_LABELS, images=img, return_tensors="pt", padding=True)
    with torch.no_grad():
        probs = clip(**inputs).logits_per_image.softmax(dim=1)[0]
    return probs[0].item(), GATE_LABELS[int(probs.argmax())]


def parse_label(label):
    """'Tomato___Late_blight' -> ('Tomato', 'Late blight'). Handles other formats too."""
    if "___" in label:
        crop, disease = label.split("___", 1)
    elif "__" in label:
        crop, disease = label.split("__", 1)
    else:
        crop, disease = "Unknown plant", label
    clean = lambda s: s.replace("_", " ").replace(",", ", ").strip()
    return clean(crop), clean(disease)


def is_healthy(disease):
    return "healthy" in disease.lower()


classifier, clip, processor = load_models()

st.title("🌿 AgriSense")
st.caption("Upload a clear photo of a plant leaf to identify the plant and detect disease.")

with st.sidebar:
    st.header("Supported plants")
    crops = sorted({parse_label(l)[0] for l in classifier.model.config.id2label.values()})
    st.write(", ".join(crops))
    st.info("Photos of people, animals, objects or unsupported plants are rejected or flagged as low confidence.")

source = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
file = (
    st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png", "webp"])
    if source == "Upload"
    else st.camera_input("Take a photo of a leaf")
)

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Your photo", use_container_width=True)

    with st.spinner("Analysing..."):
        leaf_p, best_gate = leaf_probability(img, clip, processor)

        # Step 1: reject anything that is not a plant leaf
        if leaf_p < LEAF_THRESHOLD:
            st.error("❌ No plant leaf detected in this image.")
            st.write(f"The image looks like: *{best_gate.replace('a photo of ', '').replace('a close-up photo of ', '')}*.")
            st.write("Please upload a close, well-lit photo of a single leaf.")
            st.stop()

        # Step 2: identify plant + disease
        results = classifier(img, top_k=5)

    top = results[0]
    crop, disease = parse_label(top["label"])

    # Step 3: reject low-confidence predictions (unsupported plant, bad photo)
    if top["score"] < DISEASE_THRESHOLD:
        st.warning(
            f"⚠️ Not confident enough ({top['score']:.0%}). This plant may not be supported "
            "or the photo is unclear. Try a closer, sharper photo of one leaf."
        )
    else:
        st.subheader(f"Plant: {crop}")
        if is_healthy(disease):
            st.success(f"✅ Looks healthy ({top['score']:.0%} confidence)")
        else:
            st.error(f"🦠 Disease: {disease} ({top['score']:.0%} confidence)")
            st.caption("For treatment, consult a local agronomist or agriculture extension office.")

    with st.expander("Other possibilities"):
        for r in results:
            c, d = parse_label(r["label"])
            st.write(f"{c} – {d}: {r['score']:.0%}")

    st.caption(f"Leaf-check score: {leaf_p:.0%}")
