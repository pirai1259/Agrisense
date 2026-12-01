import streamlit as st
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor, pipeline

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


@st.cache_resource(show_spinner="Loading models (first run takes a minute)...")
def load_models():
    classifier = pipeline("image-classification", model=DISEASE_MODEL)
    clip = CLIPModel.from_pretrained(CLIP_MODEL)
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
    clip.eval()
    return classifier, clip, processor


def leaf_probability(img, clip, processor):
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
