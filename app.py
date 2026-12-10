import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

import hashlib
import csv
import io
import json

from PIL import Image
from torchvision import transforms
from pathlib import Path

from model import EfficientNetB7CBAM
import database


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

CHECKPOINT_PATH = (
    PROJECT_DIR
    / "outputs"
    / "optimizer_experiment"
    / "best_model.pth"
)

IMG_SIZE = 512

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AvianVision | Bird Classification",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# INITIALIZE DATABASE
# ==========================================

try:
    database.initialize_database()

except Exception as error:
    st.error(f"Database initialization failed: {error}")
    st.stop()


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #081525, #10243a);
    color: #f1f5f9;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

.hero {
    padding: 30px;
    border-radius: 18px;
    background: linear-gradient(120deg, #123653, #164e63);
    border: 1px solid #28617b;
    margin-bottom: 25px;
}

.hero h1 {
    color: #ffffff;
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 12px;
}

.hero p {
    color: #d2e7f0;
    font-size: 16px;
    line-height: 1.7;
}

.section-card {
    background: #132a40;
    border: 1px solid #29445e;
    padding: 22px;
    border-radius: 15px;
    margin-bottom: 18px;
}

.result-card {
    background: #153c42;
    border: 1px solid #26736c;
    padding: 22px;
    border-radius: 15px;
}

.small-label {
    color: #a9c5d8;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.species-name {
    color: #7ee7c5;
    font-size: 27px;
    font-weight: 800;
    margin-top: 8px;
}

.confidence {
    color: #ffffff;
    font-size: 38px;
    font-weight: 800;
}

div[data-testid="stMetric"] {
    background: #132a40;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #29445e;
}

div[data-testid="stFileUploader"] {
    background: #132a40;
    padding: 15px;
    border-radius: 12px;
    border: 1px dashed #4b7895;
}

.stProgress > div > div > div > div {
    background-color: #38c9a5;
}

h2, h3 {
    color: #e7f3fa;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# IMAGE TRANSFORM
# ==========================================

def get_transform():

    return transforms.Compose([

        transforms.Resize(IMG_SIZE),

        transforms.CenterCrop(IMG_SIZE),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=MEAN,
            std=STD
        )

    ])


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if "model" not in checkpoint or "classes" not in checkpoint:

        raise ValueError(
            "Invalid checkpoint. Expected model and classes."
        )

    classes = checkpoint["classes"]

    model = EfficientNetB7CBAM(
        num_classes=len(classes),
        pretrained=False,
        gradient_checkpointing=False
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model"],
        strict=True
    )

    model.eval()

    return model, classes


# ==========================================
# PREPARE IMAGE
# ==========================================

def prepare_image(image):

    image = image.convert("RGB")

    tensor = get_transform()(image)

    return tensor.unsqueeze(0).to(DEVICE)


# ==========================================
# FORMAT SPECIES NAME
# ==========================================

def format_species_name(species):

    parts = species.split(".", 1)

    if len(parts) == 2:
        return parts[1].replace("_", " ").strip()

    return species.replace("_", " ").strip()


# ==========================================
# PREDICTION
# ==========================================

def predict_image(model, input_tensor, classes):

    with torch.inference_mode():

        if DEVICE.type == "cuda":

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                outputs = model(input_tensor)

        else:

            outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs.float(),
            dim=1
        )[0]

        top_values, top_indices = torch.topk(
            probabilities,
            k=min(5, len(classes))
        )

    results = []

    for score, index in zip(
        top_values.cpu().tolist(),
        top_indices.cpu().tolist()
    ):

        results.append({

            "species": classes[index],

            "confidence": score * 100,

            "class_index": index

        })

    return results


# ==========================================
# SAVE PREDICTION TO SQLITE
# ==========================================

def save_prediction_to_database(
    filename,
    image_hash,
    results
):

    if database.prediction_exists(image_hash):
        return False

    best_result = results[0]

    top5_data = []

    for rank, result in enumerate(results, start=1):

        top5_data.append({

            "rank": rank,

            "species": format_species_name(
                result["species"]
            ),

            "confidence": round(
                result["confidence"],
                2
            )

        })

    database.save_prediction(

        image_name=filename,

        image_hash=image_hash,

        predicted_species=format_species_name(
            best_result["species"]
        ),

        confidence=best_result["confidence"],

        top5_predictions=top5_data

    )

    return True


# ==========================================
# PREDICTION HISTORY
# ==========================================

def show_prediction_history():

    st.divider()

    st.markdown("## 📚 Prediction History")

    try:

        history = database.get_all_predictions()

        total = database.get_total_predictions()

    except Exception as error:

        st.error(
            f"Unable to load prediction history: {error}"
        )

        return

    st.metric(
        "Total Saved Predictions",
        total
    )

    if not history:

        st.info(
            "No prediction history available yet. "
            "Upload a bird image to create your first record."
        )

        return

    display_rows = []

    for record in history:

        try:

            top5 = json.loads(
                record["top5_predictions"]
            )

        except (TypeError, json.JSONDecodeError):

            top5 = []

        top5_text = " | ".join(

            [
                f'{item["rank"]}. {item["species"]} '
                f'({item["confidence"]:.2f}%)'

                for item in top5
            ]

        )

        display_rows.append({

            "ID": record["id"],

            "Date and Time": record["date_time"],

            "Image": record["image_name"],

            "Predicted Species": record["predicted_species"],

            "Confidence (%)": round(
                record["confidence"],
                2
            ),

            "Top 5 Predictions": top5_text

        })

    st.dataframe(
        display_rows,
        use_container_width=True,
        hide_index=True
    )


    # ======================================
    # DOWNLOAD DATABASE HISTORY AS CSV
    # ======================================

    csv_buffer = io.StringIO()

    fieldnames = [

        "ID",

        "Date and Time",

        "Image Filename",

        "Predicted Species",

        "Confidence (%)",

        "Top 5 Predictions"

    ]

    writer = csv.DictWriter(
        csv_buffer,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for record in history:

        writer.writerow({

            "ID": record["id"],

            "Date and Time": record["date_time"],

            "Image Filename": record["image_name"],

            "Predicted Species": record["predicted_species"],

            "Confidence (%)": round(
                record["confidence"],
                2
            ),

            "Top 5 Predictions": record["top5_predictions"]

        })

    csv_data = csv_buffer.getvalue().encode("utf-8-sig")

    download_col, clear_col = st.columns(2)

    with download_col:

        st.download_button(

            label="⬇️ Download Complete History (CSV)",

            data=csv_data,

            file_name="AvianVision_Prediction_History.csv",

            mime="text/csv",

            use_container_width=True

        )

    with clear_col:

        if st.button(
            "🗑️ Clear All Prediction History",
            use_container_width=True
        ):

            st.session_state.confirm_clear_history = True

    if st.session_state.get("confirm_clear_history", False):

        st.warning(
            "Are you sure? This will permanently delete all saved prediction records."
        )

        confirm_col, cancel_col = st.columns(2)

        with confirm_col:

            if st.button(
                "Yes, Delete All Records",
                type="primary",
                use_container_width=True
            ):

                try:

                    database.clear_all_predictions()

                    st.session_state.confirm_clear_history = False

                    st.success(
                        "All prediction records deleted."
                    )

                    st.rerun()

                except Exception as error:

                    st.error(
                        f"Unable to clear history: {error}"
                    )

        with cancel_col:

            if st.button(
                "Cancel",
                use_container_width=True
            ):

                st.session_state.confirm_clear_history = False

                st.rerun()


# ==========================================
# GRAD-CAM
# ==========================================

def generate_gradcam(model, input_tensor, target_class):

    activations = []
    gradients = []

    target_layer = model.backbone.features[-1]

    def forward_hook(module, inputs, output):

        activations.append(output)

        output.register_hook(
            lambda grad: gradients.append(grad)
        )

    hook = target_layer.register_forward_hook(
        forward_hook
    )

    try:

        model.zero_grad(set_to_none=True)

        with torch.enable_grad():

            output = model(input_tensor)

            score = output[0, target_class]

            score.backward()

        if not activations or not gradients:

            raise RuntimeError(
                "Grad-CAM activation or gradient missing."
            )

        feature_maps = activations[0]

        grads = gradients[0]

        weights = torch.mean(
            grads,
            dim=(2, 3),
            keepdim=True
        )

        cam = torch.sum(
            weights * feature_maps,
            dim=1,
            keepdim=True
        )

        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(IMG_SIZE, IMG_SIZE),
            mode="bilinear",
            align_corners=False
        )

        cam = cam[0, 0].detach().float().cpu().numpy()

        minimum = cam.min()
        maximum = cam.max()

        if maximum > minimum:

            cam = (
                cam - minimum
            ) / (
                maximum - minimum
            )

        else:

            cam = np.zeros_like(cam)

        return cam

    finally:

        hook.remove()

        model.zero_grad(set_to_none=True)


# ==========================================
# CREATE GRAD-CAM OVERLAY
# ==========================================

def create_gradcam_overlay(image, heatmap):

    image = image.convert("RGB").resize(
        (IMG_SIZE, IMG_SIZE)
    )

    original = np.array(image)

    colored_heatmap = plt.get_cmap("jet")(
        heatmap
    )[:, :, :3]

    colored_heatmap = (
        colored_heatmap * 255
    ).astype(np.uint8)

    overlay = (
        0.55 * original.astype(float)
        +
        0.45 * colored_heatmap.astype(float)
    )

    overlay = np.clip(
        overlay,
        0,
        255
    ).astype(np.uint8)

    return Image.fromarray(overlay)


# ==========================================
# SIDEBAR
# ==========================================

def show_sidebar(classes):

    with st.sidebar:

        st.markdown("## 🐦 AvianVision")

        st.caption(
            "AI-Powered Fine-Grained Bird Classification"
        )

        st.divider()

        st.markdown("### Model Information")

        st.write("**Architecture:** EfficientNet-B7")

        st.write("**Attention:** CBAM")

        st.write("**Dataset:** CUB-200-2011")

        st.write("**Bird Species:**", len(classes))

        st.write("**Input Size:** 512 × 512")

        st.divider()

        st.markdown("### System Information")

        st.write("**Device:**", str(DEVICE).upper())

        if DEVICE.type == "cuda":

            st.write(
                "**GPU:**",
                torch.cuda.get_device_name(0)
            )

        else:

            st.write("**GPU:** CPU fallback")

        st.divider()

        st.markdown("### Database Information")

        st.write("**Database:** SQLite")

        st.write("**Storage:** Persistent")

        try:

            total_predictions = database.get_total_predictions()

            st.metric(
                "Total Saved Predictions",
                total_predictions
            )

        except Exception as error:

            st.warning(
                f"Unable to load prediction count: {error}"
            )

        st.divider()

        st.caption(
            "Final Year Engineering Project"
        )


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    # HERO SECTION

    st.markdown(
        '<div class="hero">'
        '<h1>🐦 AvianVision</h1>'
        '<p>Fine-Grained Bird Image Classification '
        'Using EfficientNet-B7 with CBAM Attention Mechanism</p>'
        '<p>Upload a bird image and let the deep learning '
        'model identify its species.</p>'
        '</div>',
        unsafe_allow_html=True
    )


    # LOAD MODEL

    try:

        with st.spinner("Loading trained AI model..."):

            model, classes = load_model()

        show_sidebar(classes)

        st.success(
            f"AI Model Ready | {len(classes)} Species Available"
        )

    except Exception as error:

        st.error(
            f"Model loading failed: {error}"
        )

        st.stop()


    # SYSTEM METRICS

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Model Architecture",
            "EfficientNet-B7"
        )

    with col2:

        st.metric(
            "Bird Categories",
            len(classes)
        )

    with col3:

        st.metric(
            "Image Resolution",
            "512 × 512"
        )


    st.divider()


    # IMAGE UPLOAD

    st.markdown("## 📤 Upload Bird Image")

    st.write(
        "Choose a clear JPG, JPEG or PNG bird photograph."
    )

    uploaded_file = st.file_uploader(
        "Select Bird Image",
        type=["jpg", "jpeg", "png"]
    )


    if uploaded_file is None:

        st.info(
            "Upload an image to start bird species classification."
        )

        st.markdown("""
        <div class="section-card">
        <h3>How to use AvianVision</h3>
        <p>1. Upload a bird photograph.</p>
        <p>2. Wait for the AI model to process the image.</p>
        <p>3. View the predicted bird species.</p>
        <p>4. Compare the Top-5 predictions.</p>
        <p>5. Generate Grad-CAM to visualize model activation.</p>
        </div>
        """, unsafe_allow_html=True)

        show_prediction_history()

        return


    # READ IMAGE

    try:

        image_bytes = uploaded_file.getvalue()

        image_hash = hashlib.sha256(
            image_bytes
        ).hexdigest()

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

    except Exception as error:

        st.error(
            f"Unable to read image: {error}"
        )

        return


    # IMAGE PREVIEW

    st.divider()

    st.markdown("## 🖼️ Image Preview")

    st.image(
        image,
        caption="Uploaded Bird Photograph",
        use_container_width=True
    )


    # PREDICTION

    try:

        input_tensor = prepare_image(image)

        with st.spinner("Analyzing bird image..."):

            results = predict_image(
                model,
                input_tensor,
                classes
            )

        best_result = results[0]

        species_name = format_species_name(
            best_result["species"]
        )


        # SAVE TO DATABASE

        try:

            was_saved = save_prediction_to_database(
                uploaded_file.name,
                image_hash,
                results
            )

            if was_saved:

                st.success(
                    "Prediction successfully saved to permanent database."
                )

            else:

                st.info(
                    "This image already exists in prediction history."
                )

        except Exception as error:

            st.error(
                f"Database save failed: {error}"
            )


        # CLASSIFICATION RESULT

        st.divider()

        st.markdown("## 🎯 Classification Result")

        result_col1, result_col2 = st.columns([2, 1])

        with result_col1:

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="small-label">
                        Predicted Bird Species
                    </div>
                    <div class="species-name">
                        {species_name}
                    </div>
                    <br>
                    <div class="small-label">
                        Model Confidence
                    </div>
                    <div class="confidence">
                        {best_result['confidence']:.2f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with result_col2:

            st.metric(
                "Predicted Class Index",
                best_result["class_index"]
            )

            st.metric(
                "Total Classes",
                len(classes)
            )


        # TOP FIVE PREDICTIONS

        st.divider()

        st.markdown("## 🏆 Top 5 Predictions")

        for rank, result in enumerate(results, start=1):

            name = format_species_name(
                result["species"]
            )

            confidence = result["confidence"]

            st.write(
                f"**{rank}. {name}** — {confidence:.2f}%"
            )

            st.progress(
                min(
                    max(confidence / 100, 0.0),
                    1.0
                )
            )


        # GRAD-CAM

        st.divider()

        st.markdown("## 🔬 Model Explainability")

        st.write(
            "Grad-CAM highlights image regions associated "
            "with the selected prediction."
        )

        show_gradcam = st.checkbox(
            "Generate Grad-CAM Visualization",
            value=False
        )

        if show_gradcam:

            with st.spinner(
                "Generating Grad-CAM heatmap..."
            ):

                heatmap = generate_gradcam(
                    model,
                    input_tensor,
                    best_result["class_index"]
                )

                overlay = create_gradcam_overlay(
                    image,
                    heatmap
                )

            cam_col1, cam_col2 = st.columns(2)

            with cam_col1:

                st.markdown("**Original Image**")

                st.image(
                    image,
                    use_container_width=True
                )

            with cam_col2:

                st.markdown("**Grad-CAM Overlay**")

                st.image(
                    overlay,
                    use_container_width=True
                )

            st.success(
                "Grad-CAM visualization generated successfully."
            )

        st.caption(
            "Note: Grad-CAM is a visualization of model activation. "
            "It is not a segmentation mask or proof of model reasoning."
        )


    except torch.cuda.OutOfMemoryError:

        if DEVICE.type == "cuda":

            torch.cuda.empty_cache()

        st.error(
            "GPU memory is insufficient. "
            "Restart the application and try again."
        )

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )


    # DATABASE HISTORY

    show_prediction_history()


    # FOOTER

    st.divider()

    st.markdown(
        """
        <div style="text-align:center; color:#9bb5c7; padding:15px;">
            <b>AvianVision</b><br>
            EfficientNet-B7 + CBAM Attention<br>
            CUB-200-2011 Bird Classification Project
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":

    main()