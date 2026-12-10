import argparse
from pathlib import Path
from contextlib import nullcontext

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

from model import EfficientNetB7CBAM


# ==========================================
# GRAD-CAM GENERATOR
# ==========================================

class GradCAM:

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None

        self.hook = target_layer.register_forward_hook(
            self.forward_hook
        )

    def forward_hook(self, module, inputs, output):
        self.activations = output
        output.register_hook(self.save_gradient)

    def save_gradient(self, gradient):
        self.gradients = gradient

    def generate(self, input_tensor, target_class):

        self.model.zero_grad(set_to_none=True)

        self.activations = None
        self.gradients = None

        output = self.model(input_tensor)

        score = output[0, target_class]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM activations or gradients missing.")

        weights = torch.mean(
            self.gradients,
            dim=(2, 3),
            keepdim=True
        )

        cam = torch.sum(
            weights * self.activations,
            dim=1,
            keepdim=True
        )

        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        cam = cam[0, 0].detach().float().cpu().numpy()

        cam_min = cam.min()
        cam_max = cam.max()

        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam, output.detach()


# ==========================================
# IMAGE TRANSFORM
# ==========================================

def get_transform(img_size):

    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


# ==========================================
# HEATMAP OVERLAY
# ==========================================

def create_overlay(original_array, heatmap):

    colored = plt.get_cmap("jet")(
        heatmap
    )[:, :, :3]

    colored = (colored * 255).astype(np.uint8)

    overlay = (
        0.55 * original_array.astype(float)
        +
        0.45 * colored.astype(float)
    )

    return np.clip(overlay, 0, 255).astype(np.uint8)


# ==========================================
# SAVE COMPARISON VISUALIZATION
# ==========================================

def save_comparison(
    original_image,
    actual_heatmap,
    predicted_heatmap,
    actual_species,
    predicted_species,
    confidence,
    output_path
):

    display_image = original_image.resize(
        (actual_heatmap.shape[1], actual_heatmap.shape[0])
    )

    original_array = np.array(display_image)

    actual_overlay = create_overlay(
        original_array,
        actual_heatmap
    )

    predicted_overlay = create_overlay(
        original_array,
        predicted_heatmap
    )

    fig, axes = plt.subplots(
        1, 5,
        figsize=(23, 5)
    )

    axes[0].imshow(original_array)
    axes[0].set_title("Original Image")

    axes[1].imshow(
        actual_heatmap,
        cmap="jet",
        vmin=0,
        vmax=1
    )
    axes[1].set_title("Actual Class Heatmap")

    axes[2].imshow(actual_overlay)
    axes[2].set_title("Actual Class Overlay")

    axes[3].imshow(
        predicted_heatmap,
        cmap="jet",
        vmin=0,
        vmax=1
    )
    axes[3].set_title("Predicted Class Heatmap")

    axes[4].imshow(predicted_overlay)
    axes[4].set_title("Predicted Class Overlay")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Actual: {actual_species}\n"
        f"Predicted: {predicted_species} "
        f"({confidence:.2f}%)",
        fontsize=12
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=130,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Actual vs Predicted Grad-CAM"
    )

    parser.add_argument(
        "--checkpoint",
        default="outputs/augmentation_experiment/best_model.pth"
    )

    parser.add_argument(
        "--csv",
        default="outputs/validation_augmented/wrong_predictions.csv"
    )

    parser.add_argument(
        "--img_size",
        type=int,
        default=512
    )

    parser.add_argument(
        "--max_images",
        type=int,
        default=5
    )

    parser.add_argument(
        "--output_dir",
        default="outputs/gradcam_comparison"
    )

    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent

    checkpoint_path = project_dir / args.checkpoint
    csv_path = project_dir / args.csv
    output_dir = project_dir / args.output_dir

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # DEVICE

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nACTUAL vs PREDICTED GRAD-CAM")
    print("=" * 60)

    print("Device:", device)
    print("Image size:", args.img_size)

    if device.type == "cuda":

        print("GPU:", torch.cuda.get_device_name(0))
        torch.cuda.empty_cache()

    # CHECK FILES

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    # LOAD CSV

    df = pd.read_csv(csv_path)

    required_columns = [
        "Image_Path",
        "Actual_Species",
        "Predicted_Species",
        "Confidence_Percent"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing CSV column: {column}"
            )

    if df.empty:
        print("CSV is empty.")
        return

    df = df.head(args.max_images)

    print("Images selected:", len(df))

    # LOAD CHECKPOINT

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    classes = checkpoint["classes"]

    model = EfficientNetB7CBAM(
        num_classes=len(classes),
        pretrained=False,
        gradient_checkpointing=False
    ).to(device)

    model.load_state_dict(
        checkpoint["model"]
    )

    model.eval()

    print("Model loaded successfully.")
    print("Number of classes:", len(classes))

    # TARGET LAYER

    target_layer = model.backbone.features[-1]

    gradcam = GradCAM(
        model,
        target_layer
    )

    transform = get_transform(args.img_size)

    # PROCESS IMAGES

    results = []

    processed = 0
    skipped = 0

    for index, row in df.iterrows():

        print(
            f"\nProcessing {processed + skipped + 1}/{len(df)}"
        )

        image_path = Path(str(row["Image_Path"]))

        if not image_path.is_absolute():
            image_path = project_dir / image_path

        if not image_path.exists():
            print("Image not found:", image_path)
            skipped += 1
            continue

        try:

            with Image.open(image_path) as img:
                original_image = img.convert("RGB")

            input_tensor = transform(
                original_image
            ).unsqueeze(0).to(device)

            actual_species = str(row["Actual_Species"])
            predicted_species = str(row["Predicted_Species"])

            if actual_species not in classes:
                print("Actual class not found:", actual_species)
                skipped += 1
                continue

            if predicted_species not in classes:
                print("Predicted class not found:", predicted_species)
                skipped += 1
                continue

            actual_index = classes.index(actual_species)
            predicted_index = classes.index(predicted_species)

            # ACTUAL CLASS GRAD-CAM

            if device.type == "cuda":
                context = torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                )
            else:
                context = nullcontext()

            with context:
                actual_heatmap, actual_output = gradcam.generate(
                    input_tensor,
                    actual_index
                )

            # PREDICTED CLASS GRAD-CAM

            if device.type == "cuda":
                context = torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                )
            else:
                context = nullcontext()

            with context:
                predicted_heatmap, predicted_output = gradcam.generate(
                    input_tensor,
                    predicted_index
                )

            # OUTPUT IMAGE

            output_name = f"comparison_{index + 1:03d}.jpg"

            output_path = output_dir / output_name

            confidence = float(
                row["Confidence_Percent"]
            )

            save_comparison(
                original_image,
                actual_heatmap,
                predicted_heatmap,
                actual_species,
                predicted_species,
                confidence,
                output_path
            )

            # CLASS SCORES

            probabilities = torch.softmax(
                predicted_output.float(),
                dim=1
            )[0]

            actual_score = float(
                probabilities[actual_index].item() * 100
            )

            predicted_score = float(
                probabilities[predicted_index].item() * 100
            )

            results.append({

                "Image_Path": str(image_path),

                "Actual_Species": actual_species,

                "Predicted_Species": predicted_species,

                "CSV_Confidence_Percent": confidence,

                "Actual_Class_Score_Percent": actual_score,

                "Predicted_Class_Score_Percent": predicted_score,

                "GradCAM_Image": output_name

            })

            processed += 1

            print("Saved:", output_name)
            print("Actual score:", round(actual_score, 2), "%")
            print("Predicted score:", round(predicted_score, 2), "%")

            del input_tensor
            del actual_heatmap
            del predicted_heatmap
            del actual_output
            del predicted_output

            if device.type == "cuda":
                torch.cuda.empty_cache()

        except torch.cuda.OutOfMemoryError:

            print("CUDA Out of Memory. Skipping image.")

            skipped += 1

            if device.type == "cuda":
                torch.cuda.empty_cache()

        except Exception as error:

            print("Error:", error)
            skipped += 1

            if device.type == "cuda":
                torch.cuda.empty_cache()

    # REMOVE HOOK

    gradcam.hook.remove()

    # SAVE CSV

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_dir / "gradcam_comparison.csv",
        index=False
    )

    # SUMMARY

    print("\n" + "=" * 60)
    print("ACTUAL vs PREDICTED GRAD-CAM COMPLETED")
    print("=" * 60)

    print("Total selected:", len(df))
    print("Successfully processed:", processed)
    print("Skipped:", skipped)

    print("\nOutput folder:")
    print(output_dir)

    print("\nGenerated:")
    print("1. Actual vs Predicted comparison images")
    print("2. gradcam_comparison.csv")


if __name__ == "__main__":
    main()