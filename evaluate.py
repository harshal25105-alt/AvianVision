import argparse
import os

import torch
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from torch.amp import autocast
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from model import EfficientNetB7CBAM
from dataset import build_loaders


def main():

    parser = argparse.ArgumentParser(
        description="EfficientNet-B7 + CBAM Bird Model Evaluation"
    )

    parser.add_argument(
        "--data_dir",
        default="dataset/CUB_200_2011"
    )

    parser.add_argument(
        "--checkpoint",
        required=True
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="val"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=1
    )

    parser.add_argument(
        "--img_size",
        type=int,
        default=512
    )

    parser.add_argument(
        "--output_dir",
        default="outputs/validation_analysis"
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nBIRD MODEL EVALUATION")
    print("=" * 60)
    print("Device:", device)
    print("Image size:", args.img_size)
    print("Checkpoint:", args.checkpoint)
    print("Split:", args.split)

    # -----------------------------------------
    # DATA LOADERS
    # -----------------------------------------

    train_loader, val_loader, test_loader, classes = build_loaders(
        args.data_dir,
        args.img_size,
        args.batch_size,
        0
    )

    loaders = {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader
    }

    loader = loaders[args.split]

    # -----------------------------------------
    # LOAD CHECKPOINT
    # -----------------------------------------

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}"
        )

    ckpt = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False
    )

    model_classes = ckpt["classes"]

    if len(model_classes) != len(classes):
        raise ValueError(
            "Checkpoint and dataset class counts differ."
        )

    if model_classes != classes:
        raise ValueError(
            "Checkpoint class order does not match dataset class order."
        )

    model = EfficientNetB7CBAM(
        len(model_classes),
        pretrained=False
    ).to(device)

    model.load_state_dict(ckpt["model"])
    model.eval()

    print("\nModel loaded successfully.")
    print("Total classes:", len(model_classes))

    # -----------------------------------------
    # PREDICTIONS + IMAGE PATHS
    # -----------------------------------------

    y_true = []
    y_pred = []
    y_confidence = []
    image_paths = []

    # Dataset samples contain (image_path, label).
    # DataLoader uses shuffle=False for val and test.
    dataset_samples = loader.dataset.samples

    sample_index = 0

    with torch.inference_mode():

        for images, labels in tqdm(
            loader,
            desc="Evaluating"
        ):

            images = images.to(device)

            with autocast(
                device_type=device.type,
                enabled=(device.type == "cuda")
            ):

                outputs = model(images)

            probabilities = torch.softmax(
                outputs.float(),
                dim=1
            )

            confidence, predictions = probabilities.max(dim=1)

            predictions = predictions.cpu().tolist()
            confidence = confidence.cpu().tolist()
            label_list = labels.tolist()

            batch_count = len(label_list)

            for i in range(batch_count):

                if sample_index >= len(dataset_samples):
                    raise RuntimeError(
                        "More predictions than dataset samples."
                    )

                sample_path, _ = dataset_samples[sample_index]

                image_paths.append(str(sample_path))

                sample_index += 1

            y_true.extend(label_list)
            y_pred.extend(predictions)
            y_confidence.extend(confidence)

    if sample_index != len(dataset_samples):
        raise RuntimeError(
            "Prediction count does not match dataset sample count."
        )

    # -----------------------------------------
    # CLASSIFICATION REPORT
    # -----------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(model_classes))),
        target_names=model_classes,
        zero_division=0,
        digits=4,
        output_dict=True
    )

    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(model_classes))),
        target_names=model_classes,
        zero_division=0,
        digits=4
    )

    report_path = os.path.join(
        args.output_dir,
        "classification_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report_text)

    # -----------------------------------------
    # PER CLASS CSV
    # -----------------------------------------

    rows = []

    for name in model_classes:

        values = report[name]

        rows.append({

            "Class": name,
            "Precision": values["precision"],
            "Recall": values["recall"],
            "F1-Score": values["f1-score"],
            "Support": values["support"]

        })

    metrics_df = pd.DataFrame(rows)

    metrics_path = os.path.join(
        args.output_dir,
        "per_class_metrics.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False
    )

    # -----------------------------------------
    # WRONG PREDICTIONS CSV
    # -----------------------------------------

    prediction_rows = []

    for i in range(len(y_true)):

        actual = y_true[i]
        predicted = y_pred[i]

        if actual != predicted:

            prediction_rows.append({

                "Image_Path": image_paths[i],

                "Actual_Class_ID": actual,

                "Actual_Species": model_classes[actual],

                "Predicted_Class_ID": predicted,

                "Predicted_Species": model_classes[predicted],

                "Confidence_Percent": round(
                    y_confidence[i] * 100,
                    2
                )

            })

    wrong_df = pd.DataFrame(
        prediction_rows,
        columns=[
            "Image_Path",
            "Actual_Class_ID",
            "Actual_Species",
            "Predicted_Class_ID",
            "Predicted_Species",
            "Confidence_Percent"
        ]
    )

    wrong_path = os.path.join(
        args.output_dir,
        "wrong_predictions.csv"
    )

    wrong_df.to_csv(
        wrong_path,
        index=False
    )

    # -----------------------------------------
    # ALL PREDICTIONS CSV
    # -----------------------------------------

    all_predictions_df = pd.DataFrame({

        "Image_Path": image_paths,
        "Actual_Species": [
            model_classes[label] for label in y_true
        ],
        "Predicted_Species": [
            model_classes[label] for label in y_pred
        ],
        "Confidence_Percent": [
            round(value * 100, 2)
            for value in y_confidence
        ],
        "Correct": [
            actual == predicted
            for actual, predicted in zip(y_true, y_pred)
        ]

    })

    all_predictions_path = os.path.join(
        args.output_dir,
        "all_predictions.csv"
    )

    all_predictions_df.to_csv(
        all_predictions_path,
        index=False
    )

    # -----------------------------------------
    # CONFUSION MATRIX
    # -----------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(model_classes)))
    )

    cm_path = os.path.join(
        args.output_dir,
        "confusion_matrix.csv"
    )

    pd.DataFrame(
        cm,
        index=model_classes,
        columns=model_classes
    ).to_csv(cm_path)

    # -----------------------------------------
    # NORMALIZED CONFUSION MATRIX
    # -----------------------------------------

    row_sums = cm.sum(
        axis=1,
        keepdims=True
    )

    normalized_cm = np.divide(
        cm,
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0
    )

    plt.figure(figsize=(30, 27))

    plt.imshow(
        normalized_cm,
        interpolation="nearest",
        aspect="auto",
        vmin=0,
        vmax=1
    )

    plt.title("Normalized Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")

    plt.xticks(
        range(len(model_classes)),
        model_classes,
        rotation=90,
        fontsize=4
    )

    plt.yticks(
        range(len(model_classes)),
        model_classes,
        fontsize=4
    )

    plt.colorbar()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            args.output_dir,
            "confusion_matrix.png"
        ),
        dpi=180
    )

    plt.close()

    # -----------------------------------------
    # SUMMARY
    # -----------------------------------------

    accuracy = report["accuracy"]
    macro_f1 = report["macro avg"]["f1-score"]
    weighted_f1 = report["weighted avg"]["f1-score"]

    correct_count = sum(
        actual == predicted
        for actual, predicted in zip(y_true, y_pred)
    )

    wrong_count = len(y_true) - correct_count

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED")
    print("=" * 60)

    print(f"Total images:  {len(y_true)}")
    print(f"Correct:       {correct_count}")
    print(f"Wrong:         {wrong_count}")

    print(f"Accuracy:      {accuracy * 100:.2f}%")
    print(f"Macro F1:      {macro_f1 * 100:.2f}%")
    print(f"Weighted F1:   {weighted_f1 * 100:.2f}%")

    print("\nGenerated files:")

    print("1. classification_report.txt")
    print("2. per_class_metrics.csv")
    print("3. confusion_matrix.csv")
    print("4. confusion_matrix.png")
    print("5. wrong_predictions.csv")
    print("6. all_predictions.csv")

    print("\nOutput folder:", args.output_dir)

    print("\nEvaluation finished successfully.")


if __name__ == "__main__":
    main()