import pandas as pd
import torch
from datasets import ClassLabel, load_dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
)
from transformers import pipeline

HF_DATASET_ID = "Mo-Elgohary/Yelp-Reviews-Smaller-Dataset-3500-Rows"
FINETUNED_MODEL = "Mo-Elgohary/bert-base-yelp-sentiment"
PUBLIC_MODEL = "nlptown/bert-base-multilingual-uncased-sentiment"

ID2LABEL = {
    0: "Very Negative",
    1: "Somewhat Negative",
    2: "Neutral",
    3: "Somewhat Positive",
    4: "Very Positive",
}
LABEL2ID = {v.lower(): k for k, v in ID2LABEL.items()}
PUBLIC_MAP = {
    "1 star": 0,
    "2 stars": 1,
    "3 stars": 2,
    "4 stars": 3,
    "5 stars": 4,
}


def to_label_id(example):
    if "label" in example and example["label"] is not None:
        val = example["label"]
        if isinstance(val, str):
            return {"label": LABEL2ID[val.lower()]}
        return {"label": int(val)}
    return {"label": int(example["stars"]) - 1}


def map_finetuned_pred(raw_label: str) -> int:
    key = raw_label.strip().lower()
    if key in LABEL2ID:
        return LABEL2ID[key]
    if key.startswith("label_"):
        return int(key.split("_")[1])
    raise ValueError(f"Unrecognized fine-tuned label: {raw_label}")


def get_test_split(dataset_id: str):
    ds = load_dataset(dataset_id)
    if "test" in ds:
        test_ds = ds["test"].map(to_label_id)
    else:
        mapped = ds["train"].map(to_label_id)
        mapped = mapped.cast_column(
            "label", ClassLabel(names=[ID2LABEL[i] for i in range(5)])
        )
        split = mapped.train_test_split(
            test_size=0.2, seed=42, stratify_by_column="label"
        )
        test_ds = split["test"]
    return test_ds["text"], [int(x) for x in test_ds["label"]]


def summarize_model(name: str, y_true: list[int], y_pred: list[int]) -> dict:
    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Macro F1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "Weighted F1": round(f1_score(y_true, y_pred, average="weighted"), 4),
        "Ordinal MAE (lower=better)": round(mean_absolute_error(y_true, y_pred), 4),
    }


if __name__ == "__main__":
    device = 0 if torch.cuda.is_available() else -1
    texts, y_true = get_test_split(HF_DATASET_ID)
    texts = [str(t) for t in texts]

    ft_pipe = pipeline(
        "text-classification",
        model=FINETUNED_MODEL,
        truncation=True,
        max_length=256,
        device=device,
    )
    ft_outputs = ft_pipe(texts, batch_size=32)
    y_pred_ft = [map_finetuned_pred(item["label"]) for item in ft_outputs]

    pub_pipe = pipeline(
        "text-classification",
        model=PUBLIC_MODEL,
        truncation=True,
        max_length=256,
        device=device,
    )
    pub_outputs = pub_pipe(texts, batch_size=32)
    y_pred_pub = [PUBLIC_MAP[item["label"].lower()] for item in pub_outputs]

    summary_df = pd.DataFrame([
        summarize_model("Fine-Tuned bert-base-uncased", y_true, y_pred_ft),
        summarize_model("Public (nlptown 5-star BERT)", y_true, y_pred_pub),
    ])

    print("\n=== Comparison Summary ===")
    print(summary_df.to_markdown(index=False))

    target_names = [ID2LABEL[i] for i in range(5)]
    print("\n--- Fine-Tuned Model Per-Class Report ---")
    print(classification_report(y_true, y_pred_ft, target_names=target_names, digits=4))

    print("\n--- Public Model Per-Class Report ---")
    print(classification_report(y_true, y_pred_pub, target_names=target_names, digits=4))
