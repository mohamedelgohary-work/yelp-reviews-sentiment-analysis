

import numpy as np
from datasets import load_dataset, ClassLabel
import evaluate
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
)

HF_DATASET_ID = "Mo-Elgohary/Yelp-Reviews-Smaller-Dataset-3500-Rows"
HF_MODEL_REPO = "Mo-Elgohary/bert-base-yelp-sentiment"

id2label = {0: "Very Negative", 1: "Somewhat Negative", 2: "Neutral", 3: "Somewhat Positive", 4: "Very Positive"}
label2id = {v: k for k, v in id2label.items()}
NUM_LABELS = len(id2label)

raw_ds = load_dataset(HF_DATASET_ID)


def format_labels(example):
    if "label" in example:
        val = example["label"]
        if isinstance(val, str):
            return {"label": label2id[val]}
        return {"label": int(val)}
        
    return {"label": int(example["stars"]) - 1}

raw_ds = raw_ds.map(format_labels)

if "test" not in raw_ds:
    raw_ds = raw_ds.cast_column("label", ClassLabel(names=list(id2label.values())))
    dataset = raw_ds["train"].train_test_split(
        test_size=0.2, seed=42, stratify_by_column="label"
    )
else:
    dataset = raw_ds

MODEL_CHECKPOINT = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)

def preprocess_fn(batch):
    return tokenizer(batch["text"], truncation=True, max_length=256)

tokenized_ds = dataset.map(preprocess_fn, batched=True)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_metric.compute(predictions=preds, references=labels)["accuracy"]
    macro_f1 = f1_metric.compute(predictions=preds, references=labels, average="macro")["f1"]
    weighted_f1 = f1_metric.compute(predictions=preds, references=labels, average="weighted")["f1"]
    return {"accuracy": acc, "macro_f1": macro_f1, "weighted_f1": weighted_f1}

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_CHECKPOINT,
    num_labels=NUM_LABELS,
    id2label=id2label,
    label2id=label2id,
)

training_args = TrainingArguments(
    output_dir="./checkpoints",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    num_train_epochs=4,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    push_to_hub=True,
    hub_model_id=HF_MODEL_REPO,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_ds["train"],
    eval_dataset=tokenized_ds["test"],
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()
eval_results = trainer.evaluate()
print("Final Evaluation:", eval_results)

trainer.push_to_hub()
