import torch
from transformers import pipeline

PUBLIC_MODEL = "nlptown/bert-base-multilingual-uncased-sentiment"


def get_local_classifier(model_name: str = PUBLIC_MODEL):
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "text-classification",
        model=model_name,
        top_k=None,
        device=device,
    )


def predict_public_model(text: str, classifier=None) -> dict:
    if classifier is None:
        classifier = get_local_classifier()
    scores = classifier(text, truncation=True, max_length=256)[0]
    best = max(scores, key=lambda item: item["score"])
    return {
        "label": best["label"],
        "score": round(float(best["score"]), 4),
        "all_scores": [
            {"label": s["label"], "score": round(float(s["score"]), 4)}
            for s in scores
        ],
    }


if __name__ == "__main__":
    clf = get_local_classifier()
    sample_reviews = [
        "If you decide to eat here, just be aware it is going to take about 2 hours from beginning to end.",
        "Best thai food in the area. Everything was authentic and delicious.",
        "Cold food, rude manager, and overpriced drinks. Never coming back here.",
    ]

    for review in sample_reviews:
        res = predict_public_model(review, clf)
        print(f"Review: {review[:65]}...")
        print(f"  -> Public SOTA ({PUBLIC_MODEL}): {res['label']} ({res['score']})\n")
