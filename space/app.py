import gradio as gr
from transformers import pipeline

MODEL_ID = "YOUR_USERNAME/bert-base-yelp-sentiment"
classifier = pipeline("text-classification", model=MODEL_ID, top_k=None)


def predict_sentiment(review_text: str):
    if not review_text or not review_text.strip():
        return {}
    predictions = classifier(review_text, truncation=True, max_length=256)[0]
    return {item["label"]: float(item["score"]) for item in predictions}


demo = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(
        lines=5,
        placeholder="Paste a Yelp review here...",
        label="Customer Review",
    ),
    outputs=gr.Label(num_top_classes=5, label="Predicted Sentiment"),
    title="Yelp Review Sentiment Classifier (5-Tier Fine-Tuned BERT)",
    description="Fine-tuned `bert-base-uncased` predicting 5 sentiment tiers on Yelp reviews.",
    examples=[
        ["The food took two hours to come out, though the waitstaff was pleasant."],
        ["Best thai food in the area. Everything was authentic and delicious."],
        ["Cold food, rude manager, and overpriced drinks. Never coming back here."],
    ],
)

if __name__ == "__main__":
    demo.launch()
