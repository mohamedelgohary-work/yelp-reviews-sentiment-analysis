# Yelp 5-Tier Review Sentiment Analysis

End-to-end sentiment classification project on Yelp review text using 5 ordered sentiment tiers:
`0: Very Negative` (1★), `1: Somewhat Negative` (2★), `2: Neutral` (3★), `3: Somewhat Positive` (4★), `4: Very Positive` (5★).

## Project Structure
- `src/train.py` — Fine-tunes `bert-base-uncased` using Hugging Face `Trainer` and pushes weights to the Hub.
- `src/inference_api.py` — Runs predictions with `nlptown/bert-base-multilingual-uncased-sentiment` (using `transformers` locally/in Colab after encountering a `402 Payment Required` response on free-tier hosted HF Inference API calls).
- `src/evaluate_comparison.py` — Evaluates both models on the held-out test split and outputs summary & per-class metrics.
- `space/app.py` — Gradio UI for 5-tier sentiment predictions (run via Colab `share=True` or locally).
- `results/metrics_comparison.md` — Saved benchmark table and metric rationale.

## Quick Run
```bash
pip install -r requirements.txt
python src/train.py
python src/inference_api.py
python src/evaluate_comparison.py
