# Customer Voice AI

An interactive Python dashboard that analyzes customer review text and summarizes sentiment patterns.

## Features
- Upload your own CSV or try the included sample dataset
- Positive, Neutral, and Negative sentiment classification
- Sentiment distribution and category-level charts
- Search and filter customer reviews
- Suggested areas to investigate
- Download analyzed CSV and a text summary

## Run locally

Python 3.9+ recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## CSV format

Your CSV must contain a review-text column. Accepted names: `review`, `text`, `feedback`, `comment`, or `customer_review`.

Optional columns: `category`, `product`, `date`.

## Sentiment method and limitations

This version uses VADER, a lightweight English sentiment lexicon. Compound scores are classified as:
- >= 0.05: Positive
- <= -0.05: Negative
- Between: Neutral

This is a baseline NLP method, not an LLM. It may misclassify sarcasm, context, mixed-language text, and domain-specific expressions. Use outputs as decision-support signals and manually review important feedback.

## Privacy

The app has no database and does not intentionally persist uploaded files. If deployed publicly, follow the hosting provider's data-handling terms and avoid uploading confidential customer data.

## Roadmap
- [x] CSV upload and sample dataset
- [x] Sentiment scoring and charts
- [x] Review search and filters
- [x] Export analyzed data
- [ ] Transformer-based sentiment model
- [ ] Aspect-based sentiment and topic clustering
- [ ] Multilingual support
- [ ] Automated tests

## Skills
Python · Pandas · NLP · Sentiment Analysis · Data Visualization · Streamlit
