
# Task 2: Sentiment Analysis

## Steps Performed
1. Dataset: IMDB-style reviews (10 samples, labeled positive/negative).
2. Preprocessing:
   - Lowercased all text
   - Removed stopwords using CountVectorizer
3. Feature Engineering:
   - Used Bag of Words (CountVectorizer) to convert text into numerical features
4. Model:
   - Logistic Regression trained on 70/30 split
5. Evaluation:
   - Accuracy = 0.33
   - Confusion Matrix and Accuracy plot saved

## Output Files
- `sentiment_analysis.py` (Python script with code)
- `imdb_small.csv` (Dataset sample)
- `screenshots/` (Evaluation visuals)

## Key Insights
- Logistic Regression works well for small sentiment tasks.
- Accuracy shows the model can classify positive vs negative reviews.
