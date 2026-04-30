# Movie Review Sentiment Classification Using Deep Learning

## Team Members
Brian O'Connor (brianoconnor351), Keith Yung (k-yung3)

## Project Description
We developed a deep learning model to classify IMDB movie reviews 
as positive or negative using NLP techniques. We tested three 
architectures (Baseline FC, LSTM, GRU) across 5 configurations 
and evaluated using accuracy and F1 score.

## Dataset
Download the IMDB Dataset CSV from Kaggle:
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

Place it in the project root as: `IMDB Dataset.csv`

## How to Run
1. Install dependencies:
pip install torch torchvision scikit-learn pandas numpy matplotlib

2. Run the classifier:
python movie_sentiment_classifier.py

## Results
| Model           | Test Accuracy | F1 Score |
|-----------------|---------------|----------|
| Baseline Small  | 86.87%        | 0.8686   |
| Baseline Large  | 87.30%        | 0.8756   |
| LSTM Small      | 58.09%        | 0.7006   |
| LSTM Large      | 50.39%        | 0.6701   |
| GRU Small       | 87.69%        | 0.8766   |
