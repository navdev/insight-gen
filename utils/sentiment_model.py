from transformers import pipeline
import pandas as pd

sentiment_pipeline = pipeline("sentiment-analysis", #type: ignore
                              model="distilbert-base-uncased-finetuned-sst-2-english") 

CONFIDENCE_THRESHHOLD = 0.65 #65% for neutral classification

def analyse_sentiment(text: str) -> str:
    """
    Analyse sentiment of a single tweet
    
    Returns:
        str: One of 'Positive', 'Negative' or 'Neutral'
    """
    sentiment_result = 'Neutral'
    result = sentiment_pipeline(text, truncation=True, max_length=512)
    sentiment_with_score = result[0]

    if sentiment_with_score['label'] == 'NEGATIVE':
        sentiment_result = 'Negative'
    
    if sentiment_with_score['label'] == 'POSITIVE':
        sentiment_result = 'Positive'
    
    if sentiment_result == 'Negative' and sentiment_with_score['score'] < CONFIDENCE_THRESHHOLD:
        sentiment_result = 'Neutral'

    if sentiment_result == 'Positive' and sentiment_with_score['score'] < CONFIDENCE_THRESHHOLD:
        sentiment_result = 'Neutral'
    

    return sentiment_result


def process_batch(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply sentiment analysis to all rows in a dataframe
    """
    df[['sentiment']] = df['tweet_text'].apply(lambda x: pd.Series(analyse_sentiment(x)))
    return df