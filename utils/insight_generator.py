import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
import pandas as pd

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Kindly set the correct Gemini API key in the environment variable to continue")

client = genai.Client(api_key=api_key)

SYSTEM_INSTRUCTION = """
You are and expert social media analyst. Your task is to analyse the provided raw
tyeet data and extract the insights. Be objective, concise and professional
"""

def generate_sentiment_insight(csv_path : str="data/tweets.csv", max_rows: int=100) -> str:
    """
    Generate the sentiment from the latest tweets
    """

    df = pd.read_csv(csv_path, header=0)
    total_rows = len(df)

    if max_rows > total_rows:
      df_latest_tweets = df
    else:
       df_latest_tweets = df.tail(max_rows)

    tweets = df_latest_tweets["tweet_text"].astype(str)
    tweets_text = '\n'.join(tweets)

    PROMPT = """
    Analyse the following {max_rows} recent tweets and provide a concise, structured report that focus on the core sentiment drivers.

    --TWEET DATA START--
    {tweets_text}
    --TWEET DATA END--

    ##Key insight summary
    [A 3 point summary of overall mood and the single biggest finding along with sentiment trend and key driver]
    """
    response = client.models.generate_content(model="gemini-2.5-flash", 
                                   contents=PROMPT, 
                                   config=types.GenerateContentConfig(
                                       system_instruction=SYSTEM_INSTRUCTION, 
                                       temperature=0))
    if response.text:
       return response.text
    else:
        return "Unable to generate the response"