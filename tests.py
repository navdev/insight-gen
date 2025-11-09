import pytest
import importlib
import pandas as pd
from unittest.mock import patch
import json

def test_sentiment_model_logic():
    model = importlib.import_module("utils.sentiment_model")

    #Single tweet
    result = model.analyse_sentiment("The service was amazing and prompt!")
    assert result in ["Positive", "negative", "Neutral"], "Invalid sentiment classification"

    #Batch processing

    df = pd.DataFrame({"tweet_text": ["Absolutely loved it", "Terrible experience", "It was okay"]})
    result_df = model.process_batch(df.copy())
    assert "sentiment" in result_df.columns, "Sentiment column not added"
    assert len(result_df) == 3, "DataFrame length mismatch"
    assert all(sent in ["Positive", "Negative", "Neutral"] for sent in result_df["sentiment"]), "Some sentiment are not valid classes"


def test_generate_sentiment_insight():
    module = importlib.import_module("utils.insight_generator")

    #Patch gemini output
    with patch("utils.insight_generator.client.models.generate_content") as mock_gen:
        mock_gen.return_value.text = "* Most users were happy\n* Some issues with delivery\n* Neutral on price"
        result = module.generate_sentiment_insight("data/tweets.csv", max_rows=5)

        #Ensure correct output
        assert isinstance(result, str), "Output is not a string"

def test_update_and_format_counts(tmp_path):
    module = importlib.import_module("utils.sentiment_aggregator")

    #Patch COUNTS_PATH to use temporary file
    test_counts_path = tmp_path / "counts.json"
    module.COUNTS_PATH = str(test_counts_path) # type: ignore

    #Step 1: Save empty counts and update
    module.save_cumulative_counts({'Positive': 0, 'Negative': 0, 'Neutral': 0})
    module.update_cumulative_counts({'Positive': 3, 'Negative': 2})

    #Step 2: Load and check updates
    updated = module.load_cumulative_counts()
    assert updated['Positive'] == 3, 'Positive count did not update correctly'
    assert updated['Negative'] == 2, 'Negative count did not update correctly'
    assert updated['Neutral'] == 0, 'Neutral count missing or incorrect'

    #Step 3: Summary format check
    summary = module.get_formatted_summary(updated)
    assert 'Positive: 3' in summary and 'Negative: 2' in summary, 'Formatted summary incorrect'