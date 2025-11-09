import json
import os

COUNTS_PATH = "data/cumulative_counts.json"


def load_cumulative_counts():
    """
    Loads the existiong cumulative sentiment counts from a JSON file
    """
    if not os.path.exists(COUNTS_PATH):
        return {}

    with open(COUNTS_PATH, "r") as file:
        result = json.load(file)

    return result


def save_cumulative_counts(counts):
    """
    Saves the cumulative sentiment counts to a json file
    """

    with open(COUNTS_PATH, "w") as file:
        json.dump(counts, file)


def update_cumulative_counts(batch_counts):
    """
    Updates stored cumulative counts with new batch counts
    """

    if not os.path.exists(COUNTS_PATH):
        print(f"No file was found at path {COUNTS_PATH}. Creating a new one")
        save_cumulative_counts({"Positive": 0, "Negative": 0, "Neutral": 0})

    with open(COUNTS_PATH, "r") as file:
        result = json.load(file)

    keys = list(batch_counts.keys())

    for key in keys:
        result[key] = result[key] + batch_counts[key]

    with open(COUNTS_PATH, "w") as file:
        json.dump(result, file)


def get_formatted_summary(counts):
    """
    Returns a formatted summary as string for display
    """
    try:
        with open(COUNTS_PATH, "r") as file:
            result = json.load(file)

        return f"Positive: {result['Positive']} | Negative: {result['Negative']} | Neutral: {result['Neutral']}"
    except FileNotFoundError:
        print(f"File {COUNTS_PATH} was not found")
    return ""
