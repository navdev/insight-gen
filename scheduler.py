import time
import os
from utils import data_loader, sentiment_model, sentiment_aggregator

CSV_PATH = "data/tweets.csv"
START_INDEX_PATH = "data/start_index.txt"
RESET_FLAG_PATH = "data/reset_flag.txt"
BATCH_SIZE = 100


def get_start_index():
    if not os.path.exists(START_INDEX_PATH):
        return 0

    with open(START_INDEX_PATH, "r") as f:
        return int(f.read())


def save_start_index(idx):
    with open(START_INDEX_PATH, "w") as f:
        f.write(str(idx))


def process_batch():
    start_idx = get_start_index()
    df = data_loader.load_tweets_batch(CSV_PATH, BATCH_SIZE, start_idx)

    if df.empty:
        print("No more batches to process")
        return False

    df = sentiment_model.process_batch(df)

    batch_counts = df["sentiment"].value_counts().to_dict()
    sentiment_aggregator.update_cumulative_counts(batch_counts)
    save_start_index(start_idx + BATCH_SIZE)
    print(f"Processed Batch {start_idx  // BATCH_SIZE + 1}")
    return True


def run_scheduler():
    while True:
        # Check the reset flag
        if os.path.exists(RESET_FLAG_PATH):
            print("reser flag detected. Scheduler pausing and restarting from 0")
            os.remove(RESET_FLAG_PATH)
            time.sleep(5)

        success = process_batch()

        if not success:
            break

        time.sleep(60)
