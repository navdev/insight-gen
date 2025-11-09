import pandas as pd


def load_tweets_batch(csv_path: str, batch_size: int, start_index: int) -> pd.DataFrame:
    """
    Loads tweet from CSV file into the dataframe
    """

    if batch_size <= 0:
        raise ValueError("Batch size must be a positive number")

    if start_index < 0:
        raise ValueError("Start index can't be negative number")

    total_rows = 0
    try:
        total_rows = len(pd.read_csv(csv_path))
    except FileNotFoundError:
        raise FileNotFoundError(f"The csv file wa not found at the path {csv_path}")

    if start_index >= total_rows:
        print(f"Start index {start_index} exceeds total records {total_rows}")
        return pd.DataFrame()

    df = pd.read_csv(
        csv_path,
        skiprows=range(1, start_index + 1),
        nrows=batch_size,
        header=0 if start_index > 0 else "infer",
    )

    print(f"records loaded {start_index} to {start_index + len(df) -1}")
    return df
