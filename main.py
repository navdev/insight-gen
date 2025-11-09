import streamlit as st
import threading
import os
import time
import warnings
import shutil

# Supress warnings
warnings.filterwarnings("ignore")

from utils import sentiment_aggregator, visualizer, insight_generator
import scheduler

START_INDEX_PATH = "data/start_index.txt"
RESET_FLAG_PATH = "data/reset_flag.txt"


def background_job():
    scheduler.run_scheduler()


def main():
    st.set_page_config(page_title="Social media sentiment tracker")
    st.markdown("<meta http-equiv='refresh' content='60'>", unsafe_allow_html=True)
    st.title("Social media sentiment analyser")

    if "scheduler_started" not in st.session_state:
        thread = threading.Thread(target=background_job, daemon=True)
        thread.start()
        st.session_state.scheduler_started = True

    # reset logic
    if st.button("Reset all sentiment counts"):
        sentiment_aggregator.save_cumulative_counts(
            {"Positive": 0, "Negative": 0, "Neutral": 0}
        )
        with open(START_INDEX_PATH, "w") as f:
            f.write("0")
        with open(RESET_FLAG_PATH, "w") as f:
            f.write("1")

        st.success(
            "Sentiment counts and batch index have been reset. Refreshing in 2 seconds..."
        )
        time.sleep(2)
        st.markdown("<meta http-equiv='refresh' content='1'>", unsafe_allow_html=True)
        st.stop()

    # Display sentiment metrics
    counts = sentiment_aggregator.load_cumulative_counts()
    st.info("This page auto refreshes every 60 seconds as the batches are processed")

    st.subheader("Sentiment Summary")
    st.markdown(sentiment_aggregator.get_formatted_summary(counts))

    st.subheader("Sentiment Distribution")
    visualizer.show_bar_chart(counts)

    # AI powered summary using Gemini
    st.subheader("AI insight summary")
    with st.spinner("Generating summary using Gemini..."):
        insight = insight_generator.generate_sentiment_insight()
        st.success(insight)


if __name__ == "__main__":
    main()
