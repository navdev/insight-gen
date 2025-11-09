import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd

def show_bar_chart(counts):
    """
    Displays bar chart of sentiment count in streamlit
    """

    categories = list(counts.keys())
    values = list(counts.values())

    df = pd.DataFrame({'Category': categories, 'Count': values})

    X = df["Category"]
    Y = df["Count"]
    colors = ['green', 'blue', 'orange']

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.bar(X, Y, color=[colors[categories.index(c)] for c in X])
    ax.set_xlabel('Sentiment Category')
    ax.set_ylabel('Sentiment Count')
    ax.set_title('Tweet Sentiment Analysis')

    st.pyplot(fig)    
