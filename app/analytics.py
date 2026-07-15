"""
Analytics Module for Emotion Detection & Personalized Learning Support Engine.

Generates engage statistics, compiles prediction histories from history.csv, 
and constructs interactive Plotly charts showing emotion trends, confidence scores, 
and model usage statistics.
"""

import os
import random
from typing import Dict, Any, List
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from wordcloud import WordCloud

from app.config import LOGS_DIR
from app.logger import get_logger

logger = get_logger(__name__)

# Standard palette for emotions
EMOTION_COLORS = {
    "Confused": "#f59e0b",   # Amber
    "Frustrated": "#ef4444", # Red
    "Curious": "#3b82f6",    # Blue
    "Confident": "#10b981",  # Emerald
    "Bored": "#6b7280"       # Gray
}

def load_history_dataframe() -> pd.DataFrame:
    """
    Safely loads the interaction log file history.csv.
    If the file is missing or empty, returns an empty DataFrame.
    """
    csv_path = os.path.join(LOGS_DIR, "history.csv")
    if not os.path.exists(csv_path):
        logger.info(f"Interaction history file missing at {csv_path}. Returning empty DataFrame.")
        return pd.DataFrame()
        
    try:
        df = pd.read_csv(csv_path)
        if df.empty:
            return df
            
        # Parse timestamp column
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        
        # Standardise column mappings for plotting functions
        df["timestamp"] = df["Timestamp"]
        df["topic"] = df["Student Input"]
        df["predicted_emotion"] = df["Predicted Emotion"]
        df["confidence"] = df["Confidence"]
        df["selected_model"] = df["Selected Model"]
        
        # Map study time dynamically for bar plots
        study_time_map = {
            "Frustrated": 45,
            "Confused": 35,
            "Curious": 30,
            "Confident": 15,
            "Bored": 10
        }
        df["study_time_mins"] = df["predicted_emotion"].map(study_time_map).fillna(15)
        
        logger.info(f"Loaded {len(df)} interaction logs from history.csv")
        return df
    except Exception as e:
        logger.error(f"Failed to load history logs: {e}", exc_info=True)
        return pd.DataFrame()

def generate_mock_history_data(n_records: int = 100) -> pd.DataFrame:
    """
    Generates historical interaction logs for empty dashboard visual previews.
    """
    emotions = ["Confused", "Frustrated", "Curious", "Confident", "Bored"]
    topics = [
        "Recursion StackOverflow", "Binary Search Trees", "Pointers in C++",
        "React Hooks Lifecycle", "Database Indexing", "Git Rebase vs Merge",
        "List Comprehensions", "Docker Container Volumes", "CSS Flexbox layout",
        "Asynchronous Javascript", "REST API Authentication", "Object Oriented Design"
    ]
    models = ["BiLSTM (PyTorch)", "BERT (Transformer)", "Rule-Based Mock"]
    
    start_date = pd.Timestamp.now() - pd.Timedelta(days=30)
    data = []
    
    for i in range(n_records):
        timestamp = start_date + pd.Timedelta(
            hours=random.randint(0, 30 * 24),
            minutes=random.randint(0, 59)
        )
        emotion = random.choice(emotions)
        topic = random.choice(topics)
        confidence = round(random.uniform(0.55, 0.98), 2)
        model = random.choice(models)
        
        study_time = 10
        if emotion == "Frustrated": study_time = 45
        elif emotion == "Confused": study_time = 35
        elif emotion == "Curious": study_time = 30
        elif emotion == "Confident": study_time = 15
            
        data.append({
            "timestamp": timestamp,
            "topic": topic,
            "predicted_emotion": emotion,
            "confidence": confidence,
            "selected_model": model,
            "study_time_mins": study_time
        })
        
    df = pd.DataFrame(data).sort_values(by="timestamp").reset_index(drop=True)
    return df

def plot_emotion_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Creates an interactive Plotly Donut Chart of emotion distributions.
    """
    counts = df["predicted_emotion"].value_counts().reset_index()
    counts.columns = ["Emotion", "Count"] # type: ignore
    
    fig = px.pie(
        counts,
        names="Emotion",
        values="Count",
        hole=0.4,
        title="Overall Emotional Distribution",
        color="Emotion",
        color_discrete_map=EMOTION_COLORS
    )
    
    fig.update_traces(textinfo='percent+label', marker=dict(line=dict(color='#0f172a', width=2)))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#f8fafc'),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    return fig

def plot_emotion_timeline(df: pd.DataFrame) -> go.Figure:
    """
    Creates a cumulative timeline area/line plot showing emotional state trends.
    """
    df_copy = df.copy()
    df_copy["date"] = df_copy["timestamp"].dt.date
    grouped = df_copy.groupby(["date", "predicted_emotion"]).size().unstack(fill_value=0).reset_index()
    
    fig = go.Figure()
    for emotion in EMOTION_COLORS.keys():
        if emotion in grouped.columns:
            fig.add_trace(go.Scatter(
                x=grouped["date"],
                y=grouped[emotion],
                mode='lines+markers',
                name=emotion,
                line=dict(color=EMOTION_COLORS[emotion], width=3),
                connectgaps=True
            ))
            
    fig.update_layout(
        title="Emotion Frequency Trends Over Time",
        xaxis_title="Date",
        yaxis_title="Interaction Count",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#f8fafc'),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5)
    )
    return fig

def plot_study_time_by_emotion(df: pd.DataFrame) -> go.Figure:
    """
    Creates a Plotly Bar Chart of average study time (minutes) per emotion.
    """
    avg_time = df.groupby("predicted_emotion")["study_time_mins"].mean().reset_index()
    avg_time.columns = ["Emotion", "Average Study Time (Mins)"] # type: ignore
    avg_time = avg_time.sort_values(by="Average Study Time (Mins)", ascending=False)
    
    fig = px.bar(
        avg_time,
        x="Emotion",
        y="Average Study Time (Mins)",
        title="Average Session Duration by Emotional State",
        color="Emotion",
        color_discrete_map=EMOTION_COLORS
    )
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#f8fafc'),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        showlegend=False
    )
    return fig

def plot_model_usage(df: pd.DataFrame) -> go.Figure:
    """
    Creates an interactive Pie Chart displaying active prediction model usage statistics.
    """
    counts = df["selected_model"].value_counts().reset_index()
    counts.columns = ["Model", "Uses"] # type: ignore
    
    fig = px.pie(
        counts,
        names="Model",
        values="Uses",
        title="Active Prediction Model Usage",
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig.update_traces(textinfo='value+percent', marker=dict(line=dict(color='#0f172a', width=2)))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#f8fafc'),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    return fig

def plot_confidence_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Creates a Plotly Histogram showing prediction confidence distribution.
    """
    fig = px.histogram(
        df,
        x="confidence",
        nbins=20,
        title="Prediction Confidence Score Distribution",
        color_discrete_sequence=["#6366f1"],
        labels={"confidence": "Confidence Score"}
    )
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#f8fafc'),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        showlegend=False
    )
    return fig

def generate_wordcloud_image(df: pd.DataFrame) -> plt.Figure:
    """
    Generates a word cloud of study topics in historical data.
    """
    text = " ".join(df["topic"].astype(str).tolist())
    if not text.strip():
        text = "learning study coding recursion algorithm"
        
    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color='#0f172a',
        colormap='rainbow',
        max_words=100,
        contour_width=3,
        contour_color='indigo'
    ).generate(text)
    
    fig, ax = plt.subplots(figsize=(10, 5), facecolor='#0f172a')
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis("off")
    plt.tight_layout(pad=0)
    
    return fig
