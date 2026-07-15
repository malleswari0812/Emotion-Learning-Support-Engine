"""
Dataset Preparation Module for Emotion Detection & Personalized Learning Support Engine.

Downloads the Google GoEmotions dataset from Hugging Face datasets if available.
If Hugging Face is unavailable or there is no internet connectivity, it falls back
to synthesizing a high-quality dataset of student queries for the 5 target emotions.
"""

import os
import re
import random
import pandas as pd
from sklearn.model_selection import train_test_split
from app.config import DATASET_DIR
from app.logger import get_logger
from app.utils import clean_text

logger = get_logger(__name__)

# Label mapping for our 5 classes
EMOTIONS = ["Bored", "Confident", "Confused", "Curious", "Frustrated"]
EMOTION_TO_LABEL = {emotion: i for i, emotion in enumerate(EMOTIONS)}
LABEL_TO_EMOTION = {i: emotion for i, emotion in enumerate(EMOTIONS)}

# Synthetic dataset generator templates for student queries
TEMPLATE_QUERIES = {
    "Confused": [
        "I am unable to understand how {topic} works.",
        "Could you explain {topic} again? I am confused by the syntax.",
        "I don't get the difference between {topic_part1} and {topic_part2}.",
        "What does this error message mean in {topic}? I am totally lost.",
        "The textbook explanation of {topic} makes no sense to me.",
        "How does {topic} actually execute? The flow is not clear.",
        "I am struggling to grasp the core concepts of {topic}.",
        "Can someone explain the logic behind {topic} in simple terms?",
        "I am completely stuck on {topic} homework. I don't know where to start.",
        "What is the base case in {topic}? It is confusing."
    ],
    "Frustrated": [
        "I've been trying to debug this {topic} code for hours and it's still broken!",
        "Why is {topic} so incredibly difficult? I hate this error!",
        "This segmentation fault in {topic} is driving me crazy! Nothing works.",
        "I am so frustrated with {topic}! The documentation is useless.",
        "My code compiles but it outputs the wrong answers. This is so annoying!",
        "I want to give up on learning {topic}. It is impossible to solve.",
        "I keep getting the same index out of bounds bug in {topic}. Help!",
        "This code behaves randomly! I have spent the whole night on {topic} and solved nothing.",
        "I hate dealing with {topic} memory management. It's a total mess.",
        "Nothing makes sense! I've rewritten this {topic} function three times already."
    ],
    "Curious": [
        "I want to explore how {topic} is implemented under the hood.",
        "How does the compiler optimize {topic}? Is there a performance trick?",
        "I wonder if we can use {topic} to build a real-time game engine?",
        "Could you show me advanced applications of {topic} in machine learning?",
        "I am curious about the history of {topic} and who invented it.",
        "How does {topic} handle memory allocation behind the scenes?",
        "Is there a way to solve this {topic} problem using a faster algorithm?",
        "I'd love to learn more about the mathematics behind {topic} design.",
        "What is the time complexity difference between {topic_part1} and {topic_part2}?",
        "How do top engineers scale {topic} in production environments?"
    ],
    "Confident": [
        "I fully understand {topic} now. It's actually quite simple!",
        "I successfully solved the advanced {topic} challenge in record time.",
        "I can explain {topic} to anyone. The logic is very clear to me.",
        "This {topic} homework was easy! I finished it in ten minutes.",
        "I know exactly how to optimize this {topic} algorithm for O(N) run time.",
        "Pointers and {topic} are second nature to me. No issues at all.",
        "I wrote a clean, bug-free implementation of {topic} on my first try.",
        "I feel confident about my upcoming exam on {topic}.",
        "I have mastered the concepts of {topic} and am ready for the next level.",
        "This implementation of {topic} is highly robust and handles all edge cases."
    ],
    "Bored": [
        "This lecture on {topic} is so slow and boring.",
        "I already know how {topic} works. This is an uninteresting waste of time.",
        "Why do we need to learn {topic}? It feels so irrelevant to real life.",
        "I am tired of doing these basic {topic} coding exercises over and over.",
        "This video explanation of {topic} is putting me to sleep.",
        "Is there anything more exciting than basic {topic} tutorials?",
        "I am completely distracted and cannot focus on this {topic} reading.",
        "This is too easy and repetitive. I'm bored with {topic}.",
        "Just copying code for {topic} is uninspiring. I want to build actual apps.",
        "I am zoning out during the {topic} slides. There is no challenge here."
    ]
}

TOPICS = [
    "recursion", "binary search", "memory pointers", "linked lists", "object-oriented programming",
    "SQL database joins", "Docker containers", "REST APIs", "Git merge conflicts", "dynamic programming",
    "matrix multiplication", "sorting algorithms", "binary trees", "hash tables", "graph traversal",
    "regular expressions", "list comprehensions", "neural network layers", "asynchronous loops", "HTML layouts"
]

TOPICS_PAIRS = [
    ("recursion", "iteration"),
    ("arrays", "linked lists"),
    ("deep copy", "shallow copy"),
    ("classes", "interfaces"),
    ("stack", "queue"),
    ("GET requests", "POST requests"),
    ("SQL", "NoSQL"),
    ("CPU execution", "GPU execution")
]

def synthesize_dataset(samples_per_emotion: int = 250) -> pd.DataFrame:
    """
    Generates a high-quality synthetic student learning query dataset.

    Args:
        samples_per_emotion (int): Number of rows to generate per class.

    Returns:
        pd.DataFrame: DataFrame containing 'text', 'emotion', and 'label'.
    """
    logger.info(f"Synthesizing student query dataset with {samples_per_emotion} samples per emotion...")
    data = []
    
    for emotion, templates in TEMPLATE_QUERIES.items():
        label = EMOTION_TO_LABEL[emotion]
        for _ in range(samples_per_emotion):
            template = random.choice(templates)
            
            # Fill templates with random topics
            if "{topic_part1}" in template and "{topic_part2}" in template:
                pair = random.choice(TOPICS_PAIRS)
                text = template.format(topic_part1=pair[0], topic_part2=pair[1])
            else:
                topic = random.choice(TOPICS)
                text = template.format(topic=topic)
                
            # Add small random perturbations (variations in punctuation or capitalization)
            if random.random() > 0.8:
                text = text.upper() if random.random() > 0.9 else text + " Please help."
            elif random.random() > 0.8:
                text = text.rstrip(".") + "!!!"
                
            data.append({
                "text": text,
                "emotion": emotion,
                "label": label
            })
            
    df = pd.DataFrame(data)
    # Shuffle dataset
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df

def download_and_map_goemotions() -> pd.DataFrame:
    """
    Downloads GoEmotions from Hugging Face and filters/maps it to the 5 target classes.

    Returns:
        pd.DataFrame: Mapped GoEmotions dataset.
    """
    try:
        from datasets import load_dataset
        logger.info("Downloading go_emotions dataset from Hugging Face Hub...")
        
        # Load simplified GoEmotions
        dataset = load_dataset("go_emotions", "simplified", split="train")
        df_raw = pd.DataFrame(dataset)
        
        # GoEmotions label translation:
        # confusion -> Confused (label 7)
        # annoyance (2), anger (1), disappointment (9), frustration (23) -> Frustrated
        # curiosity (11) -> Curious
        # boredom (4) -> Bored
        # optimism (20), pride (21), approval (3) -> Confident
        
        mapped_data = []
        for _, row in df_raw.iterrows():
            text = row["text"]
            labels = row["labels"]
            
            mapped_emotion = None
            for label in labels:
                if label == 7:
                    mapped_emotion = "Confused"
                elif label in [1, 2, 9, 23]:
                    mapped_emotion = "Frustrated"
                elif label == 11:
                    mapped_emotion = "Curious"
                elif label == 4:
                    mapped_emotion = "Bored"
                elif label in [3, 20, 21]:
                    mapped_emotion = "Confident"
            
            if mapped_emotion:
                mapped_data.append({
                    "text": text,
                    "emotion": mapped_emotion,
                    "label": EMOTION_TO_LABEL[mapped_emotion]
                })
                
        df = pd.DataFrame(mapped_data)
        logger.info(f"Successfully processed {len(df)} mapped GoEmotions samples.")
        return df
    except Exception as e:
        logger.warning(f"Failed to load GoEmotions from Hugging Face: {e}. Falling back to synthesis.")
        raise e

def main() -> None:
    """
    Prepares dataset split, cleans texts, maps labels, and saves CSVs.
    """
    logger.info("Beginning dataset preparation stage.")
    os.makedirs(DATASET_DIR, exist_ok=True)
    
    # Try downloading go_emotions, fallback to synthesis
    try:
        df = download_and_map_goemotions()
        # Ensure we have enough samples of rare classes
        for emotion in EMOTIONS:
            count = len(df[df["emotion"] == emotion])
            if count < 100:
                logger.info(f"Emotion '{emotion}' has only {count} samples in GoEmotions. Injecting synthetic data.")
                df_synth = synthesize_dataset(samples_per_emotion=150)
                df = pd.concat([df, df_synth], ignore_index=True)
                break
    except Exception:
        # Generate 1500 total balanced samples
        df = synthesize_dataset(samples_per_emotion=300)

    # Preprocessing
    logger.info("Preprocessing text sequences...")
    df = df.dropna(subset=["text"])
    
    # Clean text using app.utils clean_text function
    df["cleaned_text"] = df["text"].apply(lambda x: clean_text(x, lower=True, remove_special=True))
    
    # Filter empty texts
    df = df[df["cleaned_text"].str.strip() != ""]
    
    # Split into train (70%), validation (15%), test (15%)
    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42, stratify=df["label"])
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df["label"])
    
    # Print statistics
    logger.info("Dataset statistics:")
    logger.info(f"Train split size: {len(train_df)}")
    logger.info(f"Val split size: {len(val_df)}")
    logger.info(f"Test split size: {len(test_df)}")
    
    logger.info("Emotion label distributions in training set:")
    for label_idx, emotion in LABEL_TO_EMOTION.items():
        count = len(train_df[train_df["label"] == label_idx])
        logger.info(f"  - {emotion}: {count} samples ({count/len(train_df)*100:.1f}%)")

    # Save to CSV
    train_path = os.path.join(DATASET_DIR, "train.csv")
    val_path = os.path.join(DATASET_DIR, "val.csv")
    test_path = os.path.join(DATASET_DIR, "test.csv")
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    logger.info(f"Datasets successfully exported to {DATASET_DIR}")

if __name__ == "__main__":
    main()
