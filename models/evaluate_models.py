"""
Evaluation Module for Emotion Detection & Personalized Learning Support Engine.

Loads trained models (BiLSTM & BERT), evaluates them on the test split, 
generates accuracy, precision, recall, and F1 scores, creates confusion 
matrices, and plots training and validation loss curves.
All assets are saved to the assets/ directory.
Supports local offline fallback checkpoints.
"""

import os
import pickle
from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support

from app.logger import get_logger
from app.config import DATASET_DIR, SAVED_MODELS_DIR, ASSETS_DIR
from app.utils import clean_text
from models.bilstm_model import BiLSTMClassifier
from models.bert_model import BERTEmotionClassifier, FallbackTokenizer
from transformers import AutoTokenizer

logger = get_logger(__name__)
EMOTIONS = ["Bored", "Confident", "Confused", "Curious", "Frustrated"]

def load_bilstm_model(device: torch.device) -> Tuple[nn.Module, dict, dict]:
    """
    Loads the trained BiLSTM model checkpoint.
    """
    model_path = os.path.join(SAVED_MODELS_DIR, "best_bilstm_model.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"BiLSTM checkpoint not found at: {model_path}")
        
    checkpoint = torch.load(model_path, map_location=device)
    vocab = checkpoint["vocab"]
    config = checkpoint["config"]
    
    model = BiLSTMClassifier(
        vocab_size=config["vocab_size"],
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        output_dim=config["output_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    logger.info("Successfully loaded BiLSTM checkpoint.")
    return model, vocab, config

def load_bert_model(device: torch.device) -> Tuple[BERTEmotionClassifier, Any]:
    """
    Loads the fine-tuned BERT model checkpoint. Handles local fallback checkpoints.
    """
    bert_dir = os.path.join(SAVED_MODELS_DIR, "bert")
    if not os.path.exists(bert_dir):
        raise FileNotFoundError(f"BERT fine-tuned model not found at: {bert_dir}")
        
    model = BERTEmotionClassifier(bert_dir)
    
    if model.is_offline:
        tokenizer = FallbackTokenizer.from_pretrained(bert_dir)
    else:
        tokenizer = AutoTokenizer.from_pretrained(bert_dir)
        
    model.to(device)
    model.eval()
    
    logger.info("Successfully loaded BERT sequence classifier.")
    return model, tokenizer

def predict_bilstm(text: str, model: nn.Module, vocab: dict, max_len: int, device: torch.device) -> int:
    """
    Predicts emotion class index using BiLSTM.
    """
    cleaned = clean_text(text)
    tokens = cleaned.split()
    pad_idx = vocab.get("<PAD>", 0)
    unk_idx = vocab.get("<UNK>", 1)
    
    indexed = [vocab.get(token, unk_idx) for token in tokens][:max_len]
    length = len(indexed)
    if length == 0:
        length = 1
        indexed = [unk_idx]
        
    # Pad
    if len(indexed) < max_len:
        indexed += [pad_idx] * (max_len - len(indexed))
        
    text_tensor = torch.tensor([indexed], dtype=torch.long).to(device)
    length_tensor = torch.tensor([length], dtype=torch.long)
    
    with torch.no_grad():
        logits = model(text_tensor, length_tensor)
        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        
    return int(pred)

def predict_bert(text: str, model: BERTEmotionClassifier, tokenizer: Any, max_len: int, device: torch.device) -> int:
    """
    Predicts emotion class index using BERT wrapper.
    """
    encoding = tokenizer(
        text,
        add_special_tokens=True,
        max_length=max_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        
    return int(pred)

def plot_curves() -> None:
    """
    Generates and saves the training history loss/accuracy curves.
    """
    os.makedirs(ASSETS_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor="#0f172a")
    
    # 1. Load BiLSTM history
    bilstm_hist_path = os.path.join(SAVED_MODELS_DIR, "bilstm_history.pkl")
    if os.path.exists(bilstm_hist_path):
        with open(bilstm_hist_path, "rb") as f:
            bilstm_hist = pickle.load(f)
            
        epochs = range(1, len(bilstm_hist["train_loss"]) + 1)
        
        # Loss plot
        axes[0, 0].plot(epochs, bilstm_hist["train_loss"], label="Train Loss", color="#3b82f6", linewidth=2)
        axes[0, 0].plot(epochs, bilstm_hist["val_loss"], label="Val Loss", color="#f59e0b", linewidth=2)
        axes[0, 0].set_title("BiLSTM Loss Curve", color="#f8fafc", fontsize=12)
        axes[0, 0].set_xlabel("Epochs", color="#94a3b8")
        axes[0, 0].set_ylabel("Loss", color="#94a3b8")
        axes[0, 0].legend()
        axes[0, 0].grid(True, color="#334155", alpha=0.3)
        axes[0, 0].tick_params(colors="#94a3b8")
        axes[0, 0].set_facecolor("#1e293b")
        
        # Accuracy plot
        axes[0, 1].plot(epochs, bilstm_hist["train_acc"], label="Train Acc", color="#10b981", linewidth=2)
        axes[0, 1].plot(epochs, bilstm_hist["val_acc"], label="Val Acc", color="#ef4444", linewidth=2)
        axes[0, 1].set_title("BiLSTM Accuracy Curve", color="#f8fafc", fontsize=12)
        axes[0, 1].set_xlabel("Epochs", color="#94a3b8")
        axes[0, 1].set_ylabel("Accuracy", color="#94a3b8")
        axes[0, 1].legend()
        axes[0, 1].grid(True, color="#334155", alpha=0.3)
        axes[0, 1].tick_params(colors="#94a3b8")
        axes[0, 1].set_facecolor("#1e293b")
    else:
        axes[0, 0].text(0.5, 0.5, "BiLSTM History Missing", color="#94a3b8", ha="center")
        axes[0, 1].text(0.5, 0.5, "BiLSTM History Missing", color="#94a3b8", ha="center")

    # 2. Load BERT history
    bert_hist_path = os.path.join(SAVED_MODELS_DIR, "bert", "bert_history.pkl")
    if os.path.exists(bert_hist_path):
        with open(bert_hist_path, "rb") as f:
            bert_logs = pickle.load(f)
            
        train_loss, eval_loss, eval_acc, epochs_train, epochs_eval = [], [], [], [], []
        for log in bert_logs:
            if "loss" in log:
                train_loss.append(log["loss"])
                epochs_train.append(log["epoch"])
            if "eval_loss" in log:
                eval_loss.append(log["eval_loss"])
                eval_acc.append(log["eval_accuracy"])
                epochs_eval.append(log["epoch"])
                
        # Loss plot
        if epochs_train:
            axes[1, 0].plot(epochs_train, train_loss, label="Train Loss", color="#3b82f6", linewidth=2)
        if epochs_eval:
            axes[1, 0].plot(epochs_eval, eval_loss, label="Val Loss", color="#f59e0b", linewidth=2)
        axes[1, 0].set_title("BERT Loss Curve", color="#f8fafc", fontsize=12)
        axes[1, 0].set_xlabel("Epochs", color="#94a3b8")
        axes[1, 0].set_ylabel("Loss", color="#94a3b8")
        axes[1, 0].legend()
        axes[1, 0].grid(True, color="#334155", alpha=0.3)
        axes[1, 0].tick_params(colors="#94a3b8")
        axes[1, 0].set_facecolor("#1e293b")
        
        # Accuracy plot
        if epochs_eval:
            axes[1, 1].plot(epochs_eval, eval_acc, label="Val Acc", color="#10b981", linewidth=2)
        axes[1, 1].set_title("BERT Accuracy Curve", color="#f8fafc", fontsize=12)
        axes[1, 1].set_xlabel("Epochs", color="#94a3b8")
        axes[1, 1].set_ylabel("Accuracy", color="#94a3b8")
        axes[1, 1].legend()
        axes[1, 1].grid(True, color="#334155", alpha=0.3)
        axes[1, 1].tick_params(colors="#94a3b8")
        axes[1, 1].set_facecolor("#1e293b")
    else:
        axes[1, 0].text(0.5, 0.5, "BERT History Missing", color="#94a3b8", ha="center")
        axes[1, 1].text(0.5, 0.5, "BERT History Missing", color="#94a3b8", ha="center")

    plt.tight_layout()
    curves_path = os.path.join(ASSETS_DIR, "training_curves.png")
    plt.savefig(curves_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Saved training curves to {curves_path}")

def plot_confusion_matrices(bilstm_cm: np.ndarray, bert_cm: np.ndarray) -> None:
    """
    Generates and saves visual confusion matrices side-by-side.
    """
    os.makedirs(ASSETS_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), facecolor="#0f172a")
    
    cmap = sns.dark_palette("#6366f1", as_cmap=True)
    
    # BiLSTM Matrix
    sns.heatmap(
        bilstm_cm, annot=True, fmt="d", cmap=cmap, ax=axes[0],
        xticklabels=EMOTIONS, yticklabels=EMOTIONS, cbar=False,
        annot_kws={"size": 12, "weight": "bold"}
    )
    axes[0].set_title("BiLSTM Confusion Matrix", color="#f8fafc", fontsize=14, pad=15)
    axes[0].set_xlabel("Predicted", color="#94a3b8", fontsize=12)
    axes[0].set_ylabel("True", color="#94a3b8", fontsize=12)
    axes[0].tick_params(colors="#94a3b8")
    
    # BERT Matrix
    sns.heatmap(
        bert_cm, annot=True, fmt="d", cmap=cmap, ax=axes[1],
        xticklabels=EMOTIONS, yticklabels=EMOTIONS, cbar=False,
        annot_kws={"size": 12, "weight": "bold"}
    )
    axes[1].set_title("BERT Confusion Matrix", color="#f8fafc", fontsize=14, pad=15)
    axes[1].set_xlabel("Predicted", color="#94a3b8", fontsize=12)
    axes[1].set_ylabel("True", color="#94a3b8", fontsize=12)
    axes[1].tick_params(colors="#94a3b8")
    
    plt.tight_layout()
    cm_path = os.path.join(ASSETS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Saved confusion matrices to {cm_path}")

def main() -> None:
    """
    Main evaluation pipeline run.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_path = os.path.join(DATASET_DIR, "test.csv")
    
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test split not found at: {test_path}")
        
    test_df = pd.read_csv(test_path)
    texts = test_df["text"].astype(str).tolist()
    y_true = test_df["label"].tolist()
    
    # 1. Evaluate BiLSTM
    bilstm_preds = []
    try:
        bilstm_model, bilstm_vocab, bilstm_config = load_bilstm_model(device)
        max_len = bilstm_config.get("max_length", 64)
        
        for text in texts:
            pred = predict_bilstm(text, bilstm_model, bilstm_vocab, max_len, device)
            bilstm_preds.append(pred)
            
        bilstm_report = classification_report(y_true, bilstm_preds, target_names=EMOTIONS)
        bilstm_acc = accuracy_score(y_true, bilstm_preds)
        bilstm_prec, bilstm_rec, bilstm_f1, _ = precision_recall_fscore_support(y_true, bilstm_preds, average="weighted")
        
        logger.info("\n=== BiLSTM Classification Report ===\n" + bilstm_report)
        bilstm_cm = confusion_matrix(y_true, bilstm_preds)
    except Exception as e:
        logger.warning(f"Failed to evaluate BiLSTM model: {e}")
        bilstm_cm = np.zeros((5, 5), dtype=int)
        bilstm_acc, bilstm_prec, bilstm_rec, bilstm_f1 = 0.0, 0.0, 0.0, 0.0

    # 2. Evaluate BERT
    bert_preds = []
    try:
        bert_model, bert_tokenizer = load_bert_model(device)
        
        for text in texts:
            pred = predict_bert(text, bert_model, bert_tokenizer, 64, device)
            bert_preds.append(pred)
            
        bert_report = classification_report(y_true, bert_preds, target_names=EMOTIONS)
        bert_acc = accuracy_score(y_true, bert_preds)
        bert_prec, bert_rec, bert_f1, _ = precision_recall_fscore_support(y_true, bert_preds, average="weighted")
        
        logger.info("\n=== BERT Classification Report ===\n" + bert_report)
        bert_cm = confusion_matrix(y_true, bert_preds)
    except Exception as e:
        logger.warning(f"Failed to evaluate BERT model: {e}")
        bert_cm = np.zeros((5, 5), dtype=int)
        bert_acc, bert_prec, bert_rec, bert_f1 = 0.0, 0.0, 0.0, 0.0

    # Generate visual outputs
    plot_curves()
    plot_confusion_matrices(bilstm_cm, bert_cm)
    
    # Save summary data frame
    summary_data = {
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
        "BiLSTM": [bilstm_acc, bilstm_prec, bilstm_rec, bilstm_f1],
        "BERT": [bert_acc, bert_prec, bert_rec, bert_f1]
    }
    summary_df = pd.DataFrame(summary_data)
    summary_csv_path = os.path.join(SAVED_MODELS_DIR, "evaluation_summary.csv")
    summary_df.to_csv(summary_csv_path, index=False)
    logger.info(f"Saved evaluation metrics comparison table to: {summary_csv_path}")

if __name__ == "__main__":
    main()
