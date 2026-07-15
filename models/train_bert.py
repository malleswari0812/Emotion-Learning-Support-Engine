"""
BERT Fine-Tuning Pipeline for Emotion Detection & Personalized Learning Support Engine.

Fine-tunes the bert-base-uncased transformer model using HuggingFace's Trainer API
on the 5 learning emotions. Saves the final model and tokenizer for inference.
Handles offline connectivity fallbacks gracefully by running a custom local training 
loop to avoid HuggingFace Trainer compatability issues.
"""

import os
import argparse
import pickle
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, Trainer, TrainingArguments, EvalPrediction

from app.logger import get_logger
from models.bert_model import BERTEmotionClassifier, FallbackTokenizer, check_huggingface_online

logger = get_logger(__name__)

class HuggingFaceEmotionDataset(Dataset):
    """
    HuggingFace-compatible dataset wrapper. Supports both standard HF tokenizers and FallbackTokenizer.
    """

    def __init__(self, texts: list, labels: list, tokenizer: AutoTokenizer, max_len: int = 128) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]
        
        if isinstance(input_ids, torch.Tensor) and input_ids.dim() > 1:
            input_ids = input_ids.squeeze(0)
        if isinstance(attention_mask, torch.Tensor) and attention_mask.dim() > 1:
            attention_mask = attention_mask.squeeze(0)
            
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor(label, dtype=torch.long)
        }

def compute_metrics(eval_pred: EvalPrediction) -> Dict[str, float]:
    """
    Computes evaluation metrics (Accuracy, F1, Precision, Recall).
    """
    logits, labels = eval_pred.predictions
    predictions = np.argmax(logits, axis=-1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="weighted")
    acc = accuracy_score(labels, predictions)
    
    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall
    }

def train_bert_offline(
    model_wrapper: BERTEmotionClassifier,
    train_dataset: HuggingFaceEmotionDataset,
    val_dataset: HuggingFaceEmotionDataset,
    args: argparse.Namespace,
    device: torch.device
) -> List[Dict[str, Any]]:
    """
    Runs a simple PyTorch training loop for the fallback model to prevent HF Trainer quirks.
    """
    logger.info("Executing custom local PyTorch training loop for Fallback BERT model.")
    
    # Create Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    model = model_wrapper.bert
    model.to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    
    history_logs = []
    
    for epoch in range(int(args.epochs)):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
        avg_train_loss = train_loss / len(train_loader)
        history_logs.append({"loss": avg_train_loss, "epoch": float(epoch + 1)})
        
        # Validation
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                val_loss += outputs.loss.item()
                
                preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())
                
        avg_val_loss = val_loss / len(val_loader)
        val_acc = accuracy_score(all_labels, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average="weighted")
        
        logger.info(
            f"Epoch {epoch+1:02d} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} Acc: {val_acc*100:.2f}% F1: {f1*100:.2f}%"
        )
        
        history_logs.append({
            "eval_loss": avg_val_loss,
            "eval_accuracy": val_acc,
            "eval_f1": f1,
            "eval_precision": precision,
            "eval_recall": recall,
            "epoch": float(epoch + 1)
        })
        
    return history_logs

def main(args: argparse.Namespace) -> None:
    """
    Runs the BERT model training pipeline.
    """
    logger.info("Initializing BERT Model Fine-Tuning Script")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using compute hardware: {device}")
    
    if not os.path.exists(args.train_path) or not os.path.exists(args.val_path):
        logger.error("Dataset files missing. Run download_dataset.py first.")
        raise FileNotFoundError("Training or validation dataset not found.")

    # Load dataset
    train_df = pd.read_csv(args.train_path)
    val_df = pd.read_csv(args.val_path)
    
    train_texts = train_df["text"].astype(str).tolist()
    train_labels = train_df["label"].tolist()
    
    val_texts = val_df["text"].astype(str).tolist()
    val_labels = val_df["label"].tolist()
    
    logger.info(f"Loaded {len(train_texts)} train and {len(val_texts)} validation samples.")

    # Fast offline check for huggingface
    is_online = check_huggingface_online()
    
    # Initialize tokenizer from pretrained checkpoint or fallback
    if is_online:
        try:
            logger.info(f"Attempting to load tokenizer: {args.model_name}")
            tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        except Exception as e:
            logger.warning(f"Could not load HuggingFace Tokenizer online: {e}. Loading local FallbackTokenizer.")
            tokenizer = FallbackTokenizer()
    else:
        logger.warning("HuggingFace Hub is offline. Instantiating FallbackTokenizer directly.")
        tokenizer = FallbackTokenizer()
    
    # Wrap datasets
    train_dataset = HuggingFaceEmotionDataset(train_texts, train_labels, tokenizer, max_len=args.max_length)
    val_dataset = HuggingFaceEmotionDataset(val_texts, val_labels, tokenizer, max_len=args.max_length)
    
    # Load Model Wrapper (implicitly loads HF or local Fallback model)
    model_wrapper = BERTEmotionClassifier(
        model_name_or_path=args.model_name,
        num_classes=args.num_classes,
        dropout=args.dropout
    )
    
    # Split training logic based on online/offline status
    if model_wrapper.is_offline:
        history_logs = train_bert_offline(model_wrapper, train_dataset, val_dataset, args, device)
    else:
        # Define HuggingFace TrainingArguments (supports both eval_strategy and evaluation_strategy)
        try:
            training_args = TrainingArguments(
                output_dir=args.save_dir,
                num_train_epochs=args.epochs,
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=args.batch_size,
                eval_strategy="epoch",
                save_strategy="epoch",
                learning_rate=args.lr,
                weight_decay=0.01,
                logging_dir=os.path.join(args.save_dir, "logs"),
                logging_steps=10,
                load_best_model_at_end=True,
                metric_for_best_model="eval_f1",
                greater_is_better=True,
                report_to="none"
            )
        except TypeError:
            training_args = TrainingArguments(
                output_dir=args.save_dir,
                num_train_epochs=args.epochs,
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=args.batch_size,
                evaluation_strategy="epoch",
                save_strategy="epoch",
                learning_rate=args.lr,
                weight_decay=0.01,
                logging_dir=os.path.join(args.save_dir, "logs"),
                logging_steps=10,
                load_best_model_at_end=True,
                metric_for_best_model="eval_f1",
                greater_is_better=True,
                report_to="none"
            )
        
        # Initialize HF Trainer
        trainer = Trainer(
            model=model_wrapper.bert,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=compute_metrics
        )
        
        # Train
        logger.info("Starting training loop using HuggingFace Trainer")
        trainer.train()
        history_logs = trainer.state.log_history
    
    # Save best model configurations and tokenizers
    model_wrapper.save_pretrained(args.save_dir)
    tokenizer.save_pretrained(args.save_dir)
    
    # Save training state/logs as history for curve plotting
    history_path = os.path.join(args.save_dir, "bert_history.pkl")
    with open(history_path, "wb") as f:
        pickle.dump(history_logs, f)
        
    logger.info(f"Model and Tokenizer exported to: {args.save_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BERT Transformer Fine-Tuner")
    parser.add_argument("--train_path", type=str, default="data/dataset/train.csv", help="Path to train CSV")
    parser.add_argument("--val_path", type=str, default="data/dataset/val.csv", help="Path to validation CSV")
    parser.add_argument("--save_dir", type=str, default="models/saved_models/bert", help="Directory to save model checkpoints")
    parser.add_argument("--model_name", type=str, default="bert-base-uncased", help="Base model checkpoint key")
    parser.add_argument("--epochs", type=float, default=3.0, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size per GPU/CPU device")
    parser.add_argument("--max_length", type=int, default=64, help="Token truncation sequence length")
    parser.add_argument("--num_classes", type=int, default=5, help="Number of target emotion classes")
    parser.add_argument("--dropout", type=float, default=0.1, help="Attention and hidden dropout fraction")
    parser.add_argument("--lr", type=float, default=2e-5, help="AdamW learning rate")
    
    parsed_args = parser.parse_args()
    main(parsed_args)
