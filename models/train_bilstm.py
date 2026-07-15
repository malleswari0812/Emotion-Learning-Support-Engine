"""
BiLSTM Training Pipeline for Emotion Detection & Personalized Learning Support Engine.

Provides complete dataloading, tokenization, early stopping, and standard
training loops for the custom PyTorch BiLSTM model. Saves checkpoints
for production inference.
"""

import os
import argparse
import pickle
from typing import List, Tuple, Dict, Any
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split

from app.logger import get_logger
from app.utils import clean_text
from models.bilstm_model import BiLSTMClassifier

logger = get_logger(__name__)

class StudyEmotionDataset(Dataset):
    """
    Standard PyTorch dataset loader for student study queries.
    """
    def __init__(self, texts: List[str], labels: List[int], vocab: dict, max_len: int = 100) -> None:
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len
        self.pad_idx = vocab.get("<PAD>", 0)
        self.unk_idx = vocab.get("<UNK>", 1)

    def __len__(self) -> int:
        return len(self.texts)

    def tokenize_and_numericalize(self, text: str) -> Tuple[List[int], int]:
        """
        Cleans, tokenizes, and converts tokens to indexes.
        """
        cleaned = clean_text(text)
        tokens = cleaned.split()
        
        # Truncate if necessary
        if len(tokens) > self.max_len:
            tokens = tokens[:self.max_len]
            
        indexed = [self.vocab.get(token, self.unk_idx) for token in tokens]
        length = len(indexed)
        
        # Pad sequence
        if len(indexed) < self.max_len:
            indexed += [self.pad_idx] * (self.max_len - len(indexed))
            
        return indexed, length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        text = self.texts[idx]
        label = self.labels[idx]
        indexed, length = self.tokenize_and_numericalize(text)
        
        # Enforce length at least 1 to avoid packing error
        if length == 0:
            length = 1
            
        return (
            torch.tensor(indexed, dtype=torch.long),
            torch.tensor(length, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )

def build_vocab(texts: List[str], max_size: int = 10000) -> dict:
    """
    Builds vocabulary mappings from list of raw texts.
    """
    word_counts = {}
    for text in texts:
        cleaned = clean_text(text)
        for token in cleaned.split():
            word_counts[token] = word_counts.get(token, 0) + 1
            
    sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for idx, (word, _) in enumerate(sorted_words[:max_size]):
        vocab[word] = idx + 2
        
    return vocab

def train_epoch(
    model: nn.Module, 
    dataloader: DataLoader, 
    criterion: nn.Module, 
    optimizer: optim.Optimizer, 
    device: torch.device
) -> Tuple[float, float]:
    """
    Executes a single training epoch.
    """
    model.train()
    epoch_loss = 0.0
    correct = 0
    total = 0
    
    for text, lengths, labels in dataloader:
        text, labels = text.to(device), labels.to(device)
        
        # LSTM packed sequence requires lengths on CPU
        optimizer.zero_grad()
        predictions = model(text, lengths)
        loss = criterion(predictions, labels)
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        epoch_loss += loss.item()
        _, predicted = torch.max(predictions, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    avg_loss = epoch_loss / len(dataloader)
    accuracy = correct / total
    return avg_loss, accuracy

def evaluate(
    model: nn.Module, 
    dataloader: DataLoader, 
    criterion: nn.Module, 
    device: torch.device
) -> Tuple[float, float]:
    """
    Evaluates the model on validation/test set.
    """
    model.eval()
    epoch_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for text, lengths, labels in dataloader:
            text, labels = text.to(device), labels.to(device)
            
            predictions = model(text, lengths)
            loss = criterion(predictions, labels)
            
            epoch_loss += loss.item()
            _, predicted = torch.max(predictions, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    avg_loss = epoch_loss / len(dataloader)
    accuracy = correct / total
    return avg_loss, accuracy

def main(args: argparse.Namespace) -> None:
    """
    Main training pipeline execution.
    """
    logger.info("Initializing BiLSTM Model Training Script")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using compute hardware: {device}")
    
    if not os.path.exists(args.train_path) or not os.path.exists(args.val_path):
        logger.error("Dataset files missing. Run download_dataset.py first.")
        raise FileNotFoundError("Training or validation dataset not found.")

    # Load dataset split
    train_df = pd.read_csv(args.train_path)
    val_df = pd.read_csv(args.val_path)
    
    train_texts = train_df["text"].astype(str).tolist()
    train_labels = train_df["label"].tolist()
    
    val_texts = val_df["text"].astype(str).tolist()
    val_labels = val_df["label"].tolist()
    
    # Build vocabulary mappings
    vocab = build_vocab(train_texts)
    logger.info(f"Built vocabulary mapping with {len(vocab)} tokens.")
    
    # Setup PyTorch Dataloaders
    train_dataset = StudyEmotionDataset(train_texts, train_labels, vocab, max_len=args.max_length)
    val_dataset = StudyEmotionDataset(val_texts, val_labels, vocab, max_len=args.max_length)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Instantiate Model
    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        output_dim=args.num_classes,
        num_layers=args.num_layers,
        dropout=args.dropout
    ).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Run training loop with early stopping
    best_val_loss = float("inf")
    patience = args.patience
    patience_counter = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    
    logger.info(f"Starting training run for {args.epochs} epochs (Patience: {patience})")
    
    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        
        logger.info(
            f"Epoch {epoch+1:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}%"
        )
        
        # Save checkpoints based on Validation Loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            os.makedirs(args.save_dir, exist_ok=True)
            save_path = os.path.join(args.save_dir, "best_bilstm_model.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "vocab": vocab,
                "config": model.get_model_config()
            }, save_path)
            logger.info(f"New best model saved to checkpoint: {save_path}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping triggered at epoch {epoch+1} due to no validation loss improvement.")
                break
                
    # Save training history as metadata file
    history_path = os.path.join(args.save_dir, "bilstm_history.pkl")
    with open(history_path, "wb") as f:
        pickle.dump(history, f)
        
    logger.info("BiLSTM training pipeline successfully finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BiLSTM Model Trainer")
    parser.add_argument("--train_path", type=str, default="data/dataset/train.csv", help="Path to train CSV")
    parser.add_argument("--val_path", type=str, default="data/dataset/val.csv", help="Path to validation CSV")
    parser.add_argument("--save_dir", type=str, default="models/saved_models", help="Directory to save model checkpoints")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="DataLoader batch size")
    parser.add_argument("--max_length", type=int, default=64, help="Max length sequence padding threshold")
    parser.add_argument("--embedding_dim", type=int, default=128, help="Embedding dimension")
    parser.add_argument("--hidden_dim", type=int, default=128, help="LSTM hidden layer dimension")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of stacked LSTM layers")
    parser.add_argument("--num_classes", type=int, default=5, help="Number of target emotion classes")
    parser.add_argument("--dropout", type=float, default=0.5, help="Model dropout fraction")
    parser.add_argument("--lr", type=float, default=1e-3, help="Optimizer learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="L2 Regularization strength")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience threshold")
    
    parsed_args = parser.parse_args()
    main(parsed_args)
