"""
Predictor Module for Emotion Detection & Personalized Learning Support Engine.

Contains loading mechanisms and inference loops for the trained BiLSTM and BERT models.
Falls back to heuristic/mock rules if model checkpoints are unavailable.
Supports local fallback checkpoints for offline run correctness.
"""

import os
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from app.logger import get_logger
from app.config import SAVED_MODELS_DIR
from app.utils import clean_text
from models.bilstm_model import BiLSTMClassifier
from models.bert_model import BERTEmotionClassifier, FallbackTokenizer
from transformers import AutoTokenizer

logger = get_logger(__name__)

class EmotionPredictor:
    """
    Loads machine learning checkpoints and performs inference to detect
    student learning emotions from problem texts.
    """

    def __init__(self, model_type: str = "bilstm") -> None:
        """
        Initializes the Emotion Predictor.

        Args:
            model_type (str): Requested model to run ('bilstm', 'bert', 'mock').
        """
        self.model_type = model_type.lower()
        self.emotions = ["Bored", "Confident", "Confused", "Curious", "Frustrated"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Placeholders for loaded models
        self.bilstm_model: Optional[nn.Module] = None
        self.bilstm_vocab: Optional[dict] = None
        self.bilstm_config: Optional[dict] = None
        
        self.bert_model: Optional[BERTEmotionClassifier] = None
        self.bert_tokenizer: Optional[Any] = None
        
        self.is_loaded = False
        
        # Load the selected model checkpoint
        self.load_model()

    def load_model(self) -> None:
        """
        Loads weight parameters and tokenizers from saved model files.
        Falls back to mock mode if weights are missing.
        """
        try:
            if self.model_type == "bilstm":
                model_path = os.path.join(SAVED_MODELS_DIR, "best_bilstm_model.pt")
                if not os.path.exists(model_path):
                    logger.warning(f"BiLSTM model checkpoint not found at {model_path}. Running in MOCK fallback mode.")
                    return
                
                checkpoint = torch.load(model_path, map_location=self.device)
                self.bilstm_vocab = checkpoint["vocab"]
                self.bilstm_config = checkpoint["config"]
                
                self.bilstm_model = BiLSTMClassifier(
                    vocab_size=self.bilstm_config["vocab_size"],
                    embedding_dim=self.bilstm_config["embedding_dim"],
                    hidden_dim=self.bilstm_config["hidden_dim"],
                    output_dim=self.bilstm_config["output_dim"],
                    num_layers=self.bilstm_config["num_layers"],
                    dropout=self.bilstm_config["dropout"]
                )
                self.bilstm_model.load_state_dict(checkpoint["model_state_dict"])
                self.bilstm_model.to(self.device)
                self.bilstm_model.eval()
                self.is_loaded = True
                logger.info("BiLSTM model checkpoint loaded successfully.")
                
            elif self.model_type == "bert":
                bert_path = os.path.join(SAVED_MODELS_DIR, "bert")
                if not os.path.exists(bert_path):
                    logger.warning(f"BERT weights path {bert_path} not found. Running in MOCK fallback mode.")
                    return
                
                # Load using our BERTEmotionClassifier wrapper which resolves standard/fallback model Automatically
                self.bert_model = BERTEmotionClassifier(bert_path)
                
                # Resolve tokenizer
                if self.bert_model.is_offline:
                    self.bert_tokenizer = FallbackTokenizer.from_pretrained(bert_path)
                else:
                    self.bert_tokenizer = AutoTokenizer.from_pretrained(bert_path)
                
                self.bert_model.to(self.device)
                self.bert_model.eval()
                self.is_loaded = True
                logger.info("BERT sequence classification weights loaded successfully.")
                
        except Exception as e:
            logger.error(f"Failed to load weights for model_type='{self.model_type}': {e}", exc_info=True)
            logger.info("Fallback to mock heuristic mode triggered.")

    def _predict_mock(self, text: str) -> Dict[str, Any]:
        """
        Keyword-guided mock predictor fallback.
        """
        text_lower = text.lower()
        scores = {emotion: 0.10 for emotion in self.emotions}
        
        if any(w in text_lower for w in ["recursion", "cannot understand", "unable", "don't know how", "confused", "what is", "why does"]):
            scores["Confused"] = 0.65
            scores["Frustrated"] = 0.15
            scores["Curious"] = 0.10
        elif any(w in text_lower for w in ["hate", "stuck for hours", "error", "impossible", "annoyed", "frustrated", "bug", "help"]):
            scores["Frustrated"] = 0.70
            scores["Confused"] = 0.15
        elif any(w in text_lower for w in ["explore", "wonder", "deepen", "how do i", "learn more", "curious", "interested"]):
            scores["Curious"] = 0.75
            scores["Confident"] = 0.10
        elif any(w in text_lower for w in ["easy", "know", "confident", "already understand", "perfect", "clear"]):
            scores["Confident"] = 0.80
            scores["Curious"] = 0.10
        elif any(w in text_lower for w in ["boring", "slow", "uninteresting", "tired", "bored", "dull"]):
            scores["Bored"] = 0.70
            scores["Confused"] = 0.10
        else:
            scores["Confused"] = 0.40
            scores["Curious"] = 0.20
            scores["Frustrated"] = 0.15
            scores["Bored"] = 0.15
            scores["Confident"] = 0.10

        total = sum(scores.values())
        normalized_scores = {k: round(v / total, 3) for k, v in scores.items()}
        predicted_emotion = max(normalized_scores, key=normalized_scores.get) # type: ignore
        
        return {
            "predicted_emotion": predicted_emotion,
            "confidence_score": normalized_scores[predicted_emotion],
            "probabilities": normalized_scores
        }

    def predict_emotion(self, text: str) -> Dict[str, Any]:
        """
        Classifies the student inquiry. Uses loaded ML checkpoints or falls back to rules.

        Args:
            text (str): Inquiry string.

        Returns:
            Dict[str, Any]: Contains:
                - 'predicted_emotion': Name of target class (str)
                - 'confidence_score': Score for primary prediction class (float)
                - 'probabilities': Dictionary mapping each emotion to score (Dict[str, float])
        """
        if not text.strip():
            uniform_prob = {emotion: 0.20 for emotion in self.emotions}
            return {
                "predicted_emotion": "Confused",
                "confidence_score": 0.20,
                "probabilities": uniform_prob
            }

        if not self.is_loaded or self.model_type == "mock":
            return self._predict_mock(text)

        try:
            # 1. Run BiLSTM Inference
            if self.model_type == "bilstm" and self.bilstm_model and self.bilstm_vocab and self.bilstm_config:
                cleaned = clean_text(text)
                tokens = cleaned.split()
                max_len = self.bilstm_config.get("max_length", 64)
                pad_idx = self.bilstm_vocab.get("<PAD>", 0)
                unk_idx = self.bilstm_vocab.get("<UNK>", 1)
                
                indexed = [self.bilstm_vocab.get(token, unk_idx) for token in tokens][:max_len]
                length = len(indexed)
                if length == 0:
                    length = 1
                    indexed = [unk_idx]
                    
                if len(indexed) < max_len:
                    indexed += [pad_idx] * (max_len - len(indexed))
                    
                text_tensor = torch.tensor([indexed], dtype=torch.long).to(self.device)
                length_tensor = torch.tensor([length], dtype=torch.long)
                
                with torch.no_grad():
                    logits = self.bilstm_model(text_tensor, length_tensor)
                    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                    
            # 2. Run BERT Inference
            elif self.model_type == "bert" and self.bert_model and self.bert_tokenizer:
                encoding = self.bert_tokenizer(
                    text,
                    add_special_tokens=True,
                    max_length=64,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt"
                )
                input_ids = encoding["input_ids"].to(self.device)
                attention_mask = encoding["attention_mask"].to(self.device)
                
                with torch.no_grad():
                    outputs = self.bert_model(input_ids=input_ids, attention_mask=attention_mask)
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
                    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            else:
                return self._predict_mock(text)

            prob_dict = {self.emotions[i]: float(probs[i]) for i in range(len(self.emotions))}
            predicted_emotion = max(prob_dict, key=prob_dict.get) # type: ignore
            
            return {
                "predicted_emotion": predicted_emotion,
                "confidence_score": prob_dict[predicted_emotion],
                "probabilities": prob_dict
            }
            
        except Exception as e:
            logger.error(f"Inference run failed for model_type='{self.model_type}': {e}", exc_info=True)
            return self._predict_mock(text)
