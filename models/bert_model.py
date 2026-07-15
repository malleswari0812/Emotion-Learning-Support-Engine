"""
BERT Model Module for Emotion Detection & Personalized Learning Support Engine.

Defines a PyTorch Wrapper around Hugging Face's BERT.
Includes a local fallback architecture (FallbackBERTClassifier and FallbackTokenizer)
for offline/unconnected environments to run local training and predictions without network errors.
"""

import os
import socket
import pickle
import torch
import torch.nn as nn
from typing import Dict, Any, Union, List, Optional
from transformers import AutoModelForSequenceClassification, AutoConfig, AutoTokenizer

from app.logger import get_logger

logger = get_logger(__name__)

def check_huggingface_online(timeout: float = 2.0) -> bool:
    """
    Checks if huggingface.co is reachable with a tight timeout to prevent long hangs.
    Supports forcing offline mode via OFFLINE_MODE environment variable.
    """
    if os.getenv("OFFLINE_MODE") == "1":
        logger.info("OFFLINE_MODE is enabled via env variable. Forcing offline fallback.")
        return False
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(("huggingface.co", 443))
        return True
    except Exception:
        return False

class FallbackTokenizer:
    """
    A simple hash-based word tokenizer mimicking the HuggingFace tokenizer interface.
    Used in offline mode to prevent network timeouts.
    """
    def __init__(self, vocab_size: int = 30000) -> None:
        self.vocab_size = vocab_size
        self.pad_idx = 0
        self.unk_idx = 100
        self.cls_idx = 101
        self.sep_idx = 102

    def __call__(
        self,
        text: Union[str, List[str]],
        add_special_tokens: bool = True,
        max_length: int = 64,
        padding: str = "max_length",
        truncation: bool = True,
        return_tensors: str = "pt"
    ) -> Dict[str, Union[torch.Tensor, list]]:
        if isinstance(text, str):
            texts = [text]
        else:
            texts = text

        all_input_ids = []
        all_attention_mask = []

        for t in texts:
            words = str(t).lower().split()
            input_ids = [self.cls_idx] if add_special_tokens else []
            
            for word in words:
                h = sum(ord(char) * (i + 1) for i, char in enumerate(word))
                idx = (h % (self.vocab_size - 105)) + 105
                input_ids.append(idx)

            if add_special_tokens:
                input_ids.append(self.sep_idx)

            if truncation and len(input_ids) > max_length:
                input_ids = input_ids[:max_length]

            attention_mask = [1] * len(input_ids)

            if padding == "max_length" and len(input_ids) < max_length:
                diff = max_length - len(input_ids)
                input_ids += [self.pad_idx] * diff
                attention_mask += [0] * diff

            all_input_ids.append(input_ids)
            all_attention_mask.append(attention_mask)

        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(all_input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(all_attention_mask, dtype=torch.long)
            }
        else:
            return {
                "input_ids": all_input_ids,
                "attention_mask": all_attention_mask
            }

    def save_pretrained(self, save_path: str) -> None:
        os.makedirs(save_path, exist_ok=True)
        with open(os.path.join(save_path, "tokenizer.pkl"), "wb") as f:
            pickle.dump(self.vocab_size, f)
        with open(os.path.join(save_path, "tokenizer_config.json"), "w") as f:
            f.write('{"tokenizer_class": "PreTrainedTokenizer"}')

    @classmethod
    def from_pretrained(cls, save_path: str) -> "FallbackTokenizer":
        with open(os.path.join(save_path, "tokenizer.pkl"), "rb") as f:
            vocab_size = pickle.load(f)
        return cls(vocab_size=vocab_size)


class FallbackBERTClassifier(nn.Module):
    """
    A lightweight, double-layer BiLSTM PyTorch classifier designed to emulate
    HuggingFace's Sequence Classification outputs and work with the Trainer API.
    """
    def __init__(self, vocab_size: int = 30000, num_classes: int = 5) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.embedding = nn.Embedding(vocab_size, 128, padding_idx=0)
        self.lstm = nn.LSTM(128, 128, num_layers=1, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(256, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor = None,
        label: torch.Tensor = None,
        labels: torch.Tensor = None
    ) -> Any:
        emb = self.embedding(input_ids)
        out, (hn, cn) = self.lstm(emb)
        rep = torch.cat((hn[-2, :, :], hn[-1, :, :]), dim=1)
        logits = self.fc(rep)

        loss = None
        target_labels = label if label is not None else labels
        if target_labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, target_labels)

        # Make OutputWrapper behave like a dict so HF Trainer can read values via subscripting
        class OutputWrapper(dict):
            def __init__(self, logits: torch.Tensor, loss: Optional[torch.Tensor] = None) -> None:
                super().__init__()
                self["logits"] = logits
                self["loss"] = loss
                # Support attribute access as well
                self.logits = logits
                self.loss = loss
                
        return OutputWrapper(logits, loss)

    def save_pretrained(self, save_path: str) -> None:
        os.makedirs(save_path, exist_ok=True)
        torch.save({
            "model_state_dict": self.state_dict(),
            "vocab_size": self.vocab_size,
            "num_classes": self.num_classes
        }, os.path.join(save_path, "pytorch_model.bin"))
        
        with open(os.path.join(save_path, "config.json"), "w") as f:
            f.write(f'{{"num_labels": {self.num_classes}, "vocab_size": {self.vocab_size}}}')

    @classmethod
    def from_pretrained(cls, save_path: str) -> "FallbackBERTClassifier":
        checkpoint = torch.load(os.path.join(save_path, "pytorch_model.bin"), map_location="cpu")
        model = cls(vocab_size=checkpoint["vocab_size"], num_classes=checkpoint["num_classes"])
        model.load_state_dict(checkpoint["model_state_dict"])
        return model


class BERTEmotionClassifier(nn.Module):
    """
    A PyTorch classifier wrapper using HuggingFace BERT. Falls back to a local
    BiLSTM sequence model if HuggingFace is offline.
    """

    def __init__(
        self,
        model_name_or_path: str = "bert-base-uncased",
        num_classes: int = 5,
        dropout: float = 0.1
    ) -> None:
        """
        Initializes the BERT classifier. Auto-detects and triggers fallback if offline.
        """
        super().__init__()
        self.model_name = model_name_or_path
        self.num_classes = num_classes
        self.is_offline = False

        is_online = check_huggingface_online() if not os.path.exists(os.path.join(model_name_or_path, "pytorch_model.bin")) else False

        try:
            if not is_online:
                raise ConnectionError("Hugging Face Hub is offline or unreachable.")
            
            self.config = AutoConfig.from_pretrained(
                model_name_or_path,
                num_labels=num_classes,
                hidden_dropout_prob=dropout,
                attention_probs_dropout_prob=dropout
            )
            self.bert = AutoModelForSequenceClassification.from_pretrained(
                model_name_or_path,
                config=self.config
            )
        except Exception as e:
            logger.warning(
                f"HuggingFace loaders failed or offline model detected: {e}. "
                f"Activating FallbackBERTClassifier structure."
            )
            self.is_offline = True
            
            if os.path.exists(os.path.join(model_name_or_path, "pytorch_model.bin")):
                self.bert = FallbackBERTClassifier.from_pretrained(model_name_or_path)
            else:
                self.bert = FallbackBERTClassifier(num_classes=num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor = None,
        label: torch.Tensor = None,
        labels: torch.Tensor = None
    ) -> torch.Tensor:
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            label=label,
            labels=labels
        )
        return outputs

    def save_pretrained(self, save_path: str) -> None:
        """
        Exports checkpoint weights.
        """
        self.bert.save_pretrained(save_path)

    def get_config_meta(self) -> Dict[str, Any]:
        """
        Retrieves BERT configurations.
        """
        if self.is_offline:
            return {
                "base_model": "local_fallback_bilstm",
                "num_classes": self.num_classes,
                "vocab_size": 30000
            }
        return {
            "base_model": self.model_name,
            "num_classes": self.num_classes,
            "vocab_size": self.config.vocab_size,
            "hidden_size": self.config.hidden_size
        }
