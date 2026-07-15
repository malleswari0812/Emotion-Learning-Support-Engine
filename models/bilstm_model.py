"""
BiLSTM Model Module for Emotion Detection & Personalized Learning Support Engine.

Defines a PyTorch Bidirectional LSTM (BiLSTM) Classifier architecture for text classification.
"""

import torch
import torch.nn as nn
from typing import Dict, Any

class BiLSTMClassifier(nn.Module):
    """
    A Bidirectional LSTM neural network for classification of text-based learning emotions.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        output_dim: int = 5,
        num_layers: int = 2,
        dropout: float = 0.5,
        pad_idx: int = 0
    ) -> None:
        """
        Initializes layers of the BiLSTM Classifier.

        Args:
            vocab_size (int): Size of tokenizer vocabulary.
            embedding_dim (int): Dimensionality of token embedding space.
            hidden_dim (int): Dimensionality of LSTM hidden state.
            output_dim (int): Number of target classes (default 5: Confused, Frustrated, Curious, Confident, Bored).
            num_layers (int): Number of stacked LSTM layers.
            dropout (float): Dropout probability.
            pad_idx (int): Index of padding token in vocabulary.
        """
        super().__init__()
        
        # Token embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        
        # Bidirectional LSTM layer
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Classification head: BiLSTM output dimension is hidden_dim * 2
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        
        # Dropout layer for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Log architectural parameters
        self.config_meta = {
            "vocab_size": vocab_size,
            "embedding_dim": embedding_dim,
            "hidden_dim": hidden_dim,
            "output_dim": output_dim,
            "num_layers": num_layers,
            "dropout": dropout
        }

    def forward(self, text: torch.Tensor, text_lengths: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass of the model.

        Args:
            text (torch.Tensor): Padded token tensor of shape [batch_size, seq_len].
            text_lengths (torch.Tensor): Tensor representing 1D length of sentences in batch.

        Returns:
            torch.Tensor: Logits tensor of shape [batch_size, output_dim].
        """
        # Embed sentence: shape [batch_size, seq_len, embedding_dim]
        embedded = self.dropout(self.embedding(text))
        
        # Pack padded sequence to optimize execution speed (ignores padding indices in LSTM)
        # Sort/unsort is automatically handled by pack_padded_sequence if enforce_sorted=False
        packed_embedded = nn.utils.rnn.pack_padded_sequence(
            embedded, 
            text_lengths.cpu(), 
            batch_first=True, 
            enforce_sorted=False
        )
        
        # Run packed representation through bidirectional LSTM
        # hidden states: [num_layers * 2, batch_size, hidden_dim]
        packed_output, (hidden, cell) = self.lstm(packed_embedded)
        
        # Concatenate final forward hidden state and final backward hidden state
        # forward hidden is the last layer's forward state: hidden[-2, :, :]
        # backward hidden is the last layer's backward state: hidden[-1, :, :]
        hidden_forward = hidden[-2, :, :]
        hidden_backward = hidden[-1, :, :]
        
        # Shape: [batch_size, hidden_dim * 2]
        combined_hidden = self.dropout(torch.cat((hidden_forward, hidden_backward), dim=1))
        
        # Map to logits: shape [batch_size, output_dim]
        logits = self.fc(combined_hidden)
        
        return logits

    def get_model_config(self) -> Dict[str, Any]:
        """
        Returns model configuration parameters.

        Returns:
            Dict[str, Any]: Model configuration metadata.
        """
        return self.config_meta
