"""HW3 decoder-only transformer (`DecoderLM`) built from MiniTorch modules."""

import numpy as np

from .module import Module
from .modules_basic import Dropout, Embedding, LayerNorm1d, Linear
from .nn import (
    GELU,
    softmax,
)
from .tensor_functions import tensor_from_numpy
from .tensor_ops import TensorBackend

datatype = np.float32


class MultiHeadAttention(Module):
    def __init__(
        self,
        n_embd: int,
        n_head: int,
        causal: bool = True,
        p_dropout: float = 0.1,
        bias: bool = True,
        backend: TensorBackend = None,
    ):
        super().__init__()
        """Implements Multi-Head Attention as described in "Attention Is All You Need"

        Args:
            n_embd: Dimensionality of embeddings and hidden states
            n_head: Number of heads
            p_dropout: Dropout ratio for dropout layer
            causal: If True, then apply a causal mask during self-attention
            bias: If True, then apply a bias in Linear layers

        Attributes:
            q_projection: Linear layer projecting input to Q matrix
            k_projection: Linear layer projecting input to K matrix
            v_projection: Linear layer projecting input to V matrix
            out_projection: Linear output projection layer
            dropout: Dropout layer
        """
        self.backend = backend
        self.n_embd = n_embd
        self.n_head = n_head
        self.causal = causal
        self.attn_hidden_dim = n_embd // n_head

        self.q_projection = Linear(n_embd, n_embd, bias, backend)
        self.k_projection = Linear(n_embd, n_embd, bias, backend)
        self.v_projection = Linear(n_embd, n_embd, bias, backend)
        self.out_projection = Linear(n_embd, n_embd, bias, backend)
        self.dropout = Dropout(p_dropout)

    def create_causal_mask(self, seq_len):
        """
        Create a causal mask for self-attention to prevent information leakage.

        Generates a triangular mask where each position can only attend to previous
        positions and itself. Upper triangle contains -inf, lower triangle contains 0.

        Args:
            seq_len (int): Length of the sequence

        Returns:
            Tensor: Causal mask of shape (1, 1, seq_len, seq_len) with -inf above
                    diagonal and 0 on/below diagonal. Will be broadcasted to full
                    attention tensor shape during computation.
        """
        # Returns a 1x1xTxt triangular causal mask for Q @ K^T (You will implicitly broadcast it to BxHxTxT)
        mask = -np.finfo(datatype).max * np.triu(
            np.ones((1, 1, seq_len, seq_len), dtype=datatype), 1
        )
        return tensor_from_numpy(mask, backend=self.backend)

    def project_to_query_key_value(self, x):
        """
        Project input embeddings to Query, Key, and Value matrices for self-attention.

        Args:
            x (Tensor): Input embeddings of shape (batch_size, seq_len, n_embd)

        Returns:
            tuple: (q, kT, v) where:
                - q: Query matrix of shape (batch_size, num_heads, seq_len, attn_hidden_dim)
                - kT: Transposed key matrix of shape (batch_size, num_heads, attn_hidden_dim, seq_len)
                - v: Value matrix of shape (batch_size, num_heads, seq_len, attn_hidden_dim)
        """
        batch_size, seq_len, n_embd = x.shape
        x = x.contiguous().view(batch_size * seq_len, n_embd)

        q = (
            self.q_projection.forward(x)
            .view(batch_size, seq_len, self.n_head, self.attn_hidden_dim)
            .permute(0, 2, 1, 3)
        )
        kT = (
            self.k_projection.forward(x)
            .view(batch_size, seq_len, self.n_head, self.attn_hidden_dim)
            .permute(0, 2, 3, 1)
        )
        v = (
            self.v_projection.forward(x)
            .view(batch_size, seq_len, self.n_head, self.attn_hidden_dim)
            .permute(0, 2, 1, 3)
        )
        return q, kT, v

    def self_attention(self, q, kT, v):
        """
        Compute self-attention: softmax((q @ kT) / sqrt(attn_hidden_dim)) @ v.

        Args:
            q (Tensor): Query matrix of shape (batch_size, num_heads, seq_len, attn_hidden_dim)
            kT (Tensor): Transposed key matrix of shape (batch_size, num_heads, attn_hidden_dim, seq_len)
            v (Tensor): Value matrix of shape (batch_size, num_heads, seq_len, attn_hidden_dim)

        Returns:
            Tensor: Attention output of shape (batch_size, seq_len, n_embd)
        """
        batch_size, num_head, queries_len, q_dim = q.shape
        _, _, k_dim, _ = kT.shape
        _, _, _, v_dim = v.shape
        assert q_dim == k_dim == v_dim
        result = None

        q = q.contiguous().view(batch_size * num_head, queries_len, q_dim)
        kT = kT.contiguous().view(batch_size * num_head, q_dim, queries_len)
        v = v.contiguous().view(batch_size * num_head, queries_len, q_dim)
        score = q @ kT / (q_dim**0.5)
        score = score.view(batch_size, num_head, queries_len, queries_len)
        if self.causal:
            score = score + self.create_causal_mask(queries_len)
        attention = softmax(score, 3)
        attention = (
            attention.contiguous().view(batch_size * num_head, queries_len, queries_len)
            @ v
        )
        attention = attention.view(batch_size, num_head, queries_len, q_dim)
        # (B, H, S, Dh) -> (B, S, D)
        attention = (
            attention.permute(0, 2, 1, 3)
            .contiguous()
            .view(batch_size, queries_len, num_head * q_dim)
        )
        result = attention

        return result

    def forward(self, x):
        """
        Compute multi-head attention with optional causal masking.

        Args:
            x (Tensor): Input tensor of shape (batch_size, seq_len, n_embd)

        Returns:
            Tensor: Output tensor of shape (batch_size, seq_len, n_embd)
        """
        batch_size, seq_len, n_embd = x.shape
        q, kT, v = self.project_to_query_key_value(x)
        attention_output = self.self_attention(q, kT, v)
        attention_output = attention_output.contiguous().view(
            batch_size * seq_len, n_embd
        )
        output = self.out_projection(attention_output)
        output = self.dropout(output)
        return output.view(batch_size, seq_len, n_embd)


class FeedForward(Module):
    def __init__(
        self,
        n_embd: int,
        middle_dim: int = 256,
        p_dropout: float = 0.1,
        bias: bool = True,
        backend: TensorBackend = None,
    ):
        super().__init__()
        """
        Initialize a feed-forward network module.

        Args:
            n_embd (int): Input and output dimension
            middle_dim (int): Hidden layer dimension, default 256
            p_dropout (float): Dropout probability, default 0.1
            bias (bool): Whether to use bias in linear layers, default True
            backend (TensorBackend): Backend for tensor operations

        Attributes:
            linear_in (Linear): First linear layer
            linear_out (Linear): Second linear layer
            dropout (Dropout): Dropout layer
        """
        self.linear_in = Linear(n_embd, middle_dim, bias=bias, backend=backend)
        self.linear_out = Linear(middle_dim, n_embd, bias=bias, backend=backend)
        self.dropout = Dropout(p_dropout)

    def forward(self, x):
        """
        Forward pass through feed-forward network with  activation and dropout.

        Args:
            x (Tensor): Input tensor of shape (batch_size, seq_len, n_embd)

        Returns:
            Tensor: Output tensor of shape (batch_size, seq_len, n_embd)
        """
        batch_size, seq_len, n_embd = x.shape

        x = GELU(self.linear_in(x.view(batch_size * seq_len, n_embd)))
        x = self.dropout(self.linear_out(x)).view(batch_size, seq_len, n_embd)

        return x


class TransformerLayer(Module):
    def __init__(
        self,
        n_embd: int,
        n_head: int,
        p_dropout: float = 0.1,
        ln_eps: float = 1e-5,
        bias: bool = True,
        backend: TensorBackend = None,
    ):
        super().__init__()
        """
        Initialize a transformer layer with pre-layer normalization.

        Args:
            n_embd (int): Embedding dimension
            n_head (int): Number of attention heads
            p_dropout (float): Dropout probability, default 0.1
            ln_eps (float): Layer normalization epsilon, default 1e-5
            bias (bool): Whether to use bias in linear layers, default True
            backend (TensorBackend): Backend for tensor operations

        Attributes:
            ln_1 (LayerNorm1d): First layer normalization before attention
            ln_2 (LayerNorm1d): Second layer normalization after attention
            attention (MultiHeadAttention): Multi-head attention layer
            ff (FeedForward): Feed-forward network layer
        """
        self.ln_1 = LayerNorm1d(n_embd, eps=ln_eps, backend=backend)
        self.ln_2 = LayerNorm1d(n_embd, eps=ln_eps, backend=backend)
        self.attention = MultiHeadAttention(
            n_embd, n_head, True, p_dropout, bias, backend
        )
        self.ff = FeedForward(
            n_embd=n_embd, p_dropout=p_dropout, bias=bias, backend=backend
        )

    def forward(self, x):
        """
        Forward pass through transformer layer with pre-layer normalization.

        Args:
            x (Tensor): Input tensor of shape (batch_size, seq_len, n_embd)

        Returns:
            Tensor: Output tensor of shape (batch_size, seq_len, n_embd)
        """
        batch_size, seq_len, n_embd = x.shape
        batch_size, seq_len, n_embd = x.shape
        first_ln = self.ln_1(x.contiguous().view(batch_size * seq_len, n_embd)).view(
            batch_size, seq_len, n_embd
        )
        attention_output = self.attention(first_ln)
        x = x + attention_output
        second_ln = self.ln_2(x.contiguous().view(batch_size * seq_len, n_embd)).view(
            batch_size, seq_len, n_embd
        )
        ff_output = self.ff(second_ln)
        x = x + ff_output
        return x


class DecoderLM(Module):
    def __init__(
        self,
        n_vocab: int,
        n_embd: int,
        n_head: int,
        n_positions: int,
        p_dropout: float = 0.1,
        ln_eps: float = 1e-5,
        bias: bool = True,
        backend: TensorBackend = None,
    ):
        super().__init__()
        """
        Initialize a decoder-only transformer language model.

        Args:
            n_vocab (int): Vocabulary size
            n_embd (int): Embedding dimension
            n_head (int): Number of attention heads
            n_positions (int): Maximum sequence length
            p_dropout (float): Dropout probability, default 0.1
            ln_eps (float): Layer normalization epsilon, default 1e-5
            bias (bool): Whether to use bias in linear layers, default True
            backend (TensorBackend): Backend for tensor operations

        Attributes:
            token_embeddings (Embedding): Token embedding layer
            position_embeddings (Embedding): Position embedding layer
            t_layer_1 (TransformerLayer): First transformer layer
            t_layer_2 (TransformerLayer): Second transformer layer
            t_layer_3 (TransformerLayer): Third transformer layer
            t_layer_4 (TransformerLayer): Fourth transformer layer
            dropout (Dropout): Dropout layer before transformer layers
            ln (LayerNorm1d): Final layer normalization
            lm_head (Linear): Language model head for vocabulary projection
        """
        self.backend = backend
        self.n_embd = n_embd
        self.n_vocab = n_vocab
        self.token_embeddings = Embedding(n_vocab, n_embd, backend)
        self.position_embeddings = Embedding(n_positions, n_embd, backend)
        self.t_layer_1 = TransformerLayer(
            n_embd, n_head, p_dropout, ln_eps, bias, backend
        )
        self.t_layer_2 = TransformerLayer(
            n_embd, n_head, p_dropout, ln_eps, bias, backend
        )
        self.t_layer_3 = TransformerLayer(
            n_embd, n_head, p_dropout, ln_eps, bias, backend
        )
        self.t_layer_4 = TransformerLayer(
            n_embd, n_head, p_dropout, ln_eps, bias, backend
        )
        self.dropout = Dropout(p_dropout)
        self.ln = LayerNorm1d(n_embd, eps=ln_eps, backend=backend)
        self.lm_head = Linear(n_embd, n_vocab, bias=bias, backend=backend)

    def forward(self, idx):
        """
        Forward pass through decoder-only transformer language model.

        Args:
            idx (Tensor): Input token indices of shape (batch_size, seq_len)

        Returns:
            Tensor: Logits of shape (batch_size, seq_len, n_vocab)
        """

        batch_size, seq_len = idx.shape

        # Hint: The forward pass should follow these steps:
        # 1. Get token embeddings of shape (batch_size, seq_len, n_embd)
        # 2. Create positional embeddings of shape (1, seq_len, n_embd):
        #    - Create position ids tensor [0, 1, 2, ..., seq_len-1] of shape (1, seq_len)
        #    - Pass through positional embedding layer
        #    - Ensure output shape is (1, seq_len, n_embd)
        # 3. Add token and positional embeddings
        # 4. Apply dropout
        # 5. Pass through transformer layers (t_layer_1 to t_layer_4)
        # 6. Apply final layer normalization
        # 7. Project to vocabulary size using lm_head

        token_embd = self.token_embeddings(idx)
        position_ids = tensor_from_numpy(
            np.arange(seq_len).reshape(1, seq_len), backend=self.backend
        )
        pos_embd = (
            self.position_embeddings(position_ids)
            .contiguous()
            .view(1, seq_len, self.n_embd)
        )
        mixed = token_embd + pos_embd
        after_drop = self.dropout(mixed)

        transformer1 = self.t_layer_1(after_drop)
        transformer2 = self.t_layer_2(transformer1)
        transformer3 = self.t_layer_3(transformer2)
        transformer4 = self.t_layer_4(transformer3)
        normalized = self.ln(
            transformer4.contiguous().view(batch_size * seq_len, self.n_embd)
        ).view(batch_size, seq_len, self.n_embd)
        normalized = normalized.contiguous().view(batch_size * seq_len, self.n_embd)
        logits = self.lm_head(normalized)
        logits = logits.view(batch_size, seq_len, self.n_vocab)
        return logits
