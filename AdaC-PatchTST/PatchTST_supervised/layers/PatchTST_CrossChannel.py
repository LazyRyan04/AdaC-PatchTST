import torch
import torch.nn as nn

# For just one layer
class CrossChannelTransformerBlock(nn.Module):
    """
    Cross-channel Transformer.

    Input:
        x: [B, C, N, D]

    Output:
        x: [B, C, N, D]
    """

    def __init__(
        self,
        d_model,
        num_channels,
        n_heads=4,
        d_ff=None,
        dropout=0.1
    ):
        super().__init__()

        if d_ff is None:
            d_ff = 4 * d_model

        self.channel_embedding = nn.Parameter(
            torch.zeros(
                1,
                num_channels,
                1,
                d_model
            )
        )

        self.norm1 = nn.LayerNorm(d_model)

        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        """
        x shape:
            [B, C, N, D]
        """

        B, C, N, D = x.shape

        # Add a learned identity for each variable.
        x = x + self.channel_embedding

        # Rearrange so each temporal patch contains a
        # sequence of channels.
        #
        # [B, C, N, D]
        # -> [B, N, C, D]
        x = x.permute(0, 2, 1, 3)

        # Treat each patch as a separate channel sequence.
        #
        # [B, N, C, D]
        # -> [B*N, C, D]
        x = x.reshape(B * N, C, D)

        # Cross-channel self-attention.
        residual = x

        x_norm = self.norm1(x)

        attended, attention_weights = self.attention(
            x_norm,
            x_norm,
            x_norm,
            need_weights=True,
            average_attn_weights=False
        )

        x = residual + attended

        # Feed-forward sublayer.
        residual = x

        x = residual + self.ffn(
            self.norm2(x)
        )

        # Restore dimensions.
        #
        # [B*N, C, D]
        # -> [B, N, C, D]
        x = x.reshape(B, N, C, D)

        # [B, N, C, D]
        # -> [B, C, N, D]
        x = x.permute(0, 2, 1, 3)

        return x, attention_weights

# For n-layers
class CrossChannelTransformer(nn.Module):
    """
    Stack of cross-channel Transformer blocks.
    """

    def __init__(
        self,
        d_model,
        num_channels,
        n_heads=4,
        d_ff=None,
        dropout=0.1,
        num_layers=2
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            CrossChannelTransformerBlock(
                d_model=d_model,
                num_channels=num_channels,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

    def forward(self, x):
        """
        x: [B, C, N, D]
        """

        attention_maps = []

        for layer in self.layers:
            x, attention_weights = layer(x)
            attention_maps.append(attention_weights)

        return x, attention_maps