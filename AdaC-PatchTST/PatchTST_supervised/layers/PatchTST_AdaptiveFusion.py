import torch
import torch.nn as nn

class AdaptiveFusion(nn.Module):
    """
    Learns how much cross-channel information
    should be added to each channel.
    """

    def __init__(
        self,
        d_model,
        initial_gate_bias=-2.0
    ):
        super().__init__()

        self.gate_network = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1)
        )

        # Initially make channel mixing relatively weak.
        nn.init.constant_(
            self.gate_network[-1].bias,
            initial_gate_bias
        )

    def forward(self, h_ci, h_cm):
        """
        h_ci:
            [B, C, N, D]

        h_cm:
            [B, C, N, D]
        """

        # Summarize each channel's representations.
        #
        # [B, C, N, D]
        # -> [B, C, D]
        ci_summary = h_ci.mean(dim=2)
        cm_summary = h_cm.mean(dim=2)

        # Combine the two summaries.
        combined = torch.cat(
            [ci_summary, cm_summary],
            dim=-1
        )

        # [B, C, D*2]
        # -> [B, C, 1]
        gate = torch.sigmoid(
            self.gate_network(combined)
        )

        # [B, C, 1]
        # -> [B, C, 1, 1]
        gate = gate.unsqueeze(-1)

        # Residual fusion.
        #
        # [B, C, N, D]
        fused = h_ci + gate * h_cm

        return fused, gate