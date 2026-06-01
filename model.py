import numpy as np
import torch
import torch.nn as nn


def board_to_tensor(board, current_player):
    """Convert a board array to a 3-plane input tensor.

    Args:
        board: numpy array of shape [size, size] with values 1 (black), -1 (white), 0 (empty)
        current_player: 1 for black, -1 for white

    Returns:
        Float tensor of shape [3, size, size]:
          plane 0 — current player's stones
          plane 1 — opponent's stones
          plane 2 — current player color (all 1s = black, all 0s = white)
    """
    plane_mine     = (board == current_player).astype(np.float32)
    plane_opponent = (board == -current_player).astype(np.float32)
    plane_color    = np.full_like(plane_mine, 1.0 if current_player == 1 else 0.0)

    return torch.tensor(
        np.stack([plane_mine, plane_opponent, plane_color], axis=0)
    )


class ResidualBlock(nn.Module):
    def __init__(self, filters):
        super().__init__()
        self.conv1 = nn.Conv2d(filters, filters, kernel_size=3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(filters)
        self.conv2 = nn.Conv2d(filters, filters, kernel_size=3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(filters)
        self.relu  = nn.ReLU()

    def forward(self, x):
        residual = x
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = self.relu(x + residual)
        return x


class AlphaGoNet(nn.Module):
    def __init__(self, board_size=9, in_channels=3, filters=64, num_blocks=5):
        super().__init__()
        self.board_size = board_size

        # ── input conv: project input channels → filters ──────────────────────
        self.input_conv = nn.Sequential(
            nn.Conv2d(in_channels, filters, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(filters),
            nn.ReLU()
        )

        # ── backbone: stack of residual blocks ────────────────────────────────
        self.backbone = nn.Sequential(
            *[ResidualBlock(filters) for _ in range(num_blocks)]
        )

        # ── policy head ───────────────────────────────────────────────────────
        self.policy_head = nn.Sequential(
            nn.Conv2d(filters, 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * board_size * board_size, board_size * board_size + 1)
        )

        # ── value head ────────────────────────────────────────────────────────
        self.value_head = nn.Sequential(
            nn.Conv2d(filters, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(board_size * board_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.input_conv(x)
        x = self.backbone(x)
        policy_logits = self.policy_head(x)
        value         = self.value_head(x)
        return policy_logits, value
