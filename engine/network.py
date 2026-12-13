"""Residual policy/value network."""
import chess
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from .encoding import NUM_PLANES, POLICY_SIZE, encode_board, encode_move


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class AlphaZeroNet(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        channels = cfg.channels
        self.stem = nn.Sequential(
            nn.Conv2d(NUM_PLANES, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.tower = nn.Sequential(*[ResBlock(channels) for _ in range(cfg.res_blocks)])

        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 64, POLICY_SIZE),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        """x: (B, 18, 8, 8) -> policy logits (B, 4672), value (B,) in [-1, 1]."""
        h = self.tower(self.stem(x))
        return self.policy_head(h), self.value_head(h).squeeze(-1)

    @torch.no_grad()
    def predict(self, board: chess.Board):
        """Return ({move: prior}, value) for the side to move. Call .eval() first."""
        device = next(self.parameters()).device
        x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(device)
        logits, value = self(x)
        moves = list(board.legal_moves)
        idx = [encode_move(m, board.turn) for m in moves]
        priors = torch.softmax(logits[0, idx], dim=0).cpu().tolist()
        return dict(zip(moves, priors)), value.item()
