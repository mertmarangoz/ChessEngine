from dataclasses import dataclass, field

import torch


@dataclass
class Config:
    # Network
    res_blocks: int = 6
    channels: int = 64

    # MCTS (used for both self-play and playing against you)
    num_simulations: int = 100
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25

    # Self-play
    games_per_iteration: int = 10
    temp_threshold: int = 30   # plies where the move is sampled by visit count, then greedy
    max_plies: int = 300       # games longer than this are scored as draws

    # Training
    iterations: int = 100
    resume: bool = True       # continue from checkpoint_path
    buffer_size: int = 50_000
    batch_size: int = 256
    train_steps_per_iteration: int = 200
    lr: float = 1e-3
    weight_decay: float = 1e-4
    checkpoint_path: str = "checkpoints/latest.pt"

    # Hardware
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
