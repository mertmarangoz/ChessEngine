"""Play against the engine in the terminal. You are White; type moves in SAN (e4, Nf3, O-O).

    python -m engine.play

Loads the checkpoint if it exists. All settings live in engine/config.py.
"""
import os

import chess
import torch

from .config import Config
from .mcts import MCTS, select_move
from .network import AlphaZeroNet


def main():
    cfg = Config()
    net = AlphaZeroNet(cfg).to(cfg.device)
    if os.path.exists(cfg.checkpoint_path):
        net.load_state_dict(torch.load(cfg.checkpoint_path, map_location=cfg.device)["net"])
    else:
        print(f"No checkpoint at {cfg.checkpoint_path}, playing an untrained network.")
    net.eval()
    mcts = MCTS(net, cfg)
    board = chess.Board()

    while not board.is_game_over():
        print(f"\n{board}\n")
        if board.turn == chess.WHITE:
            try:
                move = board.parse_san(input("Your move: "))
            except ValueError:
                print("Illegal move.")
                continue
        else:
            root = mcts.search(board)
            move = select_move(root)
            print(f"Engine plays {board.san(move)}  (value {-root.q():+.2f})")
        board.push(move)

    print(f"\n{board}\n\nGame over: {board.result()}")


if __name__ == "__main__":
    main()
