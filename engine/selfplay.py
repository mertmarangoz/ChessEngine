"""Generate training data by having the network play itself."""
import chess
import numpy as np

from .config import Config
from .encoding import POLICY_SIZE, encode_board, encode_move
from .mcts import MCTS, select_move

RESULTS = {chess.WHITE: "1-0", chess.BLACK: "0-1", None: "1/2-1/2"}


def play_game(net, cfg: Config):
    """Play one self-play game. Returns (samples, result_str) where each sample
    is (planes, policy_target, value_target) from the side-to-move's view."""
    net.eval()
    mcts = MCTS(net, cfg)
    board = chess.Board()
    history = []

    while not board.is_game_over() and board.ply() < cfg.max_plies:
        root = mcts.search(board, add_noise=True)

        pi = np.zeros(POLICY_SIZE, dtype=np.float32)
        for move, child in root.children.items():
            pi[encode_move(move, board.turn)] = child.visits
        pi /= pi.sum()
        history.append((encode_board(board), pi, board.turn))

        board.push(select_move(root, sample=board.ply() < cfg.temp_threshold))

    winner = board.outcome().winner if board.is_game_over() else None
    samples = [
        (planes, pi, 0.0 if winner is None else (1.0 if turn == winner else -1.0))
        for planes, pi, turn in history
    ]
    return samples, RESULTS[winner]
