"""PUCT Monte Carlo Tree Search guided by the network."""
import math
import random

import chess
import numpy as np

from .config import Config


def terminal_value(board: chess.Board):
    """Value for the side to move if the game is over, else None."""
    outcome = board.outcome()
    if outcome is None:
        return None
    return 0.0 if outcome.winner is None else -1.0  # a winner means the side to move lost


class Node:
    """Edge statistics are stored on the child. `value_sum` is from the
    perspective of the player who made the move leading to this node."""

    def __init__(self, prior: float):
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.children: dict[chess.Move, "Node"] = {}

    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


class MCTS:
    def __init__(self, net, cfg: Config):
        self.net = net
        self.cfg = cfg

    def search(self, board: chess.Board, add_noise: bool = False) -> Node:
        root = Node(1.0)
        self._evaluate(root, board)
        if add_noise:
            self._add_dirichlet_noise(root)

        for _ in range(self.cfg.num_simulations):
            node, b, path = root, board.copy(), [root]

            # 1. Selection
            while node.children:
                move, node = self._select_child(node)
                b.push(move)
                path.append(node)

            # 2. Expansion + evaluation (value is for the side to move at the leaf)
            value = self._evaluate(node, b)

            # 3. Backup: flip sign each ply
            for n in reversed(path):
                value = -value
                n.value_sum += value
                n.visits += 1

        return root

    def _evaluate(self, node: Node, board: chess.Board) -> float:
        tv = terminal_value(board)
        if tv is not None:
            return tv
        priors, value = self.net.predict(board)
        for move, p in priors.items():
            node.children[move] = Node(p)
        return value

    def _select_child(self, node: Node):
        sqrt_n = math.sqrt(max(node.visits, 1))

        def score(item):
            _, child = item
            return child.q() + self.cfg.c_puct * child.prior * sqrt_n / (1 + child.visits)

        return max(node.children.items(), key=score)

    def _add_dirichlet_noise(self, root: Node):
        noise = np.random.dirichlet([self.cfg.dirichlet_alpha] * len(root.children))
        eps = self.cfg.dirichlet_eps
        for child, n in zip(root.children.values(), noise):
            child.prior = (1 - eps) * child.prior + eps * n


def select_move(root: Node, sample: bool = False) -> chess.Move:
    """Pick the most visited move, or sample one in proportion to visits."""
    moves = list(root.children)
    visits = [child.visits for child in root.children.values()]
    if sample:
        return random.choices(moves, weights=visits)[0]
    return moves[visits.index(max(visits))]
