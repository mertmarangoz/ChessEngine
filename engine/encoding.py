"""Board -> input planes, and move <-> policy index (AlphaZero 8x8x73 scheme).

Everything is encoded from the perspective of the side to move: when Black is
to move, the board is mirrored vertically so the network always "plays up".
"""
import chess
import numpy as np

NUM_PLANES = 18
POLICY_SIZE = 64 * 73  # 4672

# 8 queen-like directions as (d_rank, d_file)
QUEEN_DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
KNIGHT_MOVES = [(2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1)]
UNDERPROMOTIONS = [chess.KNIGHT, chess.BISHOP, chess.ROOK]


def _orient(square: int, turn: bool) -> int:
    return square if turn == chess.WHITE else chess.square_mirror(square)


def encode_board(board: chess.Board) -> np.ndarray:
    """Planes (18, 8, 8):
    0-5   our pieces (P N B R Q K)     6-11  their pieces
    12    position seen before
    13-16 castling: our K, our Q, their K, their Q
    17    halfmove clock / 100
    No side-to-move plane: after the flip, White and Black look the same.
    """
    planes = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)
    us = board.turn
    them = not us

    for square, piece in board.piece_map().items():
        sq = _orient(square, us)
        offset = 0 if piece.color == us else 6
        planes[offset + piece.piece_type - 1, chess.square_rank(sq), chess.square_file(sq)] = 1.0

    if board.is_repetition(2):
        planes[12] = 1.0
    planes[13] = float(board.has_kingside_castling_rights(us))
    planes[14] = float(board.has_queenside_castling_rights(us))
    planes[15] = float(board.has_kingside_castling_rights(them))
    planes[16] = float(board.has_queenside_castling_rights(them))
    planes[17] = board.halfmove_clock / 100.0
    return planes


def encode_move(move: chess.Move, turn: bool) -> int:
    """Map a move to an index in [0, 4672): from_square * 73 + move_type."""
    frm = _orient(move.from_square, turn)
    to = _orient(move.to_square, turn)
    dr = chess.square_rank(to) - chess.square_rank(frm)
    df = chess.square_file(to) - chess.square_file(frm)

    if move.promotion and move.promotion != chess.QUEEN:
        # 64..72: underpromotion piece x direction (capture-left, push, capture-right)
        plane = 64 + UNDERPROMOTIONS.index(move.promotion) * 3 + (df + 1)
    elif (dr, df) in KNIGHT_MOVES:
        plane = 56 + KNIGHT_MOVES.index((dr, df))
    else:
        direction = ((dr > 0) - (dr < 0), (df > 0) - (df < 0))
        distance = max(abs(dr), abs(df))
        plane = QUEEN_DIRS.index(direction) * 7 + (distance - 1)

    return frm * 73 + plane
