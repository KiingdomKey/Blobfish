"""
Checks the random starting positions that self-play uses (random_start in train.py):
    - none of them are already game over, since a finished game can't be a training root
    - the node knows whose turn it is (white_to_move matches the FEN)
    - the legal moves at that position match pyffish (Fairy-Stockfish), our answer key for the rules
    - they really are random, lots of different positions and not the same few over and over

Run from src/blobfish:  PYTHON_GIL=0 python test_random_start.py
"""

import random
from collections import Counter

import pyffish as sf

from minichess.fastchess_utils import chess_move_to_uci
from nodes.minichess_node import MinichessNode
from train import random_start

GAME = "gardner"
NUM_STARTS = 2000
MAX_PLIES = 8


def check_start(node):
    """Checks one random start, returns its FEN."""
    fen = node.fen()

    assert node.is_terminal() is None, f"random_start returned a finished game: {fen}"

    side = fen.split()[1]
    assert (side == "w") == node.white_to_move, \
        f"node says white_to_move={node.white_to_move} but the FEN says '{side}' to move: {fen}"

    engine = {chess_move_to_uci(move, node.state.dims) for move in node.get_legal_moves()}
    answer_key = set(sf.legal_moves(GAME, fen, []))
    assert engine, f"no legal moves but not game over: {fen}"
    assert engine == answer_key, (f"legal moves don't match pyffish at {fen}\n"
                                  f"  only minichess: {sorted(engine - answer_key)}\n"
                                  f"  only pyffish:   {sorted(answer_key - engine)}")
    return fen


if __name__ == "__main__":
    rng = random.Random(0)
    root = MinichessNode(game="5x5gardner")

    # with 0 plies it should hand back the normal starting position
    assert check_start(random_start(root, 0, rng)).split()[0] == sf.start_fen(GAME).split()[0], \
        "random_start with 0 plies should be the normal start"

    fens = Counter()
    for i in range(NUM_STARTS):
        fen = check_start(random_start(root, MAX_PLIES, rng))
        fens[fen.split()[0] + " " + fen.split()[1]] += 1   # board and side to move only

    black_to_move = sum(n for f, n in fens.items() if f.endswith(" b"))
    most_common, times = fens.most_common(1)[0]
    print(f"{NUM_STARTS} random starts (up to {MAX_PLIES} plies): all legal, none game over, turn always right")
    print(f"  {len(fens)} different positions, {black_to_move} with black to move")
    print(f"  most common: {most_common} ({times} times, the plain start shows up whenever 0 plies get picked)")
    assert len(fens) > NUM_STARTS // 4, "too few different positions, random_start doesn't look random"
    print("OK")
