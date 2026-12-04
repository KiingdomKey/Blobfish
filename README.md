# Blobfish

A chess agent that learns entirely through self-play by combining **Monte Carlo Tree Search (MCTS)** with a neural network that has a policy head (the *actor*) and a value head (the *critic*), in the style of AlphaZero but at a much smaller scale: 5×5 Gardner minichess.

The network suggests promising moves and estimates how good positions are. MCTS uses those estimates to search selectively instead of by brute force. Progress is measured by playing Blobfish against a ladder of opponents: random, a greedy capturer, 1- and 2-ply minimax, and Fairy-Stockfish at increasing strength.

See [`Blobfish-Abstract.pdf`](docs/Blobfish-Abstract.pdf) for the original project proposal.

## Quick start

```bash
git clone https://github.com/KiingdomKey/Blobfish.git && cd Blobfish
uv venv --python 3.14t .venv && source .venv/bin/activate
uv pip install -r requirements.txt -e .
bash scripts/reproduce_results.sh tests
bash scripts/reproduce_results.sh baseline
```

That sets up the environment, runs every test, and replays the main result (the same network with and without training, at the same search settings). The trained network is included in the repository at `src/blobfish/weights/best.ckpt` (round 1,450). The Stockfish results also need the Fairy-Stockfish engine, see [Setup](#setup).

No `uv`? `python3.14t -m venv .venv` and `pip install -r requirements.txt -e .` do the same thing.

## Reproducing the results

Every number in the report comes from one command in [`scripts/reproduce_results.sh`](scripts/reproduce_results.sh):

| Command | What it reruns | Time on a laptop |
|---|---|---|
| `bash scripts/reproduce_results.sh tests` | Rules vs pyffish, move mapping, network shapes, random starts | Minutes |
| `bash scripts/reproduce_results.sh baseline` | Untrained vs trained network, both with MCTS, against random, capture and minimax1 | About an hour |
| `bash scripts/reproduce_results.sh ladder` | Untrained vs trained against minimax2 and four Stockfish levels | About an hour |
| `bash scripts/reproduce_results.sh curves` | Learning curves: every checkpoint against every opponent | Several hours |
| `bash scripts/reproduce_results.sh train` | Training from scratch | Days |

Settings like the checkpoint, the engine path and the number of games are environment variables, listed at the top of the script. Every run also saves its output to `src/blobfish/results/`.

## How it works

Each self-play game:

1. **Start**: from the normal starting position, or from a few random moves in, so the network sees more varied positions.
2. **Search** (MCTS, 100 simulations per move):
   - **Select**: walk down the tree with PUCT, `Q + c · P · √N_parent / (1 + N_child)`, balancing what has scored well (Q) against what the network suggests (P).
   - **Expand and evaluate**: at a new position, ask the network for move probabilities and a value. Finished games use the real result instead. There are no random rollouts.
   - **Back up**: pass the value up the path, flipping its sign at every level because the players alternate.
   - At the root, Dirichlet noise (α = 0.3, 25% weight) is mixed into the network's move probabilities so self-play keeps trying new moves.
3. **Move**: play a move in proportion to how often MCTS visited it.
4. **Learn**: every position from the game goes into a replay buffer. The network trains on batches from it with an AlphaZero-style loss: mean squared error between its value and the target, plus cross-entropy between its move probabilities and the MCTS visit counts. The value target is the average of the game result z and the search's own estimate q, `(z + q) / 2`, which gives a steadier signal than the result alone.

The network is a ResNet: 18 input planes of 5×5, a 3×3 convolution to 64 channels, 6 residual blocks, then a policy head (a score for each of 1,225 possible moves, with illegal moves masked out) and a value head (one number from −1 to +1). That's about 520K parameters. On black's turn the board is flipped, so the network always plays from the side to move.

## Board sizes

Everything in the report is on 5×5. The encoding keeps the same 18 input planes at every size (12 for pieces, one per type and color, plus castling, en passant and the 50-move counter), so a network trained on a small board can be a starting point for a bigger one:

| Size | Variant | Rules from | Status |
|---|---|---|---|
| 5×5 | Gardner minichess | pyffish (`gardner`) and the numba minichess engine | Trained and evaluated |
| 6×6 | Los Alamos chess (no bishops) | pyffish (`losalamos`) | Future work |
| 8×8 | Standard chess | pyffish (`chess`) or python-chess | Future work |

## Setup

**Python 3.14, free-threaded (3.14t).** Training and benchmarks run many games in parallel threads, and `PYTHON_GIL=0` lets those threads use every core. That only works on a free-threaded build, and normal Python refuses to start with `PYTHON_GIL=0` set. The reproduce script checks which one you have and only sets it when it's supported. With `uv`, `uv venv --python 3.14t` downloads it for you.

**Packages:** `requirements.txt` pins the exact versions behind the report. `pip install -e .` installs the `blobfish` package from `src/` in editable mode, so code changes take effect without reinstalling.

**Fairy-Stockfish (for the Stockfish opponents):** build the engine from source and point `FAIRY_STOCKFISH` at it:

```bash
git clone https://github.com/fairy-stockfish/Fairy-Stockfish.git
cd Fairy-Stockfish/src && make -j build ARCH=apple-silicon   # or ARCH=x86-64-modern on Intel/AMD
export FAIRY_STOCKFISH=$PWD/stockfish
```

Without it, everything still runs and the Stockfish games are skipped.

### Faster pyffish (recommended)

Our beloved Emily found a massive bottleneck in the original Fairy-Stockfish code: the pyffish on PyPI spends about 3 ms on each of our calls (even the simple getters!) rebuilding tables it already has, which makes benchmarks and anything that checks the rules a lot really slow. So she patched it! The Emily version is about 600x faster per call, gives the exact same answers as the original, and passes Fairy-Stockfish's own tests (the Python test suite, engine bench and move generation checks). It's also submitted upstream in [Fairy-Stockfish#1072](https://github.com/fairy-stockfish/Fairy-Stockfish/pull/1072).

To use it instead of the original version, run this inside your environment after the setup above:

```bash
pip install --force-reinstall --no-deps --no-index --find-links https://github.com/et4v/Fairy-Stockfish/releases/expanded_assets/pyffish-0.0.90-fast pyffish
```

No compiler needed! Pip picks the right file for your OS and Python version (Windows, macOS and Linux, Python 3.8 to 3.14). Check it worked with `pip show pyffish`, which should say `Version: 0.0.90.post1`.

To go back to the normal version: `pip install --force-reinstall pyffish`. Upgrading pyffish (`pip install --upgrade ...`) or reinstalling from `requirements.txt` also swaps it back, so rerun the command above if that happens. Once the fix is released on PyPI this section can go away.

## What's where

All the code is in `src/blobfish/`, and every script runs from that folder.

| File | What it does |
|---|---|
| `train.py` | Self-play training loop |
| `mcts.py` | Monte Carlo Tree Search, with batched network calls across threads |
| `networks/` | The ResNet and the shared policy/value training code |
| `encoding.py`, `move_mapping.py` | Board → 18 planes, move ↔ one of 1,225 policy slots |
| `nodes/`, `minichess/` | Game tree nodes and the fast numba Gardner engine |
| `benchmark.py` | The opponent ladder and match play (random openings, color-swapped pairs) |
| `network_player.py` | Plays a checkpoint (or the untrained network) against the ladder |
| `evaluate.py` | Learning curves: every checkpoint against every opponent |
| `game_to_gif.py` | Turns a game into an animated GIF |
| `test_*.py` | Rules vs pyffish, move mapping, network shapes, random starts |

## Team Members

Each member leads one area, but everyone contributes across the project.

- **Allison O'Brien**: Monte Carlo Tree Search, including hybrid MCTS/Minimax and heuristic evaluation
- **Emily Tew**: Actor-Critic learning and the neural network (ResNet-style and transformer-based architectures)
- **Rachel Bell**: game environment and evaluation (rules testing, move mapping, Stockfish benchmarking, reproducibility)

## References

1. D. Silver et al., "A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play," *Science*, 362(6419), 2018.
2. L. Kocsis and C. Szepesvári, "Bandit based Monte-Carlo planning," *ECML*, 2006.
3. R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018.
