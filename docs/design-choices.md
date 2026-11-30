# Blobfish design choices

This is a rundown of the big decisions behind Blobfish, what we went with, and why we went with it.
Everything here matches what's on `main` right now, so if a default changes, this should change too.

## The game

### Why 5x5 Gardner minichess and not regular chess
We train on Gardner minichess, which is 5x5 with every normal piece type and no castling.

Full chess takes way more games and compute than three students with laptops and Colab have. On 5x5 games
are short, the move space is small (1,225 move slots instead of AlphaZero's 4,672), and real self-play is
actually possible on a laptop. It still has every piece and real tactics though, so the agent has to learn
actual chess ideas and not just a toy game.

### Our own engine for self-play, with pyffish as the referee
Self-play uses the `minichess/` engine, which is numba-compiled bitboards. pyffish (Fairy-Stockfish's Python
library) is what we use to check that it's right.

Self-play asks for legal moves and "is the game over" millions of times, so the rules engine has to be fast and
safe to call from many threads at once. To make sure our engine plays by the real rules, `test_gardner_rules.py`
plays 1,000 random games and checks every single position against pyffish.

Something very cool, also: while comparing the two I found that pyffish was rebuilding its piece tables on every call. Fixing
that made it about 600x faster per call, and the fix is submitted to Fairy-Stockfish as
[#1072](https://github.com/fairy-stockfish/Fairy-Stockfish/pull/1072).

### Free-threaded Python (3.14t) and threads
Self-play games run on threads, on free-threaded Python with `PYTHON_GIL=0`.

Normal Python only lets one thread run Python code at a time (the GIL), so threads weren't speeding anything up.
With the GIL off they actually run in parallel: 64 searches of 100 simulations each went from 4.43 s to 1.01 s
on my M2. Threads also share one copy of the network, which keeps memory down.

## What goes in and out of the network

### 18 input planes, the same for every board size
A board gets turned into 18 planes: 12 for the pieces (one per piece type and color), plus castling, en passant
and the 50-move counter.

Keeping the planes the same for 5x5, 6x6 and 8x8 means the part of the network that learned on a small board
can be reused as a head start on a bigger one.

### AlphaZero's move layout, scaled down to 5x5
The policy has one slot for each (from square, kind of move) pair, which comes out to 1,225 slots on 5x5.
Illegal moves get masked out before the softmax.

This is the same layout AlphaZero uses, so moves with the same shape share a slot anywhere on the board, and
the masking means the network never wastes probability on moves it can't play. `test_move_mapping.py` checks
that every legal move from 300 games goes to a slot and comes back as the same move.

## The network

### A ResNet with 6 blocks of 64 channels (~519k parameters)
A small ResNet with two heads: a policy head (which moves look good) and a value head (who's winning, squished
to -1 to 1 with tanh).

Residual blocks are what AlphaZero uses and they train reliably. 6x64 is big enough to learn 5x5 tactics but
small enough to evaluate quickly during search. Blocks and channels are both command line options, so other
sizes are easy to try.

### AdamW with a learning rate of 1e-3 and weight decay of 1e-4
These are standard, stable defaults. Weight decay is L2 regularization (same idea as the penalty in ridge
regression), which keeps the network from just memorizing the replay buffer.

## The search

### PUCT instead of UCB1
Children get picked by `Q + c * P * sqrt(N_parent) / (1 + N_child)` with `c = 2`, where `P` is the network's
prior for that move. UCB1 is still in `base_node.py` if we want to compare.

UCB1 treats every move as equally promising until it's been tried. PUCT lets the policy network point the
search toward moves that look good, which matters a lot when we only get about 100 simulations per move.

### The network scores new positions, no random rollouts
When the search reaches a new position, the value head scores it, or the true result is used if the game is over.

Random playouts in chess are super noisy. The value head gives a better guess in way less time.

### A child's value gets flipped for its parent
Each position's value is from the point of view of whoever's turn it is, so a child's value is flipped before
the parent uses it.

A position that's good for my opponent is bad for me. Getting this sign wrong was one of the bugs we found in
Phase I: a parent was reading each child's value from the child's point of view, so the search was picking
moves that were good for the opponent (oops).

### Dirichlet noise at the root (alpha = 0.3, epsilon = 0.25)
During self-play the root's priors get mixed 75/25 with random Dirichlet noise.

Without it, the search keeps trusting the network's favorite moves and never finds out if the others are
better. Before we added randomness, the parallel self-play games were literally exact copies of each other.
These are the same values AlphaZero used for chess.

### Picking moves by visit count in training, best move in evaluation
In self-play the move is picked randomly in proportion to the visit counts. In evaluation the network just plays
its top move.

Picking by visit count keeps self-play games different from each other, so the network sees more kinds of
positions. Playing the top move in evaluation shows how strong it really is.

## What the network learns from

### The policy learns from the MCTS visit counts
The policy head is trained with cross entropy against how the search split its visits between moves.

This is the AlphaZero way. We started with an actor-critic loss that weighted moves by their advantage, and it's
still there as an option (`policy_loss="advantage"`), but the visit counts already combine the network's guess
with a search, so they make a better teacher.

### The value learns from the average of the game result and the search, (z + q) / 2
The value head learns from the average of the final result `z` (+1, 0 or -1) and the search's value at the
root `q`.

`z` alone is really noisy, since one blunder late in the game changes the label of every position before it,
and `q` alone can be thrown off by a bad network. When we trained on `z` alone, the value head ended up
predicting almost the same value for everything. Switching to (z + q) / 2, from Abrams (2018), fixed that and
made the policy loss drop way faster.

### A replay buffer of 32,768 positions
Positions from recent games go into a TorchRL replay buffer, and training samples from it without replacement.

Training on positions from lots of games at once, instead of only the newest game, breaks up how similar
positions from the same game are to each other and keeps training stable.

### Random starting positions (optional)
`--random-start-plies N` starts some of the games (`--random-start-fraction`, half by default) after up to N
random moves. The random moves themselves don't get trained on.

Self-play tends to replay the same few openings over and over. Random starts show the network more kinds of
middlegames, while the rest of the games keep practicing the real opening.

## How we measure it

### A ladder of opponents
`evaluate.py` and `network_player.py` play the network against a random player, a capture-first player, 1 and 2
move minimax, and Stockfish at a few depths and skill levels, plus the untrained network with the same search
settings.

One opponent only tells us "better or worse". A ladder shows where the agent sits and how it climbs as it trains.
Playing the untrained network with the same search splits what comes from learning apart from what comes from
the search alone.

### A checkpoint every 10 rounds
So we can go back and test any point in training, draw the learning curve, and compare early and late versions
of the agent side by side.
