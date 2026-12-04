#!/usr/bin/env bash
# Reproduces every number in the Blobfish report.
#
# Usage, from the repo root:
#     bash scripts/reproduce_results.sh tests       # rules, move mapping, network and random-start tests (minutes)
#     bash scripts/reproduce_results.sh baseline    # untrained vs trained network, same search (about an hour)
#     bash scripts/reproduce_results.sh ladder      # trained network vs minimax2 and the Stockfish levels (about an hour)
#     bash scripts/reproduce_results.sh curves      # learning curves over every checkpoint (several hours)
#     bash scripts/reproduce_results.sh train       # trains a network from scratch, 1,450 rounds (days on a laptop)
#     bash scripts/reproduce_results.sh all         # everything except train
#
# Settings, change them with environment variables:
#     CHECKPOINT       the trained network the baseline and ladder runs use (default: weights/best.ckpt)
#     CHECKPOINT_DIR   folder of checkpoints for the learning curves
#     FAIRY_STOCKFISH  path to the Fairy-Stockfish engine program (needed for every Stockfish opponent)
#     PYTHON           which python to run (default: python)
#     GAMES            games per matchup (default: 100, the learning curves use 50)
#
# Everything is printed and also saved to results/, one log file per run.

set -euo pipefail

CHECKPOINT="${CHECKPOINT:-weights/best.ckpt}"   # the final network (round 1,450), included in the repo
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints}"
PYTHON="${PYTHON:-python}"
GAMES="${GAMES:-100}"
SIMS=100   # MCTS simulations per move in every reported result unless it says otherwise

SCRIPT="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$SCRIPT")/../src/blobfish"
mkdir -p results

# print as it goes instead of all at the end (Python holds its output when it goes through tee)
export PYTHONUNBUFFERED=1

# PYTHON_GIL=0 lets the self-play and benchmark threads run in parallel, but only free-threaded
# Python (3.13t, 3.14t) understands it, and normal Python refuses to start with it set
if [ "$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("Py_GIL_DISABLED") or 0)')" = "1" ]; then
    export PYTHON_GIL=0
else
    echo "note: $PYTHON isn't free-threaded, so everything runs on one core and takes longer"
fi

need_checkpoint() {
    if [ ! -f "$CHECKPOINT" ]; then
        echo "can't find the checkpoint $CHECKPOINT (looked from src/blobfish), set CHECKPOINT=path/to/file.ckpt"
        exit 1
    fi
}

need_stockfish() {
    if [ -z "${FAIRY_STOCKFISH:-}" ] || [ ! -x "$FAIRY_STOCKFISH" ]; then
        echo "the Stockfish opponents need the engine, set FAIRY_STOCKFISH=/path/to/Fairy-Stockfish/src/stockfish"
        exit 1
    fi
}

run() {
    # run <log name> <command...>: prints the command, runs it, and saves the output to results/<log name>.txt
    local log="results/$1.txt"
    shift
    echo
    echo "== $* =="
    "$@" | tee "$log"
}

tests() {
    run test_gardner_rules   "$PYTHON" test_gardner_rules.py
    run test_move_mapping    "$PYTHON" test_move_mapping.py
    run test_networks        "$PYTHON" test_networks.py
    run test_random_start    "$PYTHON" test_random_start.py
}

baseline() {
    # "Is it learning, or is it just the search?" The same network with and without training,
    # same MCTS settings, against the bottom of the ladder.
    need_checkpoint
    run untrained_20_sims    "$PYTHON" network_player.py --max-mcts-sims 20    --games "$GAMES" --opponents random capture minimax1
    run untrained_100_sims   "$PYTHON" network_player.py --max-mcts-sims "$SIMS" --games "$GAMES" --opponents random capture minimax1
    run trained_100_sims     "$PYTHON" network_player.py --max-mcts-sims "$SIMS" --games "$GAMES" --opponents random capture minimax1 \
                                       --checkpoint "$CHECKPOINT"
}

ladder() {
    # the harder rungs: 2-ply minimax and Stockfish from its weakest setting up to depth 3
    need_checkpoint
    need_stockfish
    local opponents=(minimax2 sf_d1_skill-20 sf_d1_skill0 sf_d1 sf_d3)
    run untrained_ladder     "$PYTHON" network_player.py --max-mcts-sims "$SIMS" --games "$GAMES" --opponents "${opponents[@]}"
    run trained_ladder       "$PYTHON" network_player.py --max-mcts-sims "$SIMS" --games "$GAMES" --opponents "${opponents[@]}" \
                                       --checkpoint "$CHECKPOINT"
}

curves() {
    # score against each opponent for every saved checkpoint, the learning curve graph in the report
    need_stockfish
    local games="${GAMES_CURVES:-50}"
    run curves_10_sims       "$PYTHON" evaluate.py --checkpoints "$CHECKPOINT_DIR" --games "$games" --max-mcts-sims 10 \
                                       --csv results/eval_10_sims.csv --plot results/learning_curve_10_sims.png
    run curves_100_sims      "$PYTHON" evaluate.py --checkpoints "$CHECKPOINT_DIR" --games "$games" --max-mcts-sims "$SIMS" \
                                       --csv results/eval_100_sims.csv --plot results/learning_curve_100_sims.png
}

train() {
    # the two-stage run behind the report's checkpoints (6 blocks x 64 channels, 24 games per round,
    # replay buffer of 32,768 positions, everything else train.py's defaults):
    #   stage 1: 500 rounds from scratch, no random starts (round 470 is the checkpoint in the tables)
    #   stage 2: 950 more rounds from the round-500 checkpoint, half the games starting after 0-6 random moves
    # stage 2 saves to its own folder because its round numbers start over from 0
    run train_stage1         "$PYTHON" train.py --arch resnet --channels 64 --blocks 6 \
                                       --num-runs 500 --games-per-run 24 --mcts-sims "$SIMS" --buffer-size 32768 \
                                       --checkpoint-save-dir checkpoints/stage1
    run train_stage2         "$PYTHON" train.py --arch resnet --channels 64 --blocks 6 \
                                       --checkpoint checkpoints/stage1/6_64_500.ckpt \
                                       --num-runs 950 --games-per-run 24 --mcts-sims "$SIMS" --buffer-size 32768 \
                                       --random-start-plies 6 --random-start-fraction 0.5 \
                                       --checkpoint-save-dir checkpoints/stage2
}

case "${1:-}" in
    tests)    tests ;;
    baseline) baseline ;;
    ladder)   ladder ;;
    curves)   curves ;;
    train)    train ;;
    all)      tests; baseline; ladder; curves ;;
    *)        sed -n '2,20p' "$SCRIPT"; exit 1 ;;
esac
