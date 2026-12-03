import argparse

from nodes.minichess_node import MinichessNode
from network_player import make_network_player, load_network


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--checkpoint", type=str)
    arg_parser.add_argument("--play-black", action="store_true")
    arg_parser.add_argument("--mcts-sims", default=800, type=int)
    args = arg_parser.parse_args()

    print("""
    On your turn, type the move you wish to play in UCI format.
    You can type 'back' to undo the last move.
    """)

    node = MinichessNode(game="5x5gardner")
    agent = make_network_player(load_network(checkpoint=args.checkpoint), max_mcts_sims=args.mcts_sims)

    moves_so_far = []

    player_to_move = not args.play_black

    while node.is_terminal() is None:
        print('=' * 20)
        node.pretty_print()
        node.add_successors()

        # Make the user's move
        if player_to_move:
            while True:
                move = input("Move: ")

                legal_moves = [c.action for c in node.children]
                if move in legal_moves:
                    break
                # Undo the last move (if possible)
                elif move == "back":
                    if node.parent is not None and node.parent.parent is not None:
                        node = node.parent.parent
                        moves_so_far.pop()
                        moves_so_far.pop()
                    break
                # Illegal move entered, so show legal moves
                else:
                    print("Legal moves: ", end="")
                    for m in legal_moves:
                        print(f"{m}, ", end="")
                    print()
        # Get agent's move
        else:
            move = agent(moves_so_far)
            print(f"Agent chose {move}")

        # Don't update anything if we undid a move
        if move == "back":
            continue

        moves_so_far.append(move)
        node = node.get_child(move)

        player_to_move = not player_to_move

    result = node.is_terminal()

    print('=' * 20)
    node.pretty_print()
    print('=' * 20)
    print("white wins" if result == 1 else ("black wins" if result == -1 else "draw"))
        

