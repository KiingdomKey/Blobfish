"""
Turns a Gardner (5x5) chess game into an animated GIF that plays the game out and loops,
e.g. to have a game running in the background of a presentation.

Two ways to give it the game:
    --moves "a2a3 b4a3 b2a3 ..."    UCI moves on the 5x5 board (what pyffish and our benchmark use)
    --pgn game.pgn                   a PGN from a board editor like lichess, where the 5x5 board sits in
                                     the top left corner of a normal 8x8 board (files a-e, ranks 4-8)

Every move is replayed with Gardner rules through pyffish, so an illegal move stops it with an error,
and checkmate is marked the way Gardner rules see it (no f-file for the king to run to).

Example:
    python game_to_gif.py --pgn game.pgn --title "Blobfish playing itself" --out game.gif
"""

import argparse
import os

import chess
import chess.pgn
import pyffish as sf
from PIL import Image, ImageDraw, ImageFont

GAME = "gardner"
START = sf.start_fen(GAME)

# same colors as the presentation deck
INK = (16, 34, 58)
PAPER = (244, 239, 232)
SOFT = (74, 85, 104)
LIGHT_SQUARE = (234, 223, 205)
DARK_SQUARE = (199, 174, 143)
MOVED_FROM = (247, 214, 222)
MOVED_TO = (236, 143, 166)
MATE = (168, 62, 91)

GLYPHS = {"K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
          "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}

# fonts that have the chess symbols, first one found is used (Linux, Mac, Windows)
PIECE_FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
               "/System/Library/Fonts/Apple Symbols.ttf",
               "/Library/Fonts/Arial Unicode.ttf",
               "C:/Windows/Fonts/seguisym.ttf"]
TEXT_FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/System/Library/Fonts/Helvetica.ttc",
              "C:/Windows/Fonts/arial.ttf"]


def find_font(paths, size, override=None):
    for path in ([override] if override else []) + paths:
        if path and os.path.exists(path):
            return ImageFont.truetype(path, size)
    raise SystemExit(f"couldn't find a font, pass one with --font (tried {', '.join(paths)})")


def pgn_to_uci(path):
    """
    Reads a PGN where the 5x5 board is drawn in the corner of an 8x8 board and returns its moves
    as 5x5 UCI moves (rank 4 on the big board is rank 1 on ours).
    """
    with open(path) as f:
        game = chess.pgn.read_game(f)
    if game is None:
        raise SystemExit(f"couldn't read a game from {path}")

    def small(square):
        file, rank = chess.square_file(square), chess.square_rank(square)
        if file > 4 or rank < 3:
            raise SystemExit(f"{chess.square_name(square)} is off the 5x5 board, is the board in the top left corner?")
        return "abcde"[file] + str(rank - 2)

    moves = []
    for move in game.mainline_moves():
        promo = chess.piece_symbol(move.promotion) if move.promotion else ""
        moves.append(small(move.from_square) + small(move.to_square) + promo)
    return moves


def replay(moves):
    """
    Plays the moves with Gardner rules. Returns one entry per position:
    (fen, label for the move that led there, moved-from square, moved-to square).
    """
    frames = [(START, "Start", None, None)]
    for i, move in enumerate(moves):
        fen_before = sf.get_fen(GAME, START, moves[:i])
        if move not in sf.legal_moves(GAME, START, moves[:i]):
            raise SystemExit(f"move {i + 1} ({move}) isn't legal in {fen_before}")
        san = sf.get_san(GAME, fen_before, move)
        number = f"{i // 2 + 1}." if i % 2 == 0 else f"{i // 2 + 1}..."
        frames.append((sf.get_fen(GAME, START, moves[:i + 1]), f"{number} {san}", move[:2], move[2:4]))
    return frames


def ending(moves):
    """Text for the last frame if the game is over (from pyffish, so it uses Gardner rules)."""
    if sf.legal_moves(GAME, START, moves):
        return None
    if not sf.gives_check(GAME, START, moves):
        return "Stalemate, draw"
    return "Checkmate, " + ("black wins" if len(moves) % 2 == 0 else "white wins")


def board_rows(fen):
    """The 5 rows of a FEN as strings of 5 characters, '.' for empty, top row first."""
    rows = []
    for row in fen.split()[0].split("/"):
        rows.append("".join("." * int(c) if c.isdigit() else c for c in row))
    return rows


def draw(fen, label, moved_from, moved_to, title, result, mated_king, fonts, square=130):
    piece_font, label_font, caption_font, title_font = fonts
    width, height = 900, 960
    x0, y0 = (width - 5 * square) // 2 + 10, 90
    image = Image.new("RGB", (width, height), PAPER)
    d = ImageDraw.Draw(image)

    if title:
        d.text((width // 2, 40), title, font=title_font, fill=SOFT, anchor="mm")

    for r, row in enumerate(board_rows(fen)):
        for c, piece in enumerate(row):
            name = "abcde"[c] + str(5 - r)
            x, y = x0 + c * square, y0 + r * square
            color = LIGHT_SQUARE if (c + r) % 2 == 0 else DARK_SQUARE
            if name == moved_from:
                color = MOVED_FROM
            if name == moved_to:
                color = MOVED_TO
            d.rectangle([x, y, x + square - 1, y + square - 1], fill=color)
            if piece == mated_king:
                d.rectangle([x + 3, y + 3, x + square - 4, y + square - 4], outline=MATE, width=8)
            if piece != ".":
                d.text((x + square // 2, y + square // 2 + 4), GLYPHS[piece], font=piece_font, fill=INK, anchor="mm")

    d.rectangle([x0 - 3, y0 - 3, x0 + 5 * square + 2, y0 + 5 * square + 2], outline=INK, width=5)
    for k in range(5):
        d.text((x0 + k * square + square // 2, y0 + 5 * square + 28), "abcde"[k], font=label_font, fill=SOFT, anchor="mm")
        d.text((x0 - 28, y0 + k * square + square // 2), str(5 - k), font=label_font, fill=SOFT, anchor="mm")

    d.text((width // 2, y0 + 5 * square + 100), label, font=caption_font, fill=INK, anchor="mm")
    if result:
        d.text((width // 2, y0 + 5 * square + 150), result, font=title_font, fill=MATE, anchor="mm")

    # GIFs only hold 256 colors, and the board only needs a few, so this keeps the file small and crisp
    return image.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)


def main():
    ap = argparse.ArgumentParser(description="Make an animated GIF of a Gardner chess game")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--moves", help='UCI moves on the 5x5 board, e.g. "a2a3 b4a3"')
    source.add_argument("--pgn", help="PGN with the 5x5 board in the top left of an 8x8 board")
    ap.add_argument("--out", default="game.gif")
    ap.add_argument("--title", default="", help='text above the board, e.g. "Blobfish playing itself"')
    ap.add_argument("--seconds-per-move", type=float, default=0.9)
    ap.add_argument("--hold-end", type=float, default=4.0, help="seconds to stay on the last position before looping")
    ap.add_argument("--last", type=int, default=None, help="only show the last N moves")
    ap.add_argument("--font", default=None, help="a .ttf with chess symbols, if none of the usual ones are found")
    args = ap.parse_args()

    moves = pgn_to_uci(args.pgn) if args.pgn else args.moves.split()
    positions = replay(moves)
    if args.last:
        positions = positions[-(args.last + 1):]

    result = ending(moves)
    # the side to move in the final position is the one that got mated
    mated_king = ("k" if len(moves) % 2 == 1 else "K") if result and result.startswith("Checkmate") else None
    if result and result.startswith("Checkmate"):
        fen, label, a, b = positions[-1]
        positions[-1] = (fen, label if label.endswith("#") else label.rstrip("+") + "#", a, b)

    fonts = (find_font(PIECE_FONTS, 100, args.font), find_font(TEXT_FONTS, 26),
             find_font(TEXT_FONTS, 44), find_font(TEXT_FONTS, 28))

    frames, durations = [], []
    for i, (fen, label, moved_from, moved_to) in enumerate(positions):
        last = i == len(positions) - 1
        frames.append(draw(fen, label, moved_from, moved_to, args.title,
                           result if last else None, mated_king if last else None, fonts))
        durations.append(int(1000 * (args.hold_end if last else 2.5 if i == 0 else args.seconds_per_move)))

    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"{len(moves)} moves, {sum(durations) / 1000:.0f}s per loop, saved to {args.out}"
          + (f" ({result})" if result else ""))


if __name__ == "__main__":
    main()
