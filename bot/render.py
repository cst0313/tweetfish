"""Board picture as PNG bytes."""
import chess, chess.svg, resvg_py

COLORS = {"square light": "#ece5d3", "square dark": "#7d93a6", "square light lastmove": "#f0cf65", "square dark lastmove": "#d9ae3c",
          "margin": "#20262c", "coord": "#ece5d3"}

def png(board, human=chess.WHITE, size=900):
    check = board.king(board.turn) if board.is_check() else None
    svg = chess.svg.board(board, orientation=human, lastmove=board.peek() if board.move_stack else None, check=check, size=size, colors=COLORS)
    return bytes(resvg_py.svg_to_bytes(svg_string=svg))
