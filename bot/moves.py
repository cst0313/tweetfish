"""Find a chess move in the text of a reply."""
import re
import chess

UCI = re.compile(r"^([a-h][1-8])[-x ]?([a-h][1-8])=?([qrbn])?$", re.I)
SAN = re.compile(r"^(?:[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h](?:x[a-h])?[1-8](?:=?[QRBNqrbn])?|[O0o]-[O0o](?:-[O0o])?)[+#]?[!?]*$")

def parse(text, board):
    """-> (move, None) or (None, reason). Reason is 'none', 'illegal' or 'ambiguous'."""
    text = re.sub(r"https?://\S+|@\w+", " ", text)
    text = re.sub(r"\b([a-h][1-8])\s*(?:to|-|–|—|→|->)\s*([a-h][1-8])", r"\1\2", text, flags=re.I)
    text = re.sub(r"\b\d+\.+\s*", " ", text)                       # move numbers: "12. Nf3", "3...e5"
    found, bad = [], False
    for tok in re.split(r"[\s,;:()\"'“”]+", text):
        tok = tok.strip(".*_`")
        u = UCI.match(tok)
        if u:
            a, b, p = u[1].lower(), u[2].lower(), (u[3] or "").lower()
            m = chess.Move.from_uci(a + b + p)
            if not p and board.piece_type_at(m.from_square) == chess.PAWN and b[1] in "18": m.promotion = chess.QUEEN
            if m in board.legal_moves: found.append(m)
            else: bad = True
        elif SAN.match(tok):
            s = re.sub(r"[+#!?]", "", tok); s = re.sub("[0o]", "O", s) if "-" in s else s
            if re.search(r"[18][QRBNqrbn]$", s): s = s[:-1] + "=" + s[-1]
            s = re.sub(r"=([qrbn])$", lambda k: "=" + k[1].upper(), s)
            if re.fullmatch(r"[a-h](x[a-h])?[18]", s): s += "=Q"
            try: found.append(board.parse_san(s))
            except chess.AmbiguousMoveError: return None, "ambiguous"
            except ValueError: bad = True
    if len(set(found)) == 1: return found[0], None
    return None, "ambiguous" if found else "illegal" if bad else "none"
