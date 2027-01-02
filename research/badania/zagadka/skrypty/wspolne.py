import sys; sys.path.insert(0, "<brudnopis>/zapas/research/debugger")
import numpy as np
from netdbg import synthetic
from netdbg.batch import Batch
from netdbg.backups import Backups
from netdbg.causes import Causes, _Work
from netdbg.model import Piece, parse_piece
class Tok:   # brak pakietu tokenizers w tym srodowisku
    def get_vocab(self): return {w: i for i, w in enumerate(synthetic.WORDS)}
synthetic._tokenizer = Tok
