import pdb
import regex as re

from collections.abc import Iterable, Iterator

from cs336_basics.train_bpe import PAT, get_segments

DEBUG_ENCODE = 0
DEBUG_DECODE = False

class BPETokenizer():
    def __init__(self, vocab: dict[int, bytes],  merges: list[tuple[bytes, bytes]], special_tokens: list[str]|None = None):
        self.vocab = vocab
        self.rev_vocab = {v: k for k, v in vocab.items()}
        self.merges = merges
        self.pair_priority = {(a, b): i for i, (a, b) in enumerate(merges)}

        if special_tokens is None:
            self.special_tokens = None
        else:
            special_tokens = sorted(special_tokens, key=len, reverse=True)
            self.special_tokens = special_tokens
            self.special_pat = re.compile(b'|'.join([re.escape(s.encode('utf-8')) for s in special_tokens]))
            for spec in special_tokens:
                spec_bytes = spec.encode('utf-8')
                if spec_bytes not in self.rev_vocab:
                    self.vocab[len(vocab)] = spec_bytes
                    self.rev_vocab[spec_bytes] = len(vocab)

    def from_files(cls, vocab_path, merges_path, special_tokens=None):
        pass

    def encode(self, text: str) -> list[int]:
        tokens = []

        if self.special_tokens is None:
            for m in re.finditer(PAT, text):
                tokens += self.merge_pretoken(m.group())
        else:
            for seg in get_segments(text.encode('utf-8'), self.special_pat, report_special=True):
                if (seg in self.special_tokens):
                    if DEBUG_ENCODE >= 2: pdb.set_trace()
                    tokens.append(self.rev_vocab[seg.encode('utf-8')])
                else:
                    for m in re.finditer(PAT, seg):
                        tokens += self.merge_pretoken(m.group())

        if DEBUG_ENCODE >= 1: pdb.set_trace()
        return tokens

    def merge_pretoken(self, pretoken: str) -> list[int]:
        tokens = [bytes([b]) for b in pretoken.encode('utf-8')]
        if DEBUG_ENCODE >= 2: pdb.set_trace()

        while len(tokens) > 1:
            m_idx = -1
            min_priority = len(self.merges)
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i+1])
                if DEBUG_ENCODE >= 4: pdb.set_trace()
                if (pair in self.pair_priority) and (self.pair_priority[pair] < min_priority):
                    m_idx = i
                    min_priority = self.pair_priority[pair]
            if DEBUG_ENCODE >= 3: pdb.set_trace()

            if m_idx < 0:
                break
            elif m_idx == len(tokens) - 2:
                tokens = tokens[:m_idx] + [tokens[m_idx] + tokens[m_idx+1]] + tokens[m_idx+2:]
            else:
                tokens = tokens[:m_idx] + [tokens[m_idx] + tokens[m_idx+1]] + tokens[m_idx+2:]

        ids = [self.rev_vocab[tok] for tok in tokens]
        if DEBUG_ENCODE >= 3: pdb.set_trace()
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for s in iterable:
            for t in self.encode(s):
                yield t

    def decode(self, ids: list[int]) -> str:
        if DEBUG_DECODE: pdb.set_trace()
        return b''.join([self.vocab[id] for id in ids]).decode('utf-8')


if __name__ == '__main__':
    pass
