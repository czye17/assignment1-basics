import os
import pdb
import time
import pickle
import regex as re
import numpy as np

from collections.abc import Iterable, Iterator

from cs336_basics.train_bpe import PAT, get_segments
from cs336_basics.pretokenization_example import find_chunk_boundaries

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
            self.str_special_pat = re.compile('|'.join([re.escape(s) for s in special_tokens]))
            
            for spec in special_tokens:
                spec_bytes = spec.encode('utf-8')
                if spec_bytes not in self.rev_vocab:
                    # rev_vocab comes first, since len(vocab) will increase
                    self.rev_vocab[spec_bytes] = len(vocab)
                    self.vocab[len(vocab)] = spec_bytes

        self.pretoken_cache = {}


    @classmethod
    def from_files(cls, vocab_path, merges_path, special_tokens=None):
        with open(vocab_path, 'rb') as f:
            vocab = pickle.load(f)
        with open(merges_path, 'rb') as f:
            merges = pickle.load(f)

        return cls(vocab, merges, special_tokens)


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
        if pretoken in self.pretoken_cache:
            return self.pretoken_cache[pretoken]
        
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
                tokens = tokens[:m_idx] + [tokens[m_idx] + tokens[m_idx+1]]
            else:
                tokens = tokens[:m_idx] + [tokens[m_idx] + tokens[m_idx+1]] + tokens[m_idx+2:]

        ids = [self.rev_vocab[tok] for tok in tokens]
        if DEBUG_ENCODE >= 3: pdb.set_trace()
        self.pretoken_cache[pretoken] = ids
        return ids


    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        buffer = ''
        if self.special_tokens is None:
            for s in iterable:
                buffer += s
            for t in self.encode(buffer):
                yield t
        else:
            for s in iterable:
                buffer += s
                last_end = 0
                for m in self.str_special_pat.finditer(buffer):
                    s, e = m.span()
                    for t in self.encode(buffer[last_end:s]):
                        yield t
                    for t in self.encode(buffer[s:e]):
                        yield t
                    last_end = e
                buffer = buffer[last_end:]
            for t in self.encode(buffer):
                yield t


    def encode_small_file(self, input_path):
        with open(input_path, 'r') as f:
            text = f.read()

        return self.encode(text)


    def encode_large_file(self, input_path, dump_path):
        print(f'tokenizing {os.path.basename(input_path)}')
        start_time = time.perf_counter()
    
        with open(input_path, 'rb') as f:
            num_chunks = min(64, os.cpu_count())
            boundaries = find_chunk_boundaries(f, num_chunks, self.special_pat)

            total_tokens = 0
            with open(dump_path, 'wb') as out:
                for start, end in zip(boundaries[:-1], boundaries[1:]):
                    print(f'{total_tokens} tokens complete...')
                    f.seek(start)
                    chunk = f.read(end - start).decode("utf-8")
                    chunk_tokens = np.array(self.encode(chunk), dtype=np.uint16)
                    out.write(chunk_tokens.tobytes())
                    total_tokens += len(chunk_tokens)

        elapsed_time = time.perf_counter() - start_time
        file_size = os.path.getsize(input_path)
        throughput = file_size / elapsed_time
        print(f'compression ratio on {os.path.basename(input_path)} to {os.path.basename(dump_path)}: {(total_tokens/file_size)*100:.2f}%')
        print(f'throughput: {throughput/1e6:,.4f} MB/s')


    def decode(self, ids: list[int]) -> str:
        if DEBUG_DECODE: pdb.set_trace()
        return b''.join([self.vocab[id] for id in ids]).decode('utf-8')


def run_tokenizer_on_samples(vocab_path, merge_path, sample_path):
    tokenizer = BPETokenizer.from_files(vocab_path, merge_path, ['<|endoftext|>'])
    tokens = tokenizer.encode_small_file(sample_path)
    file_size = os.path.getsize(sample_path)
    comp_ratio = len(tokens)/file_size
    print(f'compression ratio of {os.path.basename(vocab_path)} on {os.path.basename(sample_path)}: {comp_ratio*100:.2f}%')


def tokenize_training_set(vocab_path, merge_path, dataset_path, dump_path):
    tokenizer = BPETokenizer.from_files(vocab_path, merge_path, ['<|endoftext|>'])
    tokenizer.encode_large_file(dataset_path, dump_path)


if __name__ == '__main__':
    tiny_stories_vocab = '/czye/cs336/ass1/tiny_stories_vocab.pkl'
    tiny_stories_merges = '/czye/cs336/ass1/tiny_stories_merges.pkl'

    owt_vocab = '/czye/cs336/ass1/owt_vocab.pkl'
    owt_merges = '/czye/cs336/ass1/owt_merges.pkl'

    tiny_stories_sample = '/workspace/assignment1-basics/tests/fixtures/tinystories_sample.txt'
    owt_sample = '/workspace/assignment1-basics/tests/fixtures/owt_sample.txt'

    tiny_stories_train = '/czye/data/TinyStoriesV2-GPT4-train.txt'
    owt_train = '/czye/data/owt_train.txt'

    tiny_stories_dump = '/czye/cs336/ass1/tiny_stories_tokens.bin'
    owt_dump = '/czye/cs336/ass1/owt_tokens.bin'

    tiny_stories_valid = '/czye/data/TinyStoriesV2-GPT4-valid.txt'
    tiny_stories_valid_dump = '/czye/cs336/ass1/tiny_stories_valid.bin'

    # print(f'---- comparing compression ratios ----')
    # run_tokenizer_on_samples(tiny_stories_vocab, tiny_stories_merges, tiny_stories_sample)
    # run_tokenizer_on_samples(tiny_stories_vocab, tiny_stories_merges, owt_sample)

    # run_tokenizer_on_samples(owt_vocab, owt_merges, owt_sample)
    # run_tokenizer_on_samples(owt_vocab, owt_merges, tiny_stories_sample)

    print(f'---- tokenizing training datasets ----')
    # tokenize_training_set(tiny_stories_vocab, tiny_stories_merges, tiny_stories_train, tiny_stories_dump)
    # tokenize_training_set(owt_vocab, owt_merges, owt_train, owt_dump)
    tokenize_training_set(tiny_stories_vocab, tiny_stories_merges, tiny_stories_valid, tiny_stories_valid_dump)

