import pdb
import time
import tracemalloc
import pickle
import regex as re

from collections import defaultdict
from collections.abc import Iterator

from cs336_basics.heap import MaxHeap

# TODO: implement parallelism

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str]): 
    text = get_text(input_path)
    segments = get_segments(text, special_tokens)
    vocab = init_vocab(special_tokens)
    pair_counts, count_heap, pretoken_counts, pretoken_to_tokens, pair_to_pretoken = get_pair_and_pretoken_counts(vocab, segments)

    return train_bpe_from_pair_counts(vocab, pair_counts, count_heap, pretoken_counts, pretoken_to_tokens, pair_to_pretoken, vocab_size)


def get_text(input_path):
    print(f'---- READING INPUT {input_path} -----')
    start = time.perf_counter()
    with open(input_path, 'r') as f:
        text = f.read()
    print(f'Input Read in {time.perf_counter() - start:.4f}s')
    return text


def init_vocab(special_tokens):
    vocab = {}
    for i in range(256):
        vocab[i] = bytes([i])

    for i, tok in enumerate(special_tokens):
        vocab[256 + i] = tok.encode('utf-8')

    return vocab

def get_segments(text, special_tokens=None, report_special=False) -> Iterator[str]:
    if special_tokens is None:
        yield text
    else:
        special_tokens = sorted(special_tokens, key=len, reverse=True)
        SPECIAL_PAT = r"|".join([re.escape(s) for s in special_tokens])
        spec_tokens = re.finditer(SPECIAL_PAT, text)

        last_end = 0
        for m in spec_tokens:
            s, e = m.span()
            if s >= last_end:
                yield text[last_end:s]
                if report_special:
                    yield text[s:e]
                last_end = e
        if last_end < len(text):
            yield text[last_end:]


def get_pair_and_pretoken_counts(vocab, segments):
    pair_counts = defaultdict(int)
    pretoken_counts = defaultdict(int)
    pretoken_to_tokens = {}
    pair_to_pretoken = defaultdict(set)

    count_heap = MaxHeap()

    for seg in segments:
        matches = re.finditer(PAT, seg)
        for m in matches:
            pretok = m.group()
            pretoken_counts[pretok] += 1
            bytestring = list(pretok.encode('utf-8'))
            pretoken_to_tokens[pretok] = bytestring
            for i in range(len(bytestring)):
                if i > 0:
                    pair = (bytestring[i-1], bytestring[i])
                    pair_counts[pair] += 1
                    pair_to_pretoken[pair].add(pretok)

    for pair, cnt in pair_counts.items():
        count_heap.update_key(pair, (cnt, vocab[pair[0]], vocab[pair[1]]))

    return pair_counts, count_heap, pretoken_counts, pretoken_to_tokens, pair_to_pretoken


def train_bpe_from_pair_counts(vocab, pair_counts, count_heap, pretoken_counts, pretoken_to_tokens, pair_to_pretoken, vocab_size):
    merges = []

    while len(vocab) < vocab_size:
        # get max_pair
        max_cnt, max_pair = count_heap.pop_max()
        if max_cnt[0] == 0:
            break

        # if len(vocab) >= 256 + 30:
        #     pdb.set_trace()

        # merge max_pair
        left, right = max_pair
        new_vocab = len(vocab)
        vocab[new_vocab] = vocab[left] + vocab[right]
        merges.append((vocab[left], vocab[right]))

        # update counts and heaps
        changed_pairs = set()
        pair_pretokens = list(pair_to_pretoken[max_pair])
        for pretok in pair_pretokens:
            # if len(vocab) >= 256 + 30:
            #     pdb.set_trace()
            pair_cnt_changes = update_pretok_tokens(pretoken_to_tokens, pair_to_pretoken, pretok, left, right, new_vocab)
            update_pair_counts(pair_counts, changed_pairs, pretoken_counts[pretok], pair_cnt_changes)

        update_heap(count_heap, pair_counts, vocab, changed_pairs)

    return vocab, merges


def update_pretok_tokens(pretoken_to_tokens, pair_to_pretoken, pretok, left, right, new_vocab):
    old_tokens = pretoken_to_tokens[pretok]
    new_tokens = []
    pair_cnt_changes = defaultdict(int)
    i = 0
    while i < len(old_tokens):
        if i < len(old_tokens) - 1 and old_tokens[i] == left and old_tokens[i+1] == right:
            new_tokens.append(new_vocab)
            i += 2
        else:
            new_tokens.append(old_tokens[i])
            i += 1
    pretoken_to_tokens[pretok] = new_tokens

    for j in range(len(old_tokens) - 1):
        pair = (old_tokens[j], old_tokens[j+1])
        pair_cnt_changes[pair] -= 1
        pair_to_pretoken[pair].discard(pretok)
    
    for j in range(len(new_tokens) - 1):
        pair = (new_tokens[j], new_tokens[j+1])
        pair_cnt_changes[pair] += 1
        pair_to_pretoken[pair].add(pretok)

    return pair_cnt_changes
    

def update_pair_counts(pair_counts, changed_pairs, pretoken_cnt, pair_cnt_changes):
    for pair, cnt in pair_cnt_changes.items():
        if cnt != 0:
            changed_pairs.add(pair)
        pair_counts[pair] += pretoken_cnt * pair_cnt_changes[pair]


def update_heap(count_heap, pair_counts, vocab, changed_pairs):
    for pair in changed_pairs:
        count_heap.update_key(pair, (pair_counts[pair], vocab[pair[0]], vocab[pair[1]]))


def train_tiny_stories():
    # TINY_STORIES_TRAIN_PATH = '/czye/data/TinyStoriesV2-GPT4-train.txt'
    TINY_STORIES_TRAIN_PATH = '/czye/data/TinyStoriesV2-GPT4-valid.txt'
    vocab, merges = train_bpe(TINY_STORIES_TRAIN_PATH, 10000, special_tokens=['<|endoftext|>'])

    TINY_STORIES_VOCAB_PATH = '/czye/cs336/ass1/TinyStoriesVocab.pkl'
    with open(TINY_STORIES_VOCAB_PATH, 'rb') as f:
        pickle.dumps(vocab, f)
    
    TINY_STORIES_MERGE_PATH = '/czye/cs336/ass1/TinyStoriesMerges.pkl'
    with open(TINY_STORIES_MERGE_PATH, 'rb') as f:
        pickle.dumps(merges, f)
    

# def train_owt():
#     OWT_TRAIN_PATH = '/czye/data/owt_train.txt'
#     vocab, merges = train_bpe(OWT_TRAIN_PATH, 10000, special_tokens=['<|endoftext|>'])


if __name__ == '__main__':
    print(f'---- TRAINING TINYSTORIES TOKENIZER ----')
    tracemalloc.start()
    start_time = time.perf_counter()

    train_tiny_stories()

    elapsed_time = time.perf_counter() - start_time
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"Time: {elapsed_time:.4f} seconds")
    print(f"Peak Memory: {peak_mem / 1024 / 1024:.2f} MB")
