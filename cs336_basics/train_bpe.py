import pdb
import time
import tracemalloc
import pickle
import regex as re

import os
import multiprocessing as mp
from functools import partial

from collections import defaultdict
from collections.abc import Iterator

from cs336_basics.heap import MaxHeap
from cs336_basics.pretokenization_example import find_chunk_boundaries


PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PAT_RE = re.compile(PAT)
PROFILE = True


def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str], parallel=True): 
    vocab = init_vocab(special_tokens)

    if special_tokens is not None:
        special_tokens = sorted(special_tokens, key=len, reverse=True)
        special_pat = re.compile(b'|'.join([re.escape(s.encode('utf-8')) for s in special_tokens]))
    
    if (special_tokens is None) or (parallel==False):
        # Sequential
        if special_tokens is None:
            pretoken_counts = init_bpe_no_special(input_path)
        else:
            pretoken_counts = init_bpe(input_path, special_pat)
        pair_counts, count_heap, pretoken_to_tokens, pair_to_pretoken = get_data_structures_from_pretoken_counts(pretoken_counts, vocab)
    else:
        # Parallel
        boundaries = get_boundaries(input_path, special_pat)
        results = run_parallel(input_path, special_pat, boundaries)
        pair_counts, count_heap, pretoken_counts, pretoken_to_tokens, pair_to_pretoken = aggregate_results(vocab, results)

    return train_bpe_from_pair_counts(vocab, pair_counts, count_heap, pretoken_counts, pretoken_to_tokens, pair_to_pretoken, vocab_size)


def run_parallel(input_path, special_pat, chunk_boundaries):
    pairs = list(zip(chunk_boundaries[:-1], chunk_boundaries[1:]))
    worker_fn = partial(process_chunk, input_path, special_pat)
    
    with mp.Pool(processes=len(pairs)) as pool:
        results = pool.map(worker_fn, pairs)
        
    return results


def aggregate_results(vocab, results):
    if PROFILE: 
        print(f'----- aggregating data structures -----')
        start_time = time.perf_counter()

    pretoken_counts = defaultdict(int)
    for pretok_count in results:
        for pretok, c in pretok_count.items():
            pretoken_counts[pretok] += c

    pair_counts, count_heap, pretoken_to_tokens, pair_to_pretoken = get_data_structures_from_pretoken_counts(pretoken_counts, vocab)

    if PROFILE: print(f'data structures initialized in {time.perf_counter() - start_time:.4f}s')

    return pair_counts, count_heap, pretoken_counts, pretoken_to_tokens, pair_to_pretoken


def get_data_structures_from_pretoken_counts(pretoken_counts, vocab):
    pretoken_to_tokens = {}
    pair_counts = defaultdict(int)
    pair_to_pretoken = defaultdict(set)

    for pretok, cnt in pretoken_counts.items():
        bytestring = list(pretok.encode('utf-8'))
        pretoken_to_tokens[pretok] = bytestring
        for i in range(len(bytestring) - 1):
            pair = (bytestring[i], bytestring[i+1])
            pair_to_pretoken[pair].add(pretok)
            pair_counts[pair] += cnt

    count_heap = MaxHeap()
    for pair, cnt in pair_counts.items():
        count_heap.update_key(pair, (cnt, vocab[pair[0]], vocab[pair[1]]))

    return pair_counts, count_heap, pretoken_to_tokens, pair_to_pretoken


def get_boundaries(input_path, special_pat):
    with open(input_path, "rb") as f:
        num_processes = min(64, os.cpu_count())
        if PROFILE: print(f'splitting input into <= {num_processes} chunks')
        boundaries = find_chunk_boundaries(f, num_processes, special_pat)
    return boundaries


def init_bpe(input_path, special_pat):
    if PROFILE: print(f'---- reading chunk ----')
    start_time = time.perf_counter()
    
    with open(input_path, "rb") as f:
        text_bytes = f.read()

    if PROFILE: print(f'chunk read in {time.perf_counter() - start_time:.4f} sec')
    if PROFILE: print(f'---- segmenting and pretokenizing ----')
    start_time = time.perf_counter()
    
    pretoken_counts = defaultdict(int)

    segments = get_segments(text_bytes, special_pat)
    for seg in segments:
        get_pretoken_counts(seg, pretoken_counts)

    if PROFILE: print(f'chunk pretokenized in {time.perf_counter() - start_time:.4f} sec')

    return pretoken_counts


def init_bpe_no_special(input_path):
    if PROFILE: print(f'---- reading chunk ----')
    start_time = time.perf_counter()
    
    with open(input_path, "r") as f:
        text = f.read()

    if PROFILE: print(f'chunk read in {time.perf_counter() - start_time:.4f} sec')
    if PROFILE: print(f'---- segmenting and pretokenizing ----')
    start_time = time.perf_counter()
    
    pretoken_counts = defaultdict(int)
    get_pretoken_counts(text, pretoken_counts)

    if PROFILE: print(f'chunk pretokenized in {time.perf_counter() - start_time:.4f} sec')

    return pretoken_counts


def process_chunk(input_path, special_pat, bounds) -> dict:
    start, end = bounds
    if PROFILE: print(f'---- reading chunk ----')
    if PROFILE: start_time = time.perf_counter()
    
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk_bytes = f.read(end - start)

    if PROFILE: print(f'chunk read in {time.perf_counter() - start_time:.4f} sec')
    if PROFILE: print(f'---- segmenting and pretokenizing ----')
    segments = get_segments(chunk_bytes, special_pat)
    
    if PROFILE: start_time = time.perf_counter()
    pretoken_counts = defaultdict(int)

    for seg in segments:
       get_pretoken_counts(seg, pretoken_counts)
    if PROFILE: print(f'chunk pretokenized in {time.perf_counter() - start_time:.4f} sec')

    return pretoken_counts


def init_vocab(special_tokens):
    vocab = {}
    for i in range(256):
        vocab[i] = bytes([i])

    for i, tok in enumerate(special_tokens):
        vocab[256 + i] = tok.encode('utf-8')

    return vocab


def get_segments(bytes, special_pat, report_special=False) -> Iterator[str]:
    if special_pat is None:
        yield bytes
    else:
        last_end = 0
        for m in special_pat.finditer(bytes):
            s, e = m.span()
            if s >= last_end:
                yield bytes[last_end:s].decode('utf-8')
                if report_special:
                    yield bytes[s:e].decode('utf-8')
                last_end = e
        if last_end < len(bytes):
            yield bytes[last_end:].decode('utf-8')


def get_pair_counts(pretoken_counts, pair_to_pretoken_cnts):
    pair_counts = defaultdict(int)
    for pair, pretok_cnts in pair_to_pretoken_cnts.items():
        for pretok, p_cnt in pretok_cnts.items():
            pair_counts[pair] += pretoken_counts[pretok] * p_cnt
    return pair_counts


def key_dict_to_set(dict_dict):
    out = defaultdict(set)
    for k, d in dict_dict.items():
        out[k] = set(d.keys())
    return out


def init_segment(seg, pretoken_counts, pretoken_to_tokens, pair_to_pretoken_cnts):
    matches = re.finditer(PAT_RE, seg)
    if PROFILE:
        regex_time = 0
        pretoken_time = 0
        regex_start = time.perf_counter()
    for m in matches:
        pretok = m.group()
        pretoken_counts[pretok] += 1

        if PROFILE:
            regex_time += time.perf_counter() - regex_start
            pretoken_start = time.perf_counter()
        
        if pretoken_counts[pretok] == 1:
            bytestring = list(pretok.encode('utf-8'))
            pretoken_to_tokens[pretok] = bytestring
            for i in range(len(bytestring) - 1):
                pair = (bytestring[i], bytestring[i+1])
                if pair not in pair_to_pretoken_cnts:
                    pair_to_pretoken_cnts[pair] = defaultdict(int)
                pair_to_pretoken_cnts[pair][pretok] += 1

        if PROFILE:
            pretoken_time += time.perf_counter() - pretoken_start
            regex_start = time.perf_counter()

    return regex_time, pretoken_time


def get_pretoken_counts(seg, pretoken_counts):
    matches = re.finditer(PAT_RE, seg)

    for m in matches:
        pretok = m.group()
        pretoken_counts[pretok] += 1


def train_bpe_from_pair_counts(vocab, pair_counts, count_heap, pretoken_counts, pretoken_to_tokens, pair_to_pretoken, vocab_size):
    merges = []

    if PROFILE: print(f'---- training tokenizer ----')
    start_time = time.perf_counter()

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

        if PROFILE and len(vocab) % 1000 == 0: print(f'vocab: {len(vocab)} time: {time.perf_counter() - start_time:.4f} s')

    if PROFILE: print(f'tokenizer trained in {time.perf_counter() - start_time:.4f} s')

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
    TINY_STORIES_TRAIN_PATH = '/czye/data/TinyStoriesV2-GPT4-train.txt'
    print(f'input: {TINY_STORIES_TRAIN_PATH}')
    # TINY_STORIES_TRAIN_PATH = '/czye/data/TinyStoriesV2-GPT4-valid.txt'
    vocab, merges = train_bpe(TINY_STORIES_TRAIN_PATH, 10000, special_tokens=['<|endoftext|>'])

    # pdb.set_trace()

    TINY_STORIES_VOCAB_PATH = '/czye/cs336/ass1/tiny_stories_vocab.pkl'
    with open(TINY_STORIES_VOCAB_PATH, 'wb') as f:
        pickle.dump(vocab, f)
    
    TINY_STORIES_MERGE_PATH = '/czye/cs336/ass1/tiny_stories_merges.pkl'
    with open(TINY_STORIES_MERGE_PATH, 'wb') as f:
        pickle.dump(merges, f)


def train_owt():
    OWT_TRAIN_PATH = '/czye/data/owt_train.txt'
    print(f'input: {OWT_TRAIN_PATH}')
    vocab, merges = train_bpe(OWT_TRAIN_PATH, 32000, special_tokens=['<|endoftext|>'])

    OWT_VOCAB_PATH = '/czye/cs336/ass1/owt_vocab.pkl'
    with open(OWT_VOCAB_PATH, 'wb') as f:
        pickle.dump(vocab, f)
    
    OWT_MERGE_PATH = '/czye/cs336/ass1/owt_merges.pkl'
    with open(OWT_MERGE_PATH, 'wb') as f:
        pickle.dump(merges, f)


def train_sample():
    SAMPLE_PATH = '/Users/christopherye/code/cs336/assignment1-basics/tests/fixtures/TinyStoriesV2-GPT4-valid.txt'
    vocab, merges = train_bpe(SAMPLE_PATH, 1000, special_tokens=['<|endoftext|>'], parallel=True)
    return vocab, merges 


if __name__ == '__main__':
    # tracemalloc.start()
    start_time = time.perf_counter()

    # train_tiny_stories()
    train_owt()
    # train_sample()

    elapsed_time = time.perf_counter() - start_time
    # current_mem, peak_mem = tracemalloc.get_traced_memory()
    # tracemalloc.stop()

    print(f"tokenizer training ime: {elapsed_time:.4f} seconds")
    # print(f"Peak Memory: {peak_mem / 1024 / 1024:.2f} MB")
