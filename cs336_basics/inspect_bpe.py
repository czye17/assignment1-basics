import pickle

def get_longest_token(vocab_path):
    with open(vocab_path, 'rb') as file:
        vocab = pickle.load(file)

    max_len = 0
    for k, v in vocab.items():
        if len(v) > max_len:
            max_len = len(v)

    return max_len

if __name__ == '__main__':
    TINY_STORIES_VOCAB_PATH = '/czye/cs336/ass1/tiny_stories_vocab.pkl'
    tiny_stories_longest = get_longest_token(TINY_STORIES_VOCAB_PATH)
    print(f'Tiny Stories Longest Token: {tiny_stories_longest}')

    OWT_VOCAB_PATH = '/czye/cs336/ass1/owt_vocab.pkl'
    owt_longest = get_longest_token(OWT_VOCAB_PATH)
    print(f'OWT Longest Token: {owt_longest}')

