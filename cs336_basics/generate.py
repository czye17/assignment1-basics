import pdb
import argparse
import torch

from cs336_basics.attention import softmax, TransformerLM
from cs336_basics.optim import AdamW
from cs336_basics.run_bpe import BPETokenizer
from cs336_basics.train import load_checkpoint, get_model_from_checkpoint


def decode(model, in_prompt, max_tokens, ctxt_length, eot_id=256, temperature=1.0, nucleus=1.0):
    response = []
    prompt = in_prompt.copy()
    if len(prompt) > ctxt_length:
        prompt = prompt[-ctxt_length:]

    while len(response) < max_tokens:
        if len(prompt) > ctxt_length:
            prompt = prompt[1:]

        next_tok = decode_one_token(model, prompt, temperature, nucleus)
        response.append(next_tok)
        if next_tok == eot_id:
            return response
        prompt.append(next_tok)
    
    return response


def decode_one_token(model, prompt, temperature=1.0, nucleus=1.0):
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        # prompt has shape (seq), so logits has shape (dim)
        x = torch.tensor(prompt, device=device)
        logits = model(x)[-1] 

        if temperature==0.0:
            return torch.argmax(logits).item()
        
        probs = softmax(logits, -1, temp=temperature) 
        if nucleus >= 1.0:
            return torch.multinomial(probs, 1).item()

        sort_probs, sort_idxs = torch.sort(probs, descending=True)
        cum_sum = torch.cumsum(sort_probs, dim=-1)
        mask = (cum_sum - sort_probs) < nucleus
        mask_probs = sort_probs[mask] / torch.sum(sort_probs[mask] , dim=-1).unsqueeze(-1)
        return sort_idxs[torch.multinomial(mask_probs, 1)].item()


def generate_from_checkpoint(checkpoint, prompt, max_tokens=256):
    model, arch, optim, iter, ctxt_len = get_model_from_checkpoint(checkpoint)
        
    tokenizer = BPETokenizer.from_files('/czye/cs336/ass1/tiny_stories_vocab.pkl', '/czye/cs336/ass1/tiny_stories_merges.pkl', ['<|endoftext|>'])
    prompt_txt = 'Once upon a time'
    prompt = tokenizer.encode(prompt_txt)

    print(f'---- Temp 1.0 and Nucleus 1.0 ----')
    for i in range(5):
        response1 = decode(model, prompt, max_tokens, ctxt_len)
        response1_txt = tokenizer.decode(response1)
        print(f'Trial {i} Temp 1.0 Nucleus 1.0:\n{prompt_txt}{response1_txt}\n\n')

    print(f'---- Temp 0.0 ----')
    for i in range(2):
        response3 = decode(model, prompt, max_tokens, ctxt_len, temperature=0.0)
        response3_txt = tokenizer.decode(response3)
        print(f'Trial {i} Temp 0.0:\n{prompt_txt}{response3_txt}\n\n')

    print(f'---- Nucleus 0.01 ----')
    for i in range(2):
        response4 = decode(model, prompt, max_tokens, ctxt_len, nucleus=0.01)
        response4_txt = tokenizer.decode(response4)
        print(f'Trial {i} Temp 1.0 Nucleus 0.01:\n{prompt_txt}{response4_txt}\n\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=str, help='model checkpoint')
    args = parser.parse_args()

    generate_from_checkpoint(args.checkpoint, 'Once upon a time')

    # usage
    # 
    # uv run python -m cs336_basics.generate /czye/cs336/ass1/checkpoints/batch_sweep_64/model_20261209T2238_10000_final.bin
    # 
