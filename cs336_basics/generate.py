import pdb
import torch

from cs336_basics.attention import softmax, TransformerLM
from cs336_basics.optim import AdamW
from cs336_basics.run_bpe import BPETokenizer
from cs336_basics.train import load_checkpoint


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
    with torch.no_grad():
        model.eval()
        # prompt has shape (seq), so logits has shape (dim)
        logits = model(prompt)[-1] 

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


if __name__ == '__main__':
    checkpoint='/czye/cs336/ass1/checkpoints/model_cpu_test_resume/20261208T0538_final.bin'
    context_length = 128
    model = TransformerLM(10000, context_length, 32, 2, 4, 32, 10000)
    optim = AdamW(model.parameters(), lr=1e-3, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
    load_checkpoint(checkpoint, model, optim)

    tokenizer = BPETokenizer.from_files('/czye/cs336/ass1/tiny_stories_vocab.pkl', '/czye/cs336/ass1/tiny_stories_merges.pkl', ['<|endoftext|>'])
    prompt_txt = 'Once upon a time'
    prompt = tokenizer.encode(prompt_txt)

    print(f'---- Temp 1.0 and Nucleus 1.0 ----')
    for i in range(5):
        response1 = decode(model, prompt, 100, context_length)
        response1_txt = tokenizer.decode(response1)
        print(f'Trial {i} Temp 1.0 Nucleus 1.0:\n{prompt_txt}{response1_txt}\n\n')

    print(f'---- Temp 0.0 ----')
    for i in range(2):
        response3 = decode(model, prompt, 100, context_length, temperature=0.0)
        response3_txt = tokenizer.decode(response3)
        print(f'Trial {i} Temp 0.0:\n{prompt_txt}{response3_txt}\n\n')

    print(f'---- Nucleus 0.01 ----')
    for i in range(2):
        response4 = decode(model, prompt,  100, context_length, nucleus=0.01)
        response4_txt = tokenizer.decode(response4)
        print(f'Trial {i} Temp 1.0 Nucleus 0.01:\n{prompt_txt}{response4_txt}\n\n')

