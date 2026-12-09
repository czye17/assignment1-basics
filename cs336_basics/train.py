import pdb
import os
import json
import time
import datetime
import argparse

import numpy as np
import torch

from cs336_basics.attention import TransformerLM
from cs336_basics.optim import AdamW, cross_entropy, lr_schedule, gradient_clipping


REMOVE_OLD_CHECKPOINTS = True


def get_batches(x, batch_size, ctxt_len, device):
    batch_starts = torch.randint(len(x) - ctxt_len, (batch_size, 1))
    batch_indices = batch_starts + torch.arange(0, ctxt_len)
    target_indices = batch_indices + 1
    inputs = torch.tensor(x[batch_indices], device=device, dtype=torch.int32)
    targets = torch.tensor(x[target_indices], device=device, dtype=torch.int32)

    return (inputs, targets)


def get_batches_file(path, batch_size, ctxt_len, device):
    x = np.memmap(path, mode='r', dtype=np.uint16)
    return get_batches(x, batch_size, ctxt_len, device)


def save_checkpoint(model, arch, optimizer, iter, out, del_path=None):
    checkpoint = {
        'model': model.state_dict(),
        'architecture': vars(arch),
        'optim': optimizer.state_dict(),
        'iter': iter,
    }
    torch.save(checkpoint, out)
    if REMOVE_OLD_CHECKPOINTS and (del_path is not None):
        os.remove(del_path)


def load_checkpoint(src, model, optimizer):
    checkpoint = torch.load(src, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optim'])
    iter = checkpoint['iter']
    return iter


def get_model_from_checkpoint(src):
    checkpoint = torch.load(src, map_location='cpu')
    arch = argparse.Namespace(**checkpoint['architecture'])
    model, optim, ctxt_len = init_model_optim_from_args(arch)
    model.load_state_dict(checkpoint['model'])
    optim.load_state_dict(checkpoint['optim'])
    iter = checkpoint['iter']

    return model, arch, optim, iter, ctxt_len


def init_model_optim_from_args(args):
    # model parameters
    vocab_size = args.vocab_size
    ctxt_len = args.ctxt_len
    d_model = args.d_model
    num_layers = args.depth
    num_heads = args.heads
    d_ff = args.d_ff
    rope_theta = args.rope_theta

    # ablation model parameters
    norm = args.norm
    has_norm = norm in ['pre', 'post']
    rope = args.no_rope # if no flag, then rope is True
    gate = args.no_gate # if no flag, then gate is True

    # optimizer parameters
    lr = args.lr
    weight_decay = args.weight_decay
    betas = (args.beta1, args.beta2)
    eps = args.eps

    device = cuda_if_available()

    model = TransformerLM(vocab_size=vocab_size, context_length=ctxt_len, d_model=d_model, num_layers=num_layers, num_heads=num_heads, d_ff=d_ff, rope_theta=rope_theta, device=device, norm=norm, has_norm=has_norm, has_rope=rope, gated_ffn=gate)

    optim = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas, eps=eps)

    return model, optim, ctxt_len


def get_model_optim(args):
    checkpoint = args.load_check

    if checkpoint is not None:
        model, architecture, optim, iter, ctxt_len = get_model_from_checkpoint(checkpoint)
        return model, architecture, optim, iter, ctxt_len
    else:
        model, optim, ctxt_len = init_model_optim_from_args(args)
        param_count = sum(p.numel() for p in model.parameters())
        print(f'model initiated with {param_count/1e6:,.2f} M parameters')
        iter = 0

        return model, args, optim, iter, ctxt_len


def main():
    parser = argparse.ArgumentParser(description='arguments for training model')

    # model parameters
    parser.add_argument('--vocab_size', type=int, default=10000, help='vocab size')
    parser.add_argument('--ctxt_len', type=int, default=256, help='context length')
    parser.add_argument('--d_model', type=int, default=512, help='model dim')
    parser.add_argument('--depth', type=int, default=4, help='model depth')
    parser.add_argument('--heads', type=int, default=16, help='num heads')
    parser.add_argument('--d_ff', type=int, default=1344, help='ffn dim')
    parser.add_argument('--rope_theta', type=int, default=10000, help='rope theta')
    parser.add_argument('--norm', type=str, default='pre', choices=['pre', 'post', 'none'], help='model norm')
    parser.add_argument('--no_rope', action='store_false', help='no rope')
    parser.add_argument('--no_gate', action='store_false', help='no gate ffn')
    
    # optimizer parameters
    parser.add_argument('--lr', type=float, default=1e-3, help='(max) learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='weight decay')
    parser.add_argument('--beta1', type=float, default=0.9, help='m beta')
    parser.add_argument('--beta2', type=float, default=0.999, help='v beta')
    parser.add_argument('--eps', type=float, default=1e-8, help='eps')
    parser.add_argument('--grad_bound', type=float, default=1.0, help='gradient clip')
    parser.add_argument('--lr_min', type=float, default=1e-4, help='min learning rate')
    parser.add_argument('--lr_t_warm', type=int, help='lr warmup iterations')

    # data
    parser.add_argument('--train', type=str, default='/czye/cs336/ass1/tiny_stories_train.bin', help='train dataset path')
    parser.add_argument('--valid', type=str, default='/czye/cs336/ass1/tiny_stories_valid.bin', help='valid dataset path')
    parser.add_argument('--batch', type=int, default=32, help='batch size')

    # checkpointing
    parser.add_argument('--load_check', type=str, help='path to load checkpoint')
    parser.add_argument('--save_check', type=str, help='path to save checkpoint', required=True)
    parser.add_argument('--max_iter', type=int, default=10000, help='max training iterations')
    parser.add_argument('--log_iter', type=int, default=1000, help='logging iteration')
    parser.add_argument('--allow_cpu', action='store_true', help='allow cpu')

    args = parser.parse_args()
    train_model(args)


def cuda_if_available():
    if torch.cuda.is_available():
        return 'cuda'
    elif torch.backends.mps.is_available():
        return 'mps'
    else:
        return 'cpu'


def train_model(args):
    device = cuda_if_available()
    print(f'device: {device}')
    if (not args.allow_cpu) and device == 'cpu':
        raise RuntimeError(f'cuda not available (device={device})')
    model, arch, optim, iter, ctxt_len = get_model_optim(args)

    lr_max = arch.lr
    lr_min = lr_max / 10 if arch.lr_min is None else arch.lr_min
    warmup = arch.max_iter // 20 if arch.lr_t_warm is None else arch.lr_t_warm

    batch_size = args.batch
    train_path = args.train
    valid_path = args.valid

    train_losses = {}
    val_losses = {}
    iter_times = {}

    model_timestamp = get_timestamp()
    os.makedirs(args.save_check, exist_ok=True)

    old_check = None
    old_loss = None
    # inputs, targets = get_batches_file(train_path, batch_size, ctxt_len, device)

    while iter < args.max_iter:
        # train
        iter_start_time = time.perf_counter()
        model.train()

        inputs, targets = get_batches_file(train_path, batch_size, ctxt_len, device)
        logits = model(inputs)

        optim.zero_grad()
        train_loss = cross_entropy(logits, targets)
        train_loss.backward()

        # learning rate schedule and gradient clipping
        gradient_clipping(model.parameters(), arch.grad_bound)
        
        curr_lr = lr_schedule(iter, lr_max, lr_min, warmup, arch.max_iter)
        for grp in optim.param_groups:
            grp['lr'] = curr_lr
        optim.step()
        iter += 1

        train_losses[iter] = train_loss.item()
        iter_times[iter] = time.perf_counter() - iter_start_time

        if iter % args.log_iter == 0:
            # val
            model.eval()
            with torch.no_grad():
                val_inputs, val_targets = get_batches_file(valid_path, batch_size, ctxt_len, device)
                val_logits = model(val_inputs)
                val_loss = cross_entropy(val_logits, val_targets)
                val_losses[iter] = val_loss.item()

            print(f'iter: {iter}')
            print(f'train_loss: {train_loss.item():.4f}')
            print(f'val_loss: {val_loss.item():.4f}')

            check_path = os.path.join(args.save_check, f'model_{model_timestamp}_{iter}.bin')
            save_checkpoint(model, arch, optim, iter, check_path, del_path=old_check)
            old_check = check_path

            loss_path = os.path.join(args.save_check, f'losses_{model_timestamp}_{iter}.json')
            write_losses(train_losses, val_losses, iter_times, loss_path, del_loss=old_loss)
            old_loss = loss_path


    check_path = os.path.join(args.save_check, f'model_{model_timestamp}_{iter}_final.bin')
    save_checkpoint(model, arch, optim, iter, check_path, del_path=old_check)

    loss_path = os.path.join(args.save_check, f'losses_{model_timestamp}_{iter}_final.json')
    write_losses(train_losses, val_losses, iter_times, loss_path, del_loss=old_loss)


def write_losses(train, val, times, path, del_loss=None):
    with open(path, 'w') as f:
        json.dump({'train': train, 'time': times, 'val': val}, f)
    if REMOVE_OLD_CHECKPOINTS and (del_loss is not None):
        os.remove(del_loss)


def get_timestamp():
    return datetime.datetime.now().strftime('%Y%m%dT%H%M')


if __name__ == '__main__':
    main()

    # usage
    # 
    # uv run python -m cs336_basics.train --vocab_size 10000 --ctxt_len 128 --d_model 32 --depth 2 --heads 4 --d_ff 32 --batch 4 --save_check /czye/cs336/ass1/checkpoints/overfit_test/ --max_iter 2000 --log_iter 100 --allow_cpu
    # 
    # uv run python -m cs336_basics.train --vocab_size 10000 --ctxt_len 128 --d_model 32 --depth 2 --heads 4 --d_ff 32 --batch 4 --save_check /czye/cs336/ass1/checkpoints/cpu_test/ --max_iter 2000 --log_iter 100 --allow_cpu
    # 
    # uv run python -m cs336_basics.train --batch 4 --load_check /czye/cs336/ass1/checkpoints/cpu_test/model_20261209T1938_2000_final.bin --save_check /czye/cs336/ass1/checkpoints/cpu_test_resume/ --max_iter 4000 --log_iter 100 --allow_cpu
    # 
    # LEARNING RATE SWEEP
    # 
    # uv run python -m cs336_basics.train --save_check /czye/cs336/ass1/checkpoints/lr_sweep_1e-1/ --lr 1e-1
    # 
    # uv run python -m cs336_basics.train --save_check /czye/cs336/ass1/checkpoints/lr_sweep_1e-2/ --lr 1e-2
    # 
    # uv run python -m cs336_basics.train --save_check /czye/cs336/ass1/checkpoints/lr_sweep_1e-3/ --lr 1e-3
    # 
    # uv run python -m cs336_basics.train --save_check /czye/cs336/ass1/checkpoints/lr_sweep_1e-4/ --lr 1e-4
    # 
    # BATCH SIZE SWEEP
    # 
    # uv run python -m cs336_basics.train --save_check /czye/cs336/ass1/checkpoints/batch_sweep_1/ --batch 1
    # 
    # uv run python -m cs336_basics.train --save_check /czye/cs336/ass1/checkpoints/batch_sweep_2/ --batch 2
    # 
    # uv run python -m cs336_basics.train --save_check /czye/cs336/ass1/checkpoints/batch_sweep_4/ --batch 4
    # 
    # uv run python -m cs336_basics.train --save_check /czye/cs336/ass1/checkpoints/batch_sweep_8/ --batch 8
    # 
    # uv run python -m cs336_basics.train --save_check /czye/cs336/ass1/checkpoints/batch_sweep_16/ --batch 16
    # 
    # uv run python -m cs336_basics.train --save_check /czye/cs336/ass1/checkpoints/batch_sweep_32/ --batch 32
    # 
    # uv run python -m cs336_basics.train --save_check /czye/cs336/ass1/checkpoints/batch_sweep_64/ --batch 64
    # 
    # uv run python -m cs336_basics.train --save_check /czye/cs336/ass1/checkpoints/batch_sweep_128/ --batch 128
    # 
    # ABLATIONS
    # 
    # uv run python -m cs336_basics.train --save_check /czye/cs336/ass1/checkpoints/no_norm/ --norm none
    # 
    # uv run python -m cs336_basics.train --save_check /czye/cs336/ass1/checkpoints/post_norm/ --norm post
    # 
    # uv run python -m cs336_basics.train --save_check /czye/cs336/ass1/checkpoints/no_rope/ --no_rope
    # 
    # uv run python -m cs336_basics.train --save_check /czye/cs336/ass1/checkpoints/silu/ --d_ff 2048 --no_gate
    