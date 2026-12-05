from einops import einsum, rearrange


def get_data(x, batch_size, ctxt_len, device):
    inputs = torch.zeros(())