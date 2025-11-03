import torch
import torch.nn as nn

class TemporalShift(nn.Module):
    def __init__(self, net, n_segment=8, n_div=8):
        super(TemporalShift, self).__init__()
        self.net = net
        self.fold_div = n_div
        self.n_segment = n_segment

    def forward(self, x):
        nt, c, h, w = x.size()
        n_batch = nt // self.n_segment
        x = x.view(n_batch, self.n_segment, c, h, w)

        fold = c // self.fold_div
        out = torch.zeros_like(x)
        out[:, :-1, :fold] = x[:, 1:, :fold]       # shift left
        out[:, 1:, fold:2 * fold] = x[:, :-1, fold:2 * fold]  # shift right
        out[:, :, 2 * fold:] = x[:, :, 2 * fold:]  # not shift

        return out.view(nt, c, h, w)

def make_temporal_shift(net, n_segment, n_div=8, place='blockres'):
    print('⚙️ Insertando TemporalShift...')
    if place == 'blockres':
        for name, module in net.named_children():
            if isinstance(module, nn.Sequential):
                for i, block in enumerate(module):
                    if hasattr(block, 'conv2'):
                        block.conv2 = TemporalShift(block.conv2, n_segment=n_segment, n_div=n_div)
    return net
