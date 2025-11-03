import torch.nn as nn
import torch.nn.functional as F


def conv_1x1_bn(in_planes, out_planes):
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=1, padding=0, bias=False),
        nn.BatchNorm2d(out_planes),
        nn.ReLU(inplace=True)
    )


def make_temporal_modeling(net, n_segment, t_kernel_size=3, t_stride=1, t_padding=1):
    """
    Inserta un módulo de convolución temporal (TAM) después de cada bloque residual de la red ResNet.
    """
    # Revisamos si el modelo tiene capas en bloques (como ResNet)
    if hasattr(net, 'layer1') and hasattr(net, 'layer4'):
        for stage in [net.layer1, net.layer2, net.layer3, net.layer4]:
            for block in stage:
                block.temporal_module = TemporalAdaptiveModule(
                    block.conv2.out_channels,
                    n_segment,
                    t_kernel_size=t_kernel_size,
                    t_stride=t_stride,
                    t_padding=t_padding
                )
    else:
        raise ValueError("La red base no tiene las capas esperadas para TAM")


class TemporalAdaptiveModule(nn.Module):
    def __init__(self, in_channels, n_segment, t_kernel_size=3, t_stride=1, t_padding=1):
        super(TemporalAdaptiveModule, self).__init__()
        self.in_channels = in_channels
        self.n_segment = n_segment

        self.temporal_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=(t_kernel_size, 1),
                      stride=(t_stride, 1), padding=(t_padding, 0), groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        self.fusion_conv = conv_1x1_bn(in_channels, in_channels)

    def forward(self, x):
        nt, c, h, w = x.size()
        n_batch = nt // self.n_segment

        # reshape: (N*T, C, H, W) -> (N, T, C, H, W)
        x = x.view(n_batch, self.n_segment, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
        x = x.view(n_batch * c, self.n_segment, h, w)

        # aplicar convolución temporal
        x = self.temporal_conv(x.unsqueeze(2))  # (Nc, T, 1, H, W)
        x = x.squeeze(2)  # (Nc, T, H, W)

        # reshape de vuelta
        x = x.view(n_batch, c, self.n_segment, h, w).permute(0, 2, 1, 3, 4).contiguous()
        x = x.view(nt, c, h, w)

        # fusión
        out = self.fusion_conv(x)
        return out
