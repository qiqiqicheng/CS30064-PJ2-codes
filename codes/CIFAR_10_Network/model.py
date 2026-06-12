from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Literal

IN_CHANNELS = 16

def get_activation_fn(activation_fn: Literal['relu', 'leaky_relu', 'prelu', 'gelu'], channels):
    if activation_fn == 'relu':
        return nn.ReLU(inplace=True)
    elif activation_fn == 'leaky_relu':
        return nn.LeakyReLU(negative_slope=0.1, inplace=True)
    elif activation_fn == 'prelu':
        return nn.PReLU(channels)
    elif activation_fn == 'gelu':
        return nn.GELU()
    else:
        raise ValueError(f"Unsupported activation function: {activation_fn}")

class BasicBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        dropout: float = 0.0,
        activation_fn: Literal['relu', 'leaky_relu', 'prelu', 'gelu'] = 'relu',
        bias: bool = True,
        use_norm: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.dropout = dropout
        self.activation_fn = activation_fn
        self.equal_in_out = (in_channels == out_channels)
        self.use_norm = use_norm

        if self.use_norm:
            self.bn_1 = nn.BatchNorm2d(in_channels)
        else:
            self.bn_1 = nn.Identity()
        self.act_1 = get_activation_fn(activation_fn, in_channels)
        self.conv_1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=bias
        )

        if self.use_norm:
            self.bn_2 = nn.BatchNorm2d(out_channels)
        else:
            self.bn_2 = nn.Identity()
        self.act_2 = get_activation_fn(activation_fn, out_channels)
        self.conv_2 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=bias
        )

        self.shortcut = nn.Identity()
        if stride != 1 or not self.equal_in_out:
            self.shortcut = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=stride,
                bias=bias,
            )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_1 = self.conv_1(self.act_1(self.bn_1(x)))
        if self.dropout > 0:
            out_1 = F.dropout(out_1, p=self.dropout, training=self.training)
        out_2 = self.conv_2(self.act_2(self.bn_2(out_1)))

        return out_2 + self.shortcut(x)

        

class WideResNet(nn.Module):
    def __init__(
        self,
        depth: int,
        widen_factor: int,
        dropout: float,
        activation_fn: Literal['relu', 'leaky_relu', 'prelu'],
        num_classes: int = 10,
        bias: bool = True,
        include_clamp: bool = True,
        use_norm: bool = True,
    ):
        super().__init__()
        assert (depth - 4) % 6 == 0
        self.num_classes = num_classes
        self.include_clamp = include_clamp
        self.stage_n = (depth - 4) // 6
        self.n_channels = [IN_CHANNELS, IN_CHANNELS * widen_factor, IN_CHANNELS * 2 * widen_factor, IN_CHANNELS * 4 * widen_factor]
        self.use_norm = use_norm
        
        self.conv_1 = nn.Conv2d(
            in_channels=3,
            out_channels=self.n_channels[0],
            kernel_size=3,
            stride=1,
            padding=1,
            bias=bias
        )
        
        self.stage_1 = self._make_layer(
            in_channels=self.n_channels[0],
            out_channels=self.n_channels[1],
            num_blocks=self.stage_n,
            stride=1,
            dropout=dropout,
            activation_fn=activation_fn,
            bias=bias,
            use_norm=self.use_norm,
        )
        self.stage_2 = self._make_layer(
            in_channels=self.n_channels[1],
            out_channels=self.n_channels[2],
            num_blocks=self.stage_n,
            stride=2,
            dropout=dropout,
            activation_fn=activation_fn,
            bias=bias,
            use_norm=self.use_norm,
        )
        self.stage_3 = self._make_layer(
            in_channels=self.n_channels[2],
            out_channels=self.n_channels[3],
            num_blocks=self.stage_n,
            stride=2,
            dropout=dropout,
            activation_fn=activation_fn,
            bias=bias,
            use_norm=self.use_norm,
        )
        
        self.activation_fn = get_activation_fn(activation_fn, self.n_channels[3])
        if self.use_norm:
            self.bn_1 = nn.BatchNorm2d(self.n_channels[3])
        else:
            self.bn_1 = nn.Identity()
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(self.n_channels[3], num_classes)

        self._initialize_weights(activation_fn)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        use pre-activation design, i.e. bn -> act -> conv
        Args:
            x (torch.Tensor): [B, 3, 32, 32]

        Returns:
            torch.Tensor: [B, num_classes]
        """
        if self.include_clamp:
            x = torch.clamp(x, 0, 1)

        out = self.conv_1(x)  # [B, C, 32, 32]
        out = self.stage_1(out)  # [B, C, 32, 32]
        out = self.stage_2(out)  # [B, 2C, 16, 16]
        out = self.stage_3(out)  # [B, 4C, 8, 8]
        
        out = self.activation_fn(self.bn_1(out))
        out = self.avg_pool(out)  # [B, 4C, 1, 1]
        out = out.view(out.size(0), -1)  # [B, 4C]
        out = self.linear(out)  # [B, num_classes]
        
        return out

    def _make_layer(
        self,
        in_channels: int, 
        out_channels: int,
        num_blocks: int,
        stride: int,
        dropout: float,
        activation_fn: Literal['relu', 'leaky_relu', 'prelu'],
        bias: bool,
        use_norm: bool = True,
    ) -> nn.Sequential:
        layers = []
        layers.append(BasicBlock(in_channels, out_channels, stride, dropout, activation_fn, bias, use_norm))
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_channels, out_channels, 1, dropout, activation_fn, bias, use_norm))
        return nn.Sequential(*layers)

    def _initialize_weights(self, activation_fn: str) -> None:
        nonlinearity = "leaky_relu" if activation_fn == "leaky_relu" else "relu"
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity=nonlinearity)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity=nonlinearity)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    
class CNNBaseline(nn.Module):
    """
    vanilla CNN as baseline, with 3 conv layers and 1 linear layer. The conv layers have 32, 64, 128 channels respectively, and the linear layer maps the flattened feature to num_classes.
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv_1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.conv_2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv_3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.linear = nn.Linear(128 * 4 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.conv_1(x))  # [B, 32, 32, 32]
        out = self.pool(out)  # [B, 32, 16, 16]
        out = F.relu(self.conv_2(out))  # [B, 64, 16, 16]
        out = self.pool(out)  # [B, 64, 8, 8]
        out = F.relu(self.conv_3(out))  # [B, 128, 8, 8]
        out = self.pool(out)  # [B, 128, 4, 4]
        out = out.view(out.size(0), -1)  # [B, 128*4*4]
        out = self.linear(out)  # [B, num_classes]
        return out
