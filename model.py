from enum import Enum

import torch
import torch.nn as nn


class CoreModulation(str, Enum):
    # Which part of the [d1, d2, d3] core tensor the external features modulate.
    # Being a str-Enum, plain strings work too: core_modulation='feature'
    FULL = 'full'        # one multiplier per core entry (d1 * d2 * d3 values)
    FEATURE = 'feature'  # one multiplier per feature-mode slice (d3 values), shared over d1 and d2


class DeepLGR(nn.Module):
    def __init__(self,
                 in_channels=2, # channels of each input frame
                 out_channels=2, # channels of each output frame
                 n_residuals=9, # number of SE blocks
                 n_filters=64, # number of filters in each SE block
                 t_params=(12, 3, 3),  # closeness, periodic, trend
                 height=128, # flow map height
                 width=128, # flow map width
                 pred_step=1, # number of ahead steps
                 flag_global=True, # whether to use global relation module
                 predictor='td', # "td": tensor decomposition, "md": matrix decomposition
                 external_dim=0, # size of the external feature vector (0 = no external features)
                 use_external=True, # False = original DeepLGR (ablation baseline)
                 modulator_hidden=128, # hidden size of the core modulator
                 core_modulation='full' # 'full' or 'feature', see CoreModulation
                 ):

        super(DeepLGR, self).__init__()

        self.height = height
        self.width = width
        self.n_filters = n_filters
        self.out_channels = out_channels * pred_step
        self.flag_global = flag_global
        self.predictor = predictor
        self.use_external = use_external and external_dim > 0
        # Accepts 'full' / 'feature' or the enum members; anything else raises ValueError
        try:
            self.core_modulation = CoreModulation(core_modulation)
        except ValueError:
            options = [m.value for m in CoreModulation]
            raise ValueError(f"core_modulation must be one of {options}, got {core_modulation!r}") from None

        if self.use_external and predictor != 'td':
            raise ValueError("External features are only used by the 'td' predictor (they modulate the core tensor).")

        in_channels = sum(t_params) * in_channels

        # SENet
        self.conv1 = nn.Conv2d(in_channels, n_filters, 3, 1, 1)
        se_blocks = []
        for _ in range(n_residuals):
            se_blocks.append(SEBlock(n_filters))
        self.senet = nn.Sequential(*se_blocks)
        self.conv2 = nn.Conv2d(n_filters, n_filters, 3, 1, 1)

        if flag_global:
            self.glonet = GlobalNet(n_filters, n_filters, (1, 2, 4, 8), height, width)

        # specify predictor

        if predictor == 'td': # tensor decomposition
            d1 = 16
            d2 = 16
            d3 = 32
            self.core_shape = (d1, d2, d3)
            self.core = nn.Parameter(torch.FloatTensor(d1, d2, d3))
            self.F = nn.Parameter(torch.FloatTensor(d3, n_filters * self.out_channels))
            self.H = nn.Parameter(torch.FloatTensor(d1, height))
            self.W = nn.Parameter(torch.FloatTensor(d2, width))
            nn.init.normal_(self.core, 0, 0.02)
            nn.init.normal_(self.F, 0, 0.02)
            nn.init.normal_(self.H, 0, 0.02)
            nn.init.normal_(self.W, 0, 0.02)
        elif predictor == 'md': # matrix factorization
            self.L = nn.Parameter(torch.FloatTensor(height * width, 10))
            self.R = nn.Parameter(torch.FloatTensor(10, n_filters * self.out_channels))
            nn.init.normal_(self.L, 0, 0.02)
            nn.init.normal_(self.R, 0, 0.02)
        else:
            self.output_conv = nn.Sequential(nn.Conv2d(n_filters, self.out_channels, 1, 1, 0))

        # External features -> element-wise multipliers for the core tensor.
        # The last layer starts at zero, so modulation = tanh(0) = 0 and the model
        # begins exactly as the original DeepLGR; it only learns to use the
        # external features where that lowers the loss.
        if self.use_external:
            d1, d2, d3 = self.core_shape
            if self.core_modulation == CoreModulation.FULL:
                self.modulation_shape = (d1, d2, d3)  # every core entry
            else:
                self.modulation_shape = (1, 1, d3)    # feature mode only, broadcast over d1 and d2

            n_multipliers = self.modulation_shape[0] * self.modulation_shape[1] * self.modulation_shape[2]
            self.core_modulator = nn.Sequential(
                nn.Linear(external_dim, modulator_hidden),
                nn.ReLU(),
                nn.Linear(modulator_hidden, n_multipliers),
                nn.Tanh()
            )
            nn.init.zeros_(self.core_modulator[2].weight)
            nn.init.zeros_(self.core_modulator[2].bias)

    def forward(self, inputs, external=None):
        # inputs: a tuple of three tensors regarding the closeness, periodic and trend.
        #        each of them are of shape [batch_size, in_channels * nb_previous_steps, height, weight]
        #
        # external: a tensor of shape [batch_size, external_dim] (ignored when use_external=False)
        #
        # output: [batch_size, out_channels * nb_future_steps, height, weight]
        # in our application, in_channels = out_channels = 2, i.e., inflow and outflow

        out = torch.cat(inputs, dim=1)
        b = out.shape[0]

        # senet blocks
        out1 = self.conv1(out)
        out = self.senet(out1)
        out2 = self.conv2(out)
        out = torch.add(out1, out2)

        # glonet
        if self.flag_global:
            out = self.glonet(out) # [b, n_filters, H, W]

        # predictor
        if self.predictor == 'td':  # tensor decomposition
            out = out.reshape(b, self.n_filters, -1).permute(0, 2, 1)  # [b, H*W, n_filters]

            if self.use_external:
                # [b, 16, 16, 32] for 'full', [b, 1, 1, 32] for 'feature'
                modulation = self.core_modulator(external).view(b, *self.modulation_shape)
                core = self.core.unsqueeze(0) * (1 + modulation)  # broadcasts to [b, 16, 16, 32]
            else:
                # Original DeepLGR: the same core for every sample
                core = self.core.unsqueeze(0).expand(b, -1, -1, -1)  # [b, 16, 16, 32]

            #     region_param = torch.matmul(self.core, self.F) # [16, 16, n_filters*out_channels]
            #     region_param = region_param.permute(1, 2, 0) # [16, n_f*out_c, 16]
            #     region_param = torch.matmul(region_param, self.H) # [16, n_f*out_c, H]
            #     region_param = region_param.permute(1, 2, 0) # [n_f*out_c, H, 16]
            #     region_param = torch.matmul(region_param, self.W) # [n_f*out_c, H, W]
            #     region_param = region_param.unsqueeze(0).repeat(b, 1, 1, 1) # [b, n_f*out_c, H, W]
            #     region_param = region_param.reshape(b, -1, self.n_filters, self.height*self.width).permute(0, 3, 2, 1) # [b, H*W, n_f, 2]
            region_param = torch.matmul(core, self.F)  # [b, 16, 16, n_filters*out_channels]
            region_param = region_param.permute(0, 2, 3, 1)  # [b, 16, n_f*out_c, 16]
            region_param = torch.matmul(region_param, self.H)  # [b, 16, n_f*out_c, H]
            region_param = region_param.permute(0, 2, 3, 1)  # [b, n_f*out_c, H, 16]
            region_param = torch.matmul(region_param, self.W)  # [b, n_f*out_c, H, W]
            region_param = region_param.reshape(b, -1, self.n_filters, self.height * self.width).permute(0, 3, 2,1)  # [b, H*W, n_f, out_channels]

            region_features = out.unsqueeze(3).repeat(1, 1, 1, self.out_channels)  # [b, H*W, n_filters, 2]

            out = torch.sum(region_features * region_param, 2).reshape(b, self.height, self.width, -1)  # [b, H, W, 2]
            out = out.permute(0, 3, 1, 2) 
        elif self.predictor == 'md': # matrix decomposition
            out = out.reshape(b, self.n_filters, -1).permute(0, 2, 1) # [b, H*W, n_filters]
            region_param = torch.matmul(self.L, self.R).unsqueeze(0) # [1, H*W, n_filter*2]
            region_param = region_param.repeat(b, 1, 1).reshape(b, -1, self.n_filters, self.out_channels) # [b, H*W, n_filter, 2]
            region_features = out.unsqueeze(3).repeat(1, 1, 1, self.out_channels) # [b, H*W, n_filters, 2]
            out = torch.sum(region_features * region_param, 2).reshape(b, self.height, self.width, -1)  # [b, H, W, 2]
            out = out.permute(0, 3, 1, 2)
        else:
            out = self.output_conv(out)
        return out

class GlobalNet(nn.Module):
    def __init__(self, features=64, out_features=64, sizes=(1, 2, 4, 8), height=128, width=128):
        super().__init__()
        self.stages = []
        self.stages = nn.ModuleList([self._make_stage(features, size) for size in sizes])
        self.bottleneck = nn.Conv2d(features + features // 8 * 4, out_features, kernel_size=1)
        self.relu = nn.ReLU()

        self.deconvs = nn.ModuleList()
        for size in sizes:
            self.deconvs.append(SubPixelBlock(features // 8, upscale_factor=height // size))

    def _make_stage(self, features, size):
        prior = nn.AdaptiveAvgPool2d(output_size=(size, size))
        conv = nn.Conv2d(features, features // 8, kernel_size=1, bias=False)
        bn = nn.BatchNorm2d(features // 8)
        return nn.Sequential(prior, conv, bn)

    def forward(self, x):
        priors = [upsample(stage(x)) for stage, upsample in zip(self.stages, self.deconvs)]
        out = priors + [x]
        bottle = self.bottleneck(torch.cat(out, 1))
        return self.relu(bottle)

class SubPixelBlock(nn.Module):
    def __init__(self, in_channels, upscale_factor):
        super(SubPixelBlock, self).__init__()
        self.r = upscale_factor
        out_channels = in_channels * upscale_factor * upscale_factor
        self.conv = nn.Conv2d(in_channels,  out_channels, 1, 1, 0)
        self.ps = nn.PixelShuffle(upscale_factor)

    def forward(self, x):
        # x: [b, c, h, w]
        x = self.conv(x) # [b, c*r^2, h, w]
        out = self.ps(x) # [b, c, h*r, w*r]
        return out


class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class SEBlock(nn.Module):
    def __init__(self, in_features):
        super(SEBlock, self).__init__()

        conv_block = [nn.Conv2d(in_features, in_features, 3, 1, 1),
                      nn.BatchNorm2d(in_features),
                      nn.ReLU(inplace=True),
                      nn.Conv2d(in_features, in_features, 3, 1, 1),
                      nn.BatchNorm2d(in_features)]

        self.se = SELayer(in_features)
        self.conv_block = nn.Sequential(*conv_block)

    def forward(self, x):
        out = self.conv_block(x)
        out = self.se(out)
        return x + out