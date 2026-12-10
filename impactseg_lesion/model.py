"""FusionUNet: the IMPACT-Seg-Lesion network (plain PyTorch, no KonfAI needed for inference).

Late fusion of the sequences: every present sequence goes alone through one shared residual encoder (nnU-Net ResEnc
layout, one channel, a (Z, Y, X) block). At every encoder stage the features of a case's present sequences are pooled
(mean and max over the sequences, concatenated, then a 1x1 convolution back to the stage width), which is invariant to
the order and the number of sequences: a missing sequence is simply not in the set, and the network is never told
the modality. One U-Net decoder reads the fused features. The last layer gives 3 maps: 2 segmentation logits
(background, lesion) and 1 lesion-centre heatmap logit.

Interactive networks add a prompt encoder: it reads the prompt maps (prompts.PROMPT_CHANNELS) and adds its features
to the fused image features of every stage, through a learnt per-channel gate (0 at the start of the fine-tuning, so
the network started as the detector). encode() and decode() split the forward pass at that addition, so an interactive
session encodes the images once and decodes once per interaction.

Deep-supervision heads (training only) are kept so that checkpoints load as they are; their channels (3 and beyond)
are dropped by the inference code.
"""
import torch
from torch import nn


def conv_cls(dim: int):
    return nn.Conv3d if dim == 3 else nn.Conv2d


def norm(c: int, dim: int) -> nn.Module:
    return (nn.InstanceNorm3d if dim == 3 else nn.InstanceNorm2d)(c, affine=True)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1, dim: int = 3) -> None:
        super().__init__()
        conv = conv_cls(dim)
        self.conv1 = conv(cin, cout, 3, stride, 1, bias=False)
        self.n1 = norm(cout, dim)
        self.conv2 = conv(cout, cout, 3, 1, 1, bias=False)
        self.n2 = norm(cout, dim)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.skip = None if (cin == cout and stride == 1) else nn.Sequential(
            conv(cin, cout, 1, stride, bias=False), norm(cout, dim))

    def forward(self, x):
        y = self.act(self.n1(self.conv1(x)))
        y = self.n2(self.conv2(y))
        return self.act(y + (x if self.skip is None else self.skip(x)))


class Encoder(nn.Module):
    """Residual encoder: stage 0 at full resolution, then stride 2 at each stage (nnU-Net ResEnc layout)."""

    def __init__(self, in_channels: int, features: list[int], blocks: list[int], dim: int = 3) -> None:
        super().__init__()
        self.stem = nn.Sequential(conv_cls(dim)(in_channels, features[0], 3, 1, 1, bias=False),
                                  norm(features[0], dim), nn.LeakyReLU(0.01, inplace=True))
        stages, cin = [], features[0]
        for i, (f, b) in enumerate(zip(features, blocks)):
            layers = [ResBlock(cin, f, 1 if i == 0 else 2, dim)] + [ResBlock(f, f, 1, dim) for _ in range(b - 1)]
            stages.append(nn.Sequential(*layers))
            cin = f
        self.stages = nn.ModuleList(stages)

    def forward(self, x):
        x = self.stem(x)
        out = []
        for s in self.stages:
            x = s(x)
            out.append(x)
        return out


class SetFusion(nn.Module):
    """Mean and max over the present sequences of each case, concatenated, 1x1 conv to the stage width."""

    def __init__(self, c: int, dim: int = 3) -> None:
        super().__init__()
        self.proj = nn.Sequential(conv_cls(dim)(2 * c, c, 1, bias=False), norm(c, dim),
                                  nn.LeakyReLU(0.01, inplace=True))

    def forward(self, feats: torch.Tensor, owner: torch.Tensor, batch: int) -> torch.Tensor:
        # feats (N, C, *spatial) for the N present (case, sequence) pairs; owner (N,) = their case index
        shape = (batch,) + tuple(feats.shape[1:])
        ones = (1,) * (feats.dim() - 1)
        count = torch.zeros(batch, device=feats.device, dtype=feats.dtype).index_add_(
            0, owner, torch.ones_like(owner, dtype=feats.dtype))
        mean = torch.zeros(shape, device=feats.device, dtype=feats.dtype).index_add_(0, owner, feats)
        mean = mean / count.clamp(min=1).view(-1, *ones)
        if batch == 1 and len(owner):
            mx = feats.amax(0, keepdim=True)
        else:  # the max over each case's sequences (a case without any keeps the dtype's minimum)
            mx = torch.full(shape, torch.finfo(feats.dtype).min, device=feats.device, dtype=feats.dtype)
            for b in range(batch):
                sel = owner == b
                if bool(sel.any()):
                    mx[b] = feats[sel].amax(0)
        return self.proj(torch.cat([mean, mx], 1))


class PromptEncoder(nn.Module):
    """Prompt maps -> one feature map per stage (same widths and strides as the image encoder), each multiplied by a
    learnt per-channel gate."""

    def __init__(self, in_channels: int, features: list[int], dim: int = 3) -> None:
        super().__init__()
        self.stem = nn.Sequential(conv_cls(dim)(in_channels, features[0], 3, 1, 1, bias=False),
                                  norm(features[0], dim), nn.LeakyReLU(0.01, inplace=True))
        cins = [features[0]] + features[:-1]
        self.stages = nn.ModuleList(ResBlock(c, f, 1 if i == 0 else 2, dim)
                                    for i, (c, f) in enumerate(zip(cins, features)))
        self.gates = nn.ParameterList(nn.Parameter(torch.zeros(f)) for f in features)

    def forward(self, prompt):
        x, out = self.stem(prompt), []
        for stage, gate in zip(self.stages, self.gates):
            x = stage(x)
            out.append(x * gate.view(1, -1, *(1,) * (x.dim() - 2)))
        return out


class UpBlock(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int, dim: int = 3) -> None:
        super().__init__()
        self.up = (nn.ConvTranspose3d if dim == 3 else nn.ConvTranspose2d)(cin, cskip, 2, 2, bias=False)
        self.block = ResBlock(2 * cskip, cout, 1, dim)

    def forward(self, x, skip):
        return self.block(torch.cat([self.up(x), skip], 1))


class Head(nn.Module):
    """Last 1x1 convolution (2 segmentation logits, 1 heatmap logit) plus a learnt per-output offset."""

    def __init__(self, cin: int, cout: int = 3, dim: int = 3) -> None:
        super().__init__()
        self.conv = conv_cls(dim)(cin, cout, 1)
        self.prior = nn.Parameter(torch.tensor([0.0, 0.0, -2.19][:cout]))

    def forward(self, x):
        return self.conv(x) + self.prior.view(1, -1, *(1,) * (x.dim() - 2))


class FusionUNet(nn.Module):
    """Inputs: image (B, S, Z, Y, X) with up to S sequences (zeros where absent), present (B, S) in {0, 1}, and for an
    interactive network prompt (B, prompt_channels, Z, Y, X). Output (B, 3 [+ 2 x deep_supervision], Z, Y, X):
    channels 0-1 segmentation logits, 2 heatmap logit. Block sizes must be multiples of 2^(len(features) - 1)."""

    def __init__(self, in_channels: int, features: list[int], blocks: list[int], out_channels: int = 3,
                 dim: int = 3, prompt_channels: int = 0, deep_supervision: int = 0) -> None:
        super().__init__()
        if deep_supervision > len(features) - 2:
            raise ValueError(f"deep_supervision {deep_supervision}: at most {len(features) - 2} coarser levels")
        self.dim = dim
        self.features = list(features)
        self.deep_supervision = deep_supervision
        self.encoder = Encoder(in_channels, features, blocks, dim)
        self.fusion = nn.ModuleList(SetFusion(f, dim) for f in features)
        self.prompt = PromptEncoder(prompt_channels, features, dim) if prompt_channels else None
        self.ups = nn.ModuleList(UpBlock(features[i + 1], features[i], features[i], dim)
                                 for i in reversed(range(len(features) - 1)))
        self.head = Head(features[0], out_channels, dim)
        self.ds_heads = nn.ModuleList(conv_cls(dim)(features[k], 2, 1) for k in range(1, deep_supervision + 1))

    @property
    def prompt_channels(self) -> int:
        return 0 if self.prompt is None else self.prompt.stem[0].in_channels

    @property
    def multiple(self) -> int:
        """Block sizes must be multiples of this (the encoder halves the grid len(features) - 1 times)."""
        return 2 ** (len(self.features) - 1)

    def encode(self, image: torch.Tensor, present: torch.Tensor) -> list[torch.Tensor]:
        """The fused image features of every stage (what the prompts are added to)."""
        b, s = present.shape
        mask = present > 0.5
        mask[mask.sum(1) == 0, 0] = True  # never an empty set
        owner = torch.arange(b, device=image.device).repeat_interleave(mask.sum(1))
        x = image[mask]  # (N, Z, Y, X), case-major order matching owner
        if self.dim == 3 and x.dim() == 4:
            x = x.unsqueeze(1)  # one channel per sequence
        return [f(e, owner, b) for f, e in zip(self.fusion, self.encoder(x))]

    def decode(self, skips: list[torch.Tensor], prompt: torch.Tensor | None = None) -> torch.Tensor:
        if self.prompt is not None and prompt is not None:
            skips = [sk + p for sk, p in zip(skips, self.prompt(prompt))]
        y = skips[-1]
        levels = []
        for up, skip in zip(self.ups, reversed(skips[:-1])):
            y = up(y, skip)
            levels.append(y)
        out = self.head(y)
        if not self.deep_supervision or not self.training:
            return out
        coarse = [nn.functional.interpolate(h(levels[-2 - k]), size=out.shape[2:], mode="nearest")
                  for k, h in enumerate(self.ds_heads)]
        return torch.cat([out, *coarse], 1)

    def forward(self, image: torch.Tensor, present: torch.Tensor, prompt: torch.Tensor | None = None) -> torch.Tensor:
        return self.decode(self.encode(image, present), prompt)
