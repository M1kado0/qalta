"""Qalta acoustic model: causal Zipformer2 (icefall) with a CTC head."""

import contextlib
import os
import sys
import types

import torch
import torch.nn.functional as F
from torch import nn


def _stubs():
    """The vendored icefall files import k2, icefall and lhotse; supply the few symbols used."""

    def swoosh(x, offset, shift):
        return F.softplus(x - offset) - 0.08 * x - shift

    k2 = types.ModuleType("k2")
    for name, offset, shift in (("l", 4.0, 0.035), ("r", 1.0, 0.313261687)):
        forward = lambda x, o=offset, s=shift: swoosh(x, o, s)
        setattr(k2, f"swoosh_{name}", forward)
        setattr(k2, f"swoosh_{name}_forward", forward)
        setattr(k2, f"swoosh_{name}_forward_and_deriv",
                lambda x, o=offset, s=shift: (swoosh(x, o, s), torch.sigmoid(x - o) - 0.08))
    icefall, utils = types.ModuleType("icefall"), types.ModuleType("icefall.utils")
    utils.torch_autocast = lambda *a, **k: contextlib.nullcontext()
    icefall.utils = utils
    lhotse, lhotse_utils = types.ModuleType("lhotse"), types.ModuleType("lhotse.utils")
    lhotse_utils.fix_random_seed = torch.manual_seed
    lhotse.utils = lhotse_utils
    sys.modules.update({"k2": k2, "icefall": icefall, "icefall.utils": utils,
                        "lhotse": lhotse, "lhotse.utils": lhotse_utils})
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "zipformer"))


_stubs()
from optim import Eden, ScaledAdam  # noqa: E402
from scaling import ScheduledFloat  # noqa: E402,F401
from subsampling import Conv2dSubsampling  # noqa: E402
from zipformer import Zipformer2  # noqa: E402

VOCAB = 1024  # blank + 1023 BPE pieces
STREAM_CHUNK, STREAM_LEFT = 32, 128  # 640 ms chunk, 2.56 s left context


class Qalta(nn.Module):
    def __init__(self):
        super().__init__()
        dim = (144, 192, 224, 256, 224, 192)
        self.encoder = Zipformer2(
            output_downsampling_factor=2,
            downsampling_factor=(1, 2, 4, 8, 4, 2),
            num_encoder_layers=(2, 2, 2, 2, 2, 1),
            encoder_dim=dim,
            encoder_unmasked_dim=tuple(min(d, 192) for d in dim),
            query_head_dim=32,
            pos_head_dim=4,
            value_head_dim=12,
            pos_dim=48,
            num_heads=(4, 4, 4, 8, 4, 4),
            feedforward_dim=(320, 448, 512, 576, 512, 448),
            cnn_module_kernel=(31, 31, 15, 15, 15, 31),
            causal=True,
            chunk_size=(16, 32, 64, -1),  # -1 is the whole recording, as in the icefall recipe
            left_context_frames=(64, 128, 256, -1),
        )
        self.encoder_embed = Conv2dSubsampling(80, dim[0])
        self.ctc_output = nn.Linear(max(dim), VOCAB)

    def forward(self, features, lens):
        x, lens = self.encoder_embed(features, lens)
        mask = torch.arange(x.size(1), device=x.device)[None] >= lens[:, None]
        x, lens = self.encoder(x.permute(1, 0, 2), lens, mask)
        return self.ctc_output(x.permute(1, 0, 2)), lens

    def set_chunks(self, chunk, left):
        """Fix the chunking for evaluation: the STREAM values for live use, -1, -1 for a whole recording."""
        self.encoder.chunk_size = (chunk,)
        self.encoder.left_context_frames = (left,)

    def set_batch_count(self, count):
        """icefall schedules dropout and balancers by this (600 s of audio = 1 count)."""
        for module in self.modules():
            if hasattr(module, "batch_count"):
                module.batch_count = count
