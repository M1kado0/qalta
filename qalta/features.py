"""Causal 80-bin log-mel on 16 kHz audio: 25 ms window, 10 ms hop, no padding, no utterance statistics."""

import numpy as np
import torch

RATE, WINDOW, HOP, FFT, MELS = 16000, 400, 160, 512, 80
FLOOR = 1.1920929e-07  # audio stays in [-1, 1], the range of the icefall fbank the model recipe was tuned on


def mel_filters():
    def hz_to_mel(f):
        return 1127.0 * np.log1p(f / 700.0)

    freqs = hz_to_mel(np.linspace(0, RATE / 2, FFT // 2 + 1))
    points = np.linspace(hz_to_mel(20.0), hz_to_mel(RATE / 2 - 400.0), MELS + 2)
    up = (freqs - points[:-2, None]) / (points[1:-1] - points[:-2])[:, None]
    down = (points[2:, None] - freqs) / (points[2:] - points[1:-1])[:, None]
    return torch.from_numpy(np.maximum(0, np.minimum(up, down))).float()


class LogMel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("filters", mel_filters())
        self.register_buffer("window", torch.hann_window(WINDOW, periodic=False))

    def forward(self, audio, samples):
        """audio: (N, samples) in [-1, 1]. Returns (N, frames, 80) and frame counts."""
        frames = audio.unfold(1, WINDOW, HOP)
        frames = frames - frames.mean(-1, keepdim=True)
        frames = torch.cat([frames[..., :1] * 0.03, frames[..., 1:] - 0.97 * frames[..., :-1]], -1)
        power = torch.fft.rfft(frames * self.window, n=FFT).abs().square()
        mel = torch.matmul(power, self.filters.t()).clamp(min=FLOOR).log()
        return mel, (samples - WINDOW) // HOP + 1
