"""Comparison networks that receive the sequence of samples: GRU-D, mTAN, and a
Transformer. They learn from the same simulated devices as OFFBEAT."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .likelihood import QUANTILES
from .network import LIMIT
from .schedules import on_time_ratio

WINDOW, MAX_WINDOWS, TRAINING_WINDOWS = 64, 140, 20
N_QUANTILES = len(QUANTILES)


def windows(t, b):
    """Inputs of the samples in windows of 64 and the times within the windows."""
    g = np.diff(t, prepend=t[0] - 1.0)
    n = max(1, len(t) // WINDOW)
    b, g = b[:n * WINDOW], g[:n * WINDOW]
    if len(b) < WINDOW:
        missing = WINDOW - len(b)
        b, g = np.r_[b, np.zeros(missing)], np.r_[g, np.ones(missing)]
    log_g = np.log(np.maximum(g, 1e-3))
    change = np.r_[0, np.abs(np.diff(b))]
    x = np.stack([b, log_g, change, b * log_g], 1).reshape(n, WINDOW, 4)
    return x.astype(np.float32), np.cumsum(g.reshape(n, WINDOW), 1).astype(np.float32)


def summary_inputs(t, b, length):
    return [np.log(on_time_ratio(b, length) + 1e-5), np.log(t[-1]) / 8, np.log(b.sum() + 1) / 8]


class SequenceNetwork(nn.Module):
    def __init__(self, kind, width=64):
        super().__init__()
        self.kind = kind
        self.input = nn.Linear(4, width)
        self.position = nn.Parameter(torch.randn(1, WINDOW, width) * 0.02)
        if kind == "Transformer":
            layer = nn.TransformerEncoderLayer(width, 4, 128, 0.05, batch_first=True,
                                               norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        elif kind == "GRU-D":
            self.cell = nn.GRUCell(width, width)
            self.decay = nn.Linear(1, width)
        elif kind == "mTAN":
            self.frequency = nn.Linear(1, width)
            self.trend = nn.Linear(1, 1)
            self.reference = nn.Parameter(torch.linspace(0, 1, 16))
            self.query = nn.Linear(width, width)
            self.key = nn.Linear(width, width)
            self.recurrent = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(width, 1)
        self.output = nn.Sequential(
            nn.Linear(2 * width + 3, 160), nn.SiLU(), nn.Dropout(0.05),
            nn.Linear(160, 160), nn.SiLU(), nn.Linear(160, N_QUANTILES + 1))

    def encode(self, x, time):
        """One vector for each window."""
        h = self.input(x)
        if self.kind == "Transformer":
            return self.encoder(h + self.position).mean(1)
        if self.kind == "GRU-D":
            state, total = torch.zeros(len(x), h.shape[2]), 0
            for j in range(WINDOW):
                state = state * torch.exp(-F.relu(self.decay(x[:, j, 1:2].exp())))
                state = self.cell(h[:, j], state)
                total = total + state
            return total / WINDOW
        end = time[:, -1:, None] + 1e-6

        def embedding(z):
            return torch.cat([z, torch.sin(self.frequency(z)[..., 1:])], -1)

        query = self.query(embedding(self.reference[None, :, None] * end))
        key = self.key(embedding(time[..., None]))
        weights = torch.softmax(query @ key.transpose(1, 2) / 8.0, -1)
        return self.recurrent(weights @ h)[0].mean(1)

    def forward(self, x, time, device, n, summary):
        """device: index of the device that each window belongs to; n: devices."""
        h = self.encode(x, time)
        w = torch.exp(self.attention(h)[:, 0].clamp(-8, 8))
        zeros = torch.zeros(n, h.shape[1])
        weighted = zeros.index_add(0, device, h * w[:, None])
        plain = zeros.index_add(0, device, h)
        total = torch.zeros(n).index_add(0, device, w)
        count = torch.zeros(n).index_add(0, device, torch.ones(len(w)))
        out = self.output(torch.cat([weighted / total[:, None], plain / count[:, None],
                                     summary], 1))
        steps = torch.cumsum(F.softplus(out[:, 1:N_QUANTILES]), 1)
        return torch.cat([out[:, :1], out[:, :1] + steps], 1), out[:, N_QUANTILES]

    def estimate(self, t, b, length):
        x, time = windows(t, b)
        k = np.linspace(0, len(x) - 1, min(MAX_WINDOWS, len(x))).astype(int)
        summary = torch.tensor(np.array([summary_inputs(t, b, length)], np.float32))
        with torch.no_grad():
            q, mean = self(torch.tensor(x[k]), torch.tensor(time[k]),
                           torch.zeros(len(k), dtype=torch.long), 1, summary)
        mean = float(mean[0])
        return q[0].numpy(), float(np.log(on_time_ratio(b, length) + 1e-9) - mean), mean


def train_sequence_network(kind, examples, seed, updates, batch=32):
    """examples: list of (samples, log quantiles, log mean duration)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    inputs = [windows(s[0], s[1]) for s, _, _ in examples]
    summary = np.array([summary_inputs(*s) for s, _, _ in examples], np.float32)
    quantiles = np.maximum(np.stack([q for _, q, _ in examples]), LIMIT).astype(np.float32)
    means = np.array([m for _, _, m in examples], np.float32)
    net = SequenceNetwork(kind)
    optimizer = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    held = len(examples) // 12                # devices that are not used here
    for step in range(updates):
        for group in optimizer.param_groups:
            group["lr"] = (2e-3 * min(1, (step + 1) / 100)
                           * (0.5 + 0.5 * math.cos(math.pi * step / updates)))
        chosen = rng.integers(held, len(examples), batch)
        xs, times, index = [], [], []
        for j, i in enumerate(chosen):
            x, time = inputs[i]
            k = (np.arange(len(x)) if len(x) <= TRAINING_WINDOWS
                 else rng.choice(len(x), TRAINING_WINDOWS, replace=False))
            xs.append(x[k])
            times.append(time[k])
            index += [j] * len(k)
        q, mean = net(torch.tensor(np.concatenate(xs)), torch.tensor(np.concatenate(times)),
                      torch.tensor(index), batch, torch.tensor(summary[chosen]))
        loss = (F.smooth_l1_loss(q, torch.tensor(quantiles[chosen]), beta=0.1)
                + 0.5 * F.smooth_l1_loss(mean, torch.tensor(means[chosen]), beta=0.1))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
    net.eval()
    return net


def save(net, path):
    torch.save(dict(kind=net.kind, state=net.state_dict()), path)


def load(path):
    saved = torch.load(path)
    net = SequenceNetwork(saved["kind"])
    net.load_state_dict(saved["state"])
    net.eval()
    return net
