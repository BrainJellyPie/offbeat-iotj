"""Duration network, which is trained with simulated devices only."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DELTA, NETWORK_UPDATES, NETWORKS
from .likelihood import COMPONENTS, PAUSES, QUANTILES

N_QUANTILES = len(QUANTILES)
LIMIT = float(np.log(DELTA))           # durations below DELTA count as DELTA
MEAN = N_QUANTILES + 2 * (COMPONENTS + PAUSES) + 1  # position of the mean in z


class _Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GLU(),
                               nn.Dropout(0.1), nn.Linear(width, width))

    def forward(self, h):
        return h + self.f(h)


class _Network(nn.Module):
    """The outputs are corrections to the values of the semi-Markov likelihood,
    which are multiplied by learned factors between 0 and 1."""

    def __init__(self, dim_x, dim_z, width=160, depth=4):
        super().__init__()
        self.input = nn.Linear(dim_x + dim_z, width)
        self.blocks = nn.Sequential(*[_Block(width) for _ in range(depth)])
        self.quantiles = nn.Linear(width, N_QUANTILES)
        self.mean = nn.Linear(width, 1)
        self.factor = nn.Linear(width, N_QUANTILES)

    def forward(self, x, z, q0, mean0):
        h = self.blocks(self.input(torch.cat([x, z], 1)))
        q, mean = self.quantiles(h), self.mean(h)[:, 0]
        g = torch.sigmoid(self.factor(h) + 1)
        q, mean = g * q0 + q, g.mean(1) * mean0 + mean
        return torch.sort(q, 1)[0], mean


class DurationNetwork:
    """Network with the scaling of its inputs."""

    def __init__(self, scaling, state=None):
        self.scaling = scaling
        self.net = _Network(len(scaling[0]), len(scaling[2]))
        if state is not None:
            self.net.load_state_dict(state)
            self.net.eval()

    def inputs(self, x, z):
        mx, sx, mz, sz = self.scaling
        return (((x - mx) / sx).clamp(-6, 6), ((z - mz) / sz).clamp(-6, 6),
                z[:, :N_QUANTILES], z[:, MEAN])

    def __call__(self, x, z):
        """Log quantiles and log mean duration for each row of the features."""
        with torch.no_grad():
            q, mean = self.net(*self.inputs(torch.tensor(np.atleast_2d(x)),
                                            torch.tensor(np.atleast_2d(z))))
        return q.numpy(), mean.numpy()


def train_network(data, seed, updates=NETWORK_UPDATES, batch=256, rate=2e-3):
    """data: arrays x, z, ratio, quantiles, mean, rate of the simulated devices.
    The first tenth of the devices serves to select the best state, which is
    examined after every 200 updates."""
    D = {k: torch.tensor(data[k]) for k in ("x", "z", "ratio", "quantiles", "mean", "rate")}
    target = D["quantiles"].clamp(min=LIMIT)
    X, Z = D["x"], D["z"]
    scaling = X.mean(0), X.std(0) + 1e-3, Z.mean(0), Z.std(0) + 1e-3
    torch.manual_seed(seed)
    model = DurationNetwork(scaling)
    net, inputs = model.net, model.inputs(X, Z)
    optimizer = torch.optim.AdamW(net.parameters(), rate, weight_decay=2e-2)
    n, best = len(X), (9.0, None)
    held = n // 10
    for step in range(updates):
        for group in optimizer.param_groups:
            group["lr"] = (rate * min(1, (step + 1) / 200)
                           * (0.5 + 0.5 * np.cos(np.pi * step / updates)))
        i = torch.randint(held, n, (batch,))
        q, mean = net(*[a[i] for a in inputs])
        loss = (F.smooth_l1_loss(q, target[i], beta=0.1)
                + 0.5 * F.smooth_l1_loss(mean, D["mean"][i], beta=0.1)
                + 0.5 * F.smooth_l1_loss(D["ratio"][i] - mean, D["rate"][i], beta=0.1))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        if step % 200 == 199:
            net.eval()
            with torch.no_grad():
                q, mean = net(*[a[:held] for a in inputs])
                error = ((q.clamp(min=LIMIT) - target[:held]).abs().mean().item()
                         + (D["ratio"][:held] - mean - D["rate"][:held]).abs().mean().item())
            net.train()
            if error < best[0]:
                best = error, {k: p.clone() for k, p in net.state_dict().items()}
    net.load_state_dict(best[1])
    net.eval()
    return model


class Ensemble:
    """Average of several networks with different initial values."""

    def __init__(self, models):
        self.models = models

    def __call__(self, x, z):
        out = [m(x, z) for m in self.models]
        return tuple(np.mean([o[i] for o in out], 0) for i in (0, 1))

    @classmethod
    def train(cls, data, repetition=0, updates=NETWORK_UPDATES):
        return cls([train_network(data, 100 * repetition + k, updates) for k in range(NETWORKS)])

    def save(self, path):
        torch.save([dict(scaling=m.scaling, state=m.net.state_dict()) for m in self.models], path)

    @classmethod
    def load(cls, path):
        return cls([DurationNetwork(**m) for m in torch.load(path)])
