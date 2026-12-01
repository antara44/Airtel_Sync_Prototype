"""Neural networks of ARENA (arXiv:2010.09467). Section numbers refer to the paper."""
import torch
from torch import nn


class LSTMNet(nn.Module):
    """VI-A legacy baseline: two stacked LSTM layers + FC."""
    def __init__(s, c, J=200, F=64):
        super().__init__()
        s.l = nn.LSTM(c, J, 2, batch_first=True)
        s.o = nn.Linear(J, 1)

    def forward(s, x):
        return s.o(s.l(x.transpose(1, 2))[0]).squeeze(-1)


class CNNLSTMNet(nn.Module):
    """VI-A / Fig 8a: two conv layers (F filters, kernel 3) -> LSTM(J) -> FC."""
    def __init__(s, c, J=200, F=64):
        super().__init__()
        s.c = nn.Sequential(nn.Conv1d(c, F, 3, padding=1), nn.ReLU(),
                            nn.Conv1d(F, F, 3, padding=1), nn.ReLU())
        s.l = nn.LSTM(F, J, batch_first=True)
        s.o = nn.Linear(J, 1)

    def forward(s, x):
        return s.o(s.l(s.c(x).transpose(1, 2))[0]).squeeze(-1)


class ConvLSTMNet(nn.Module):
    """VI-A / Fig 8b: convolution inside the LSTM gates; one step per input day."""
    def __init__(s, c, J=200, F=64):
        super().__init__()
        s.F = F
        s.g = nn.Conv1d(1 + F, 4 * F, 3, padding=1)
        s.o = nn.Conv1d(F, 1, 1)

    def forward(s, x):
        h = x.new_zeros(x.shape[0], s.F, x.shape[2])
        m = h
        for d in range(x.shape[1]):
            i, f, o, g = s.g(torch.cat([x[:, d:d + 1], h], 1)).chunk(4, 1)
            m = torch.sigmoid(f + 1) * m + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(m)
        return s.o(h).squeeze(1)


class SAE(nn.Module):
    """VI-B sparse autoencoder: event context -> 1 value. Only the encoder is used for inference."""
    def __init__(s, n, hidden=8):
        super().__init__()
        s.e = nn.Sequential(nn.Linear(n, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        s.d = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(), nn.Linear(hidden, n))

    def forward(s, x):
        z = s.e(x)
        return s.d(z), z


class ArenaNet(nn.Module):
    """VI-B / Fig 10: 2D-CNN (64, 128 filters, ReLU, dropout .2) -> flatten (+context)
    -> MLP 128, 64 -> linear."""
    def __init__(s, features, steps, out, ctx=0):
        super().__init__()
        s.c = nn.Sequential(nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(), nn.Dropout(.2),
                            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.Dropout(.2), nn.Flatten())
        s.m = nn.Sequential(nn.Linear(128 * features * steps + ctx, 128), nn.ReLU(),
                            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, out))

    def forward(s, x, ctx=None):
        h = s.c(x.unsqueeze(1))
        return s.m(h if ctx is None else torch.cat([h, ctx], 1))


class MatchForecaster(nn.Module):
    """Deck slide 5 "CNN-LSTM predictive provisioning". Fig 8a network with the paper's selected
    J=200, F=64, plus the 1-value SAE context code fed to every step.
    Sequence = 16 past + 8 future epochs (2 h, as in VI-C); output = the 8 future epochs, per zone."""
    def __init__(s, c, zones=2, past=16, tau=8, J=200, F=64):
        super().__init__()
        s.past = past
        s.c = nn.Sequential(nn.Conv1d(c + 1, F, 3, padding=1), nn.ReLU(),
                            nn.Conv1d(F, F, 3, padding=1), nn.ReLU())
        s.l = nn.LSTM(F, J, batch_first=True)
        s.o = nn.Linear(J, zones)

    def forward(s, x, code):
        x = torch.cat([x, code.unsqueeze(-1).expand(-1, 1, x.shape[2])], 1)
        return s.o(s.l(s.c(x).transpose(1, 2))[0][:, s.past:])          # (batch, tau, zones)
