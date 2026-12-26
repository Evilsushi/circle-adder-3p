"""Circle adder: a 3-parameter hand-coded transformer for 10-digit addition (AdderBoard format).

Nothing is trained; every weight is set by hand and built from three numbers: th = 94, wv = 2, kap = 10.

Input format: a and b as 11 digits each, least significant digit first (one leading zero pad), no separator.
The 11 sum digits are generated one at a time by plain greedy decoding; the first one is predicted at b's last pad.

Model: 1 layer, d_model 7, 2 causal attention heads, ReLU MLP with 4 hidden units, linear output head.
  positional encoding  fixed (not counted): angle 2 pi p / 11 as (cos, sin), plus an is-input flag (p < 22)
  embedding            the digit value (index table, counted as structure)
  query angles         the query predicting sum digit k sits at position 21 + k, whose angle is that of column k - 1
  head 1               query rotated by 45 degrees (rc = rs = th; one column is 32.7 deg, half a column 16.4 deg)
                       -> column k: a_k + b_k
  head 2               query on its own angle -> column k - 1: a_{k-1} + b_{k-1} (the zero pads for k = 0)
                       the is-input bonus (th) on both heads excludes generated digits
  values               wv = 2: the mean of two digits times 2 is their sum
  MLP                  z = (a_{k-1} + b_{k-1}) - s_{k-1}, where s_{k-1} is the digit just emitted
                       carry c = relu(z) - relu(z - 1)
                       wrap  w = relu(u) - relu(u - 1), u = kap (a_k + b_k) + z - th
                       m = c - kap w
  output head          logit_j = wv j t - j^2 with t = a_k + b_k + m (a parabola peaking at the sum digit)
The carry is never passed between steps in Python: each step re-derives it from the previous output token.
Unique parameters: th (attention sharpness, query rotation, is-input bonus and wrap threshold), wv, kap.
"""
import math

import torch
from torch import nn

A = 2 * math.pi / 11
VAL, C, S, ISIN, H1, H2, M = range(7)
SLOTS = {'rc': 'th', 'rs': 'th', 'd2': 'th', 'bonus': 'th', 'wv': 'wv', 'kap': 'kap', 'th': 'th'}          # slot -> parameter name (ties)
INIT = {'th': 94.0, 'wv': 2.0, 'kap': 10.0}
MLP_UNITS = 4


class Adder(nn.Module):
    def __init__(self, dtype=torch.float64):
        super().__init__()
        self.dt = dtype
        self.p = nn.ParameterDict({k: nn.Parameter(torch.tensor(v, dtype=dtype)) for k, v in INIT.items()})
        q = torch.arange(40, dtype=dtype)
        self.register_buffer("pe", torch.stack([torch.cos(A * q), torch.sin(A * q), (q < 22).to(dtype)], 1))

    def s(self, name):
        return self.p[SLOTS[name]]

    def weights(self):
        z = lambda *sh: torch.zeros(*sh, dtype=self.dt)
        rc, rs, d2, bonus, wv, kap, th = (self.s(n) for n in ("rc", "rs", "d2", "bonus", "wv", "kap", "th"))
        one = torch.ones((), dtype=self.dt)
        E = z(10, 7); E[:, VAL] = torch.arange(10, dtype=self.dt)
        Wk = z(3, 7); Wk[0, C] = one; Wk[1, S] = one; Wk[2, ISIN] = one
        Wq1 = z(3, 7); Wq1[0, C] = rc; Wq1[0, S] = -rs; Wq1[1, C] = rs; Wq1[1, S] = rc
        Wq2 = z(3, 7); Wq2[0, C] = d2; Wq2[1, S] = d2
        bq = z(3); bq[2] = bonus
        Wv = z(1, 7); Wv[0, VAL] = wv
        Wo1 = z(7, 1); Wo1[H1, 0] = one
        Wo2 = z(7, 1); Wo2[H2, 0] = one
        if MLP_UNITS == 4:
            W1 = z(4, 7); b1 = z(4); W2 = z(7, 4)
            W1[0, H2], W1[0, VAL] = one, -one
            W1[1, H2], W1[1, VAL], b1[1] = one, -one, -one
            W1[2, H1], W1[2, H2], W1[2, VAL], b1[2] = kap, one, -one, -th
            W1[3, H1], W1[3, H2], W1[3, VAL], b1[3] = kap, one, -one, -th - one
            W2[M, 0], W2[M, 1], W2[M, 2], W2[M, 3] = one, -one, -kap, kap
        else:
            W1 = z(2, 7); b1 = z(2); W2 = z(7, 2)
            W1[0, H1], W1[0, H2], W1[0, VAL], b1[0] = kap, one, -one, -th
            W1[1, H1], W1[1, H2], W1[1, VAL], b1[1] = kap, one, -one, -th - one
            W2[M, 0], W2[M, 1] = -kap, kap
        j = torch.arange(10, dtype=self.dt)
        Wu = z(10, 7); Wu[:, H1] = wv * j; Wu[:, M] = wv * j
        if MLP_UNITS == 2:                                   # carry z / kap read straight by the head
            Wu[:, H2] = wv * j / kap; Wu[:, VAL] = -wv * j / kap
        bu = -j ** 2
        return dict(E=E, Wk=Wk, Wq1=Wq1, Wq2=Wq2, bq=bq, Wv=Wv, Wo1=Wo1, Wo2=Wo2, W1=W1, b1=b1, W2=W2, Wu=Wu, bu=bu)

    def forward(self, ids):                                  # (B, T) token ids -> (B, T, 10) logits
        W = self.weights()
        T = ids.shape[1]
        x = W["E"][ids]
        x = x + torch.cat([torch.zeros(T, 1, dtype=self.dt), self.pe[:T], torch.zeros(T, 3, dtype=self.dt)], 1)
        k = x @ W["Wk"].T
        v = x @ W["Wv"].T
        mask = torch.ones(T, T, dtype=torch.bool).tril()
        att = 0
        for Wq, Wo in ((W["Wq1"], W["Wo1"]), (W["Wq2"], W["Wo2"])):
            q = x @ Wq.T + W["bq"]
            sc = (q @ k.transpose(1, 2)).masked_fill(~mask, float("-inf"))
            att = att + (sc.softmax(-1) @ v) @ Wo.T
        x = x + att
        x = x + torch.relu(x @ W["W1"].T + W["b1"]) @ W["W2"].T
        return x @ W["Wu"].T + W["bu"]


def build_model():
    m = Adder()
    meta = {"name": "Circle adder (3p, hand-coded)", "author": "Evilsushi", "params": len(INIT),
            "architecture": "1L decoder, d=7, 2 heads, ReLU MLP 4 hidden, parabolic head",
            "tricks": ['no separator', 'carry threshold 0', 'one-ramp wrap on 10 H1 + z', 'head slope tied to value weight', 'head 2 / is-input bonus reuse rc', 'attention sharpness = wrap threshold', '45-degree rotation (rs = rc)']}
    return m, meta


@torch.no_grad()
def add(model, a, b):
    seq = [int(c) for c in str(a).rjust(11, "0")[::-1]] + [int(c) for c in str(b).rjust(11, "0")[::-1]]
    for _ in range(11):                                       # generic greedy autoregressive decoding
        seq.append(int(model(torch.tensor([seq]))[0, -1].argmax()))
    return int("".join(map(str, seq[22:][::-1])))
