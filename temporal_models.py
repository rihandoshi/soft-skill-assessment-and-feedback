"""
temporal_models.py  -  temporal models for per-second facial-behaviour sequences, built for explainability.

Design (each choice exists so an explainability layer can be added without retraining):
  1. GroupEncoder: every named channel group (au, gaze, mouth, ...) has its own input projection.
     `group_keep` (B x G, 0/1) switches whole groups off -> used for group-dropout during training and for
     group-occlusion attributions at explanation time ("what if the model could not see gaze?").
  2. Backbone over time: 'tcn' (dilated residual CNN), 'gru' (2-layer BiGRU), 'transformer'.
  3. Multi-head attention pooling: per-second weights (B x heads x T) are returned -> "which seconds mattered".
  4. Additive output:  pred = visual_part (from the sequence) + length_part (linear in log length, face rate).
     The two parts are returned separately, so the length effect is always visible next to the visual signal.
  5. forward() returns a dict: pred, visual, length, attn, embedding.

Also holds the shared preprocessing (normalisation fitted on TRAIN) used by training and inference.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- preprocessing (shared)
def fit_norm(X, lengths, train_mask, channels):
    """Per-channel mean/std over TRAIN frames that exist and are not NaN. 'valid' stays unscaled."""
    T = X.shape[1]
    exists = np.arange(T)[None, :] < lengths[:, None]
    sel = X[train_mask][exists[train_mask]]  # [frames, C]
    mean = np.nanmean(sel, axis=0)
    std = np.nanstd(sel, axis=0)
    std[~np.isfinite(std) | (std < 1e-6)] = 1.0
    mean[~np.isfinite(mean)] = 0.0
    if "valid" in list(channels):
        k = list(channels).index("valid")
        mean[k], std[k] = 0.0, 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def apply_norm(X, lengths, mean, std, clip=6.0):
    Xn = (X - mean) / std
    Xn = np.nan_to_num(Xn, nan=0.0)          # missing -> train mean (0); 'valid' channel tells the model
    Xn = np.clip(Xn, -clip, clip)
    T = X.shape[1]
    exists = np.arange(T)[None, :] < np.maximum(lengths, 1)[:, None]
    Xn[~exists] = 0.0
    return Xn.astype(np.float32), exists


# ---------------------------------------------------------------- building blocks
class GroupEncoder(nn.Module):
    def __init__(self, group_index, d_group, d_model, dropout):
        super().__init__()
        self.names = list(group_index)
        for i, n in enumerate(self.names):
            self.register_buffer(f"idx_{i}", torch.tensor(group_index[n], dtype=torch.long), persistent=False)
        self.proj = nn.ModuleList([nn.Linear(len(group_index[n]), d_group) for n in self.names])
        self.mix = nn.Sequential(nn.Linear(d_group * len(self.names), d_model), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x, group_keep=None):
        parts = []
        for i, p in enumerate(self.proj):
            h = p(x.index_select(-1, getattr(self, f"idx_{i}")))
            if group_keep is not None:
                h = h * group_keep[:, i, None, None]
            parts.append(h)
        return self.mix(torch.cat(parts, -1))


class TCN(nn.Module):
    def __init__(self, d, depth, kernel, dropout):
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(depth):
            dil = 2 ** (i % 4)
            pad = dil * (kernel - 1) // 2
            self.blocks.append(nn.ModuleDict(dict(
                c1=nn.Conv1d(d, d, kernel, padding=pad, dilation=dil),
                c2=nn.Conv1d(d, d, kernel, padding=pad, dilation=dil),
                norm=nn.LayerNorm(d), drop=nn.Dropout(dropout))))

    def forward(self, h, m):
        mf = m[..., None].float()
        for b in self.blocks:
            r = h.transpose(1, 2)
            r = b["drop"](F.gelu(b["c1"](r)))
            r = b["drop"](b["c2"](r)).transpose(1, 2)
            h = b["norm"](h + r) * mf
        return h


class BiGRU(nn.Module):
    def __init__(self, d, depth, dropout):
        super().__init__()
        self.gru = nn.GRU(d, d // 2, num_layers=depth, batch_first=True, bidirectional=True,
                          dropout=dropout if depth > 1 else 0.0)
        self.norm = nn.LayerNorm(d)

    def forward(self, h, m):
        lens = m.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(h, lens, batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=h.shape[1])
        return self.norm(out + h) * m[..., None].float()


class Transformer(nn.Module):
    def __init__(self, d, depth, heads, dropout, max_len=1024):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len)[:, None]
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, h, m):
        h = h + self.pe[: h.shape[1]][None]
        h = self.enc(h, src_key_padding_mask=~m)
        return self.norm(h) * m[..., None].float()


class AttnPool(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, heads))

    def forward(self, h, m):
        s = self.score(h).masked_fill(~m[..., None], -1e4)  # B,T,H
        w = torch.softmax(s, dim=1)
        pooled = torch.einsum("bth,btd->bhd", w, h).reshape(h.shape[0], -1)
        return pooled, w.transpose(1, 2)                     # attn: B,H,T


# ---------------------------------------------------------------- full model
# Round 2: smaller and more regularised (the 0.25-1.1M-parameter round-1 models peaked at epoch 6-12,
# i.e. they memorised 231 training people almost immediately). Override with --d-model/--depth/--dropout.
# TCN with depth 4 and dilations 1,2,4,8 (kernel 5) sees ~121 steps = ~24 s at 5 fps.
ARCH_DEFAULTS = {
    "tcn": dict(d_model=64, depth=4, kernel=5, dropout=0.4),
    "gru": dict(d_model=64, depth=2, dropout=0.4),
    "transformer": dict(d_model=64, depth=2, heads=4, dropout=0.4),
}


class TemporalScorer(nn.Module):
    def __init__(self, group_index, n_static, n_out, arch="tcn", d_group=16, pool_heads=4, **cfg):
        super().__init__()
        c = {**ARCH_DEFAULTS[arch], **cfg}
        d, drop = c["d_model"], c["dropout"]
        self.arch, self.group_names = arch, list(group_index)
        self.encoder = GroupEncoder(group_index, d_group, d, drop)
        if arch == "tcn":
            self.backbone = TCN(d, c["depth"], c["kernel"], drop)
        elif arch == "gru":
            self.backbone = BiGRU(d, c["depth"], drop)
        elif arch == "transformer":
            self.backbone = Transformer(d, c["depth"], c["heads"], drop)
        else:
            raise ValueError(arch)
        self.pool = AttnPool(d, pool_heads)
        self.visual_head = nn.Sequential(nn.LayerNorm(d * pool_heads), nn.Dropout(drop),
                                         nn.Linear(d * pool_heads, d), nn.GELU(), nn.Dropout(drop),
                                         nn.Linear(d, n_out))
        self.length_head = nn.Linear(n_static, n_out)

    def forward(self, x, m, static, group_keep=None):
        h = self.encoder(x, group_keep) * m[..., None].float()
        h = self.backbone(h, m)
        pooled, attn = self.pool(h, m)
        visual = self.visual_head(pooled)
        length = self.length_head(static)
        return dict(pred=visual + length, visual=visual, length=length, attn=attn, embedding=pooled)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
