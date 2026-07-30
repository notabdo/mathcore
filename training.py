"""MathCore v0.2 (role embeddings fix) — Kaggle single-file edition. انسخ الخلية وشغّل.

MODE:  "smoke" فحص سريع | "train" تدريب كامل | "eval" جدول R×خانات | "diag" تشريح الأخطاء
ملاحظة: eval/diag بيقروا CKPT — انسخ الملف الأول لو التدريب لسه شغال (بيكتب فوقه).
ملاحظة 2: الـ checkpoints بتاعة النسخة متعددة الملفات مش متوافقة مع النسخة دي والعكس.
"""

# ================== اضبط من هنا ==================
#MODE  = "train"          # "smoke" | "train" | "eval" | "diag"
#CKPT  = "mathcore_ckpt.pt"

MODE  = "chat"
CKPT  = "ckpt_final.pt"
STEPS = None             # مثال: 3000 لجولة استكشافية
BATCH = None
# =================================================

import csv, math, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

"""MathCore v0 — configs.
Arabic math reasoner core: digit tokens, Abacus+NoPE, weight-shared recurrence,
non-autoregressive answer decoding, carry-trace supervision (Phase 1) annealed
to pure latent reasoning (Phase 2).
"""
from dataclasses import dataclass, field


@dataclass
class DataConfig:
    max_digits: int = 15            # max operand digits during TRAINING
    ood_min_digits: int = 16        # OOD eval range (length generalization)
    ood_max_digits: int = 24
    abacus_max: int = 128           # abacus index table size (supports eval far beyond training)
    len_buckets: tuple = ((1, 3), (4, 6), (7, 10), (11, 15))
    carry_qs: tuple = (0.1, 0.5, 0.9)   # per-column carry-forcing probability (difficulty knob)
    p_edge: float = 0.05            # edge-case injection prob (all-9s, b=0/1, a==b, pow10)
    p_family: float = 0.25          # fraction of batch emitted as fact-family PAIRS
    val_mod: int = 1000             # hash split: family_hash % val_mod < val_lt -> validation
    val_lt: int = 10                # => 1% of family space reserved for validation
    val_set_size: int = 512         # per eval bucket


@dataclass
class ModelConfig:
    vocab_size: int = 16            # 0-9, +, -, Q, A, PAD, ANS
    d_model: int = 640
    n_heads: int = 10               # head_dim = 64
    d_ff: int = 1728                # SwiGLU inner dim (~8/3 * d, rounded to 64)
    n_prelude: int = 2              # unique layers before the recurrent core
    n_core: int = 4                 # weight-shared recurrent block
    n_coda: int = 2                 # unique layers after the core
    r_steps: int = 3                # recurrence loops (effective depth = pre + core*R + coda)
    dropout: float = 0.0
    ans_vocab: int = 11             # digits 0-9 + PAD(=10) for answer head


@dataclass
class TrainConfig:
    steps: int = 20000
    batch_size: int = 1024
    lr: float = 3e-4
    warmup_frac: float = 0.02
    min_lr_frac: float = 0.1
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    # v0.1: answer loss on the FINAL recurrence step only — the loop must earn its keep.
    # Intermediate steps are supervised only by the carry trace (Phase 1 scaffold).
    # Phase 1 -> Phase 2: carry-trace loss weight annealed to 0 (Coconut-style internalization)
    lambda_trace: float = 0.5
    phase2_start_frac: float = 0.4  # start annealing at 40% of training
    phase2_end_frac: float = 0.7    # trace weight reaches 0 at 70%
    # recurrent-depth recipe: R sampled uniformly EVERY step, from step 0
    randomize_r_always: bool = True
    r_min: int = 1
    r_max: int = 6
    eval_every: int = 500
    adapt_every: int = 500          # update adaptive sampler weights after each eval
    adapt_mix: float = 0.5          # w = mix*uniform + (1-mix)*normalized_error
    ckpt_path: str = "mathcore_ckpt.pt"
    log_path: str = "train_log.csv"
    seed: int = 1337


@dataclass
class RunConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def smoke_config() -> RunConfig:
    """Tiny CPU config to verify the full pipeline end to end."""
    cfg = RunConfig()
    cfg.data.max_digits = 6
    cfg.data.len_buckets = ((1, 2), (3, 4), (5, 6))
    cfg.data.ood_min_digits = 7
    cfg.data.ood_max_digits = 9
    cfg.data.val_set_size = 64
    cfg.model.d_model = 128
    cfg.model.n_heads = 4
    cfg.model.d_ff = 384
    cfg.model.n_prelude = 1
    cfg.model.n_core = 2
    cfg.model.n_coda = 1
    cfg.model.r_steps = 2
    cfg.train.steps = 60
    cfg.train.batch_size = 64
    cfg.train.eval_every = 30
    cfg.train.adapt_every = 30
    cfg.train.phase2_start_frac = 0.5
    cfg.train.phase2_end_frac = 0.9
    return cfg


"""MathCore v0 — GPU-resident data engine.

Everything lives as LSD-first digit tensors [B, L] (index j = place 10^j).
One addition generator powers everything:
  family (x, y, c=x+y, carry chain)  ->  renderings:
     x+y=c | y+x=c | c-y=x | c-x=y
The borrow chain of c-y is IDENTICAL to the carry chain of x+y, so the
trace head always supervises the same object across ops.

Split is family-level: hash(canonical family) % val_mod < val_lt -> validation.
"""

# ---- vocab -----------------------------------------------------------------
TOK_PLUS, TOK_MINUS, TOK_Q, TOK_A, TOK_PAD, TOK_ANS = 10, 11, 12, 13, 14, 15
ANS_PAD = 10  # answer-head class for "no digit at this place"

_HASH_P = 2_147_483_647
_HASH_R = 1_000_003


# ---- core digit ops (LSD-first tensors) -------------------------------------
def sample_numbers(bsz: int, lens: torch.Tensor, L: int, device) -> torch.Tensor:
    """Random numbers as digit tensors [bsz, L]; digit at index lens-1 is nonzero."""
    d = torch.randint(0, 10, (bsz, L), device=device)
    ar = torch.arange(L, device=device)
    msd = torch.randint(1, 10, (bsz,), device=device)
    d[torch.arange(bsz, device=device), (lens - 1).clamp(min=0)] = msd
    d = d * (ar[None, :] < lens[:, None])
    return d


def sample_partner_for_carry(x: torch.Tensor, lens_y: torch.Tensor, q: torch.Tensor,
                             L: int, device) -> torch.Tensor:
    """Sample y | x so each column overflows (a carry contribution) with prob ~q.
    q: [bsz] per-sample carry-forcing probability."""
    bsz = x.shape[0]
    ar = torch.arange(L, device=device)
    mask = ar[None, :] < lens_y[:, None]
    u = torch.rand(bsz, L, device=device)
    force = (torch.rand(bsz, L, device=device) < q[:, None]) & (x > 0)
    lo_hi = (10 - x) + torch.floor(u * x.clamp(min=1).float()).long()      # [10-x_i, 9]
    lo_lo = torch.floor(u * (10 - x).float()).long()                       # [0, 9-x_i]
    y = torch.where(force, lo_hi, lo_lo).clamp(0, 9)
    # ensure most-significant digit nonzero
    msd_idx = (lens_y - 1).clamp(min=0)
    rows = torch.arange(bsz, device=device)
    msd = y[rows, msd_idx]
    y[rows, msd_idx] = torch.where(msd == 0, torch.randint(1, 10, (bsz,), device=device), msd)
    return y * mask


def digit_add(x: torch.Tensor, y: torch.Tensor):
    """Schoolbook add. Returns (sum digits [B, L+1], carry-out per column [B, L+1])."""
    B, L = x.shape
    s = torch.zeros(B, L + 1, dtype=torch.long, device=x.device)
    carries = torch.zeros(B, L + 1, dtype=torch.long, device=x.device)
    c = torch.zeros(B, dtype=torch.long, device=x.device)
    for i in range(L):
        t = x[:, i] + y[:, i] + c
        s[:, i] = t % 10
        c = t // 10
        carries[:, i] = c
    s[:, L] = c
    return s, carries


def digit_len(d: torch.Tensor) -> torch.Tensor:
    """Length of each number (highest nonzero place + 1, min 1)."""
    L = d.shape[1]
    ar = torch.arange(1, L + 1, device=d.device)
    return ((d != 0) * ar[None, :]).amax(dim=1).clamp(min=1)


def digit_lex_ge(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a >= b elementwise over the batch (LSD-first, same width)."""
    diff = a - b
    ar = torch.arange(1, a.shape[1] + 1, device=a.device)
    nz = diff != 0
    top = (nz * ar[None, :]).amax(dim=1)                # highest differing place (1-based), 0 if equal
    rows = torch.arange(a.shape[0], device=a.device)
    sign = diff[rows, (top - 1).clamp(min=0)]
    return (top == 0) | (sign > 0)


def family_hash(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Canonical, order-invariant rolling hash of the addend pair (family key)."""
    ge = digit_lex_ge(x, y)
    lo = torch.where(ge[:, None], y, x)
    hi = torch.where(ge[:, None], x, y)
    llo, lhi = digit_len(lo), digit_len(hi)
    seq = torch.cat([llo[:, None], lhi[:, None], lo, hi], dim=1)  # lengths make padding canonical
    K = seq.shape[1]
    pw = torch.ones(K, dtype=torch.long, device=x.device)
    for i in range(1, K):
        pw[i] = (pw[i - 1] * _HASH_R) % _HASH_P
    return ((seq % _HASH_P) * pw[None, :]).sum(dim=1) % _HASH_P


# ---- rendering to token sequences -------------------------------------------
def render(a: torch.Tensor, b: torch.Tensor, op_tok: torch.Tensor,
           ans: torch.Tensor, carries: torch.Tensor, ans_slots: int,
           abacus_max: int, train_offset: bool):
    """Build [Q] A [op] B [A] ANSx M sequences (fixed field widths, PAD masked).
    Returns tokens, abacus_idx, pad_mask, ans_target, carry_target."""
    device = a.device
    B, La = a.shape
    Lb = b.shape[1]
    la, lb = digit_len(a), digit_len(b)
    # honor true zeros injected by edge cases (len computed as 1, digit 0 -> fine)

    def field(d, lens, W):
        j = torch.arange(W, device=device)[None, :]
        idx = (lens[:, None] - 1 - j).clamp(min=0)
        toks = torch.where(j < lens[:, None], d.gather(1, idx), torch.full_like(idx, TOK_PAD))
        abac = torch.where(j < lens[:, None], lens[:, None] - j, torch.zeros_like(idx))
        return toks, abac

    a_t, a_ab = field(a, la, La)
    b_t, b_ab = field(b, lb, Lb)
    B1 = torch.full((B, 1), TOK_Q, dtype=torch.long, device=device)
    A1 = torch.full((B, 1), TOK_A, dtype=torch.long, device=device)
    ans_t = torch.full((B, ans_slots), TOK_ANS, dtype=torch.long, device=device)
    z1 = torch.zeros(B, 1, dtype=torch.long, device=device)
    slots_ab = torch.arange(1, ans_slots + 1, device=device)[None, :].expand(B, -1)

    tokens = torch.cat([B1, a_t, op_tok[:, None], b_t, A1, ans_t], dim=1)
    abacus = torch.cat([z1, a_ab, z1, b_ab, z1, slots_ab.clone()], dim=1)
    # operand identity — breaks permutation symmetry under NoPE (subtraction needs it)
    role = torch.cat([z1,
                      torch.full_like(a_t, 1),
                      z1,
                      torch.full_like(b_t, 2),
                      z1,
                      torch.full_like(ans_t, 3)], dim=1)

    if train_offset:
        need = int(abacus.amax().item())
        off = torch.randint(0, max(1, abacus_max - need), (B, 1), device=device)
        abacus = torch.where(abacus > 0, abacus + off, abacus)

    pad_mask = tokens != TOK_PAD

    W = ans.shape[1]
    ans_target = torch.full((B, ans_slots), ANS_PAD, dtype=torch.long, device=device)
    lans = digit_len(ans)
    j = torch.arange(min(W, ans_slots), device=device)
    at = torch.where(j[None, :] < lans[:, None], ans[:, : len(j)],
                     torch.full((B, len(j)), ANS_PAD, dtype=torch.long, device=device))
    ans_target[:, : len(j)] = at

    carry_target = torch.zeros(B, ans_slots, dtype=torch.long, device=device)
    k = min(carries.shape[1], ans_slots)
    carry_target[:, :k] = carries[:, :k]
    return tokens, abacus, role, pad_mask, ans_target, carry_target


# ---- batch generation --------------------------------------------------------
class GridSampler:
    """Adaptive sampler over generation cells (len_bucket x carry_q)."""

    def __init__(self, data_cfg, device):
        self.buckets = list(data_cfg.len_buckets)
        self.qs = list(data_cfg.carry_qs)
        self.cells = [(b, q) for b in range(len(self.buckets)) for q in range(len(self.qs))]
        self.weights = torch.full((len(self.cells),), 1.0 / len(self.cells), device=device)
        self.device = device

    def sample_cells(self, bsz):
        return torch.multinomial(self.weights, bsz, replacement=True)

    def update(self, cell_errors: torch.Tensor, mix: float):
        e = cell_errors.clamp(min=1e-3)
        self.weights = mix / len(self.cells) + (1 - mix) * e / e.sum()


def make_batch(bsz: int, cfg, sampler: GridSampler, device,
               force_lens=None, val_region=False, train_offset=True):
    """Generate a training/eval batch fully on device.

    val_region=True  -> keep only families whose hash falls in the val split
    val_region=False -> loss-mask any family that falls in the val split (leak guard)
    """
    d = cfg.data if hasattr(cfg, "data") else cfg
    if force_lens is not None:
        lo, hi = force_lens
        la = torch.randint(lo, hi + 1, (bsz,), device=device)
        lb = torch.randint(lo, hi + 1, (bsz,), device=device)
        q = torch.full((bsz,), 0.5, device=device)
        cell_ids = torch.zeros(bsz, dtype=torch.long, device=device)
        L = hi
    else:
        cell_ids = sampler.sample_cells(bsz).to(device)
        b_idx = torch.tensor([sampler.cells[i][0] for i in range(len(sampler.cells))], device=device)[cell_ids]
        q_idx = torch.tensor([sampler.cells[i][1] for i in range(len(sampler.cells))], device=device)[cell_ids]
        lows = torch.tensor([b[0] for b in sampler.buckets], device=device)[b_idx]
        highs = torch.tensor([b[1] for b in sampler.buckets], device=device)[b_idx]
        la = lows + (torch.rand(bsz, device=device) * (highs - lows + 1).float()).long()
        lb = lows + (torch.rand(bsz, device=device) * (highs - lows + 1).float()).long()
        q = torch.tensor(sampler.qs, device=device)[q_idx]
        L = d.max_digits

    x = sample_numbers(bsz, la, L, device)
    y = sample_partner_for_carry(x, lb, q, L, device)

    # ---- edge-case injection (zeros, all-9s, pow10, a==b)
    if d.p_edge > 0 and force_lens is None:
        e = torch.rand(bsz, device=device) < d.p_edge
        kind = torch.randint(0, 4, (bsz,), device=device)
        nine = torch.where(torch.arange(L, device=device)[None, :] < la[:, None], 9, 0)
        y0 = torch.zeros_like(y)
        y1 = torch.zeros_like(y); y1[:, 0] = 1
        x = torch.where((e & (kind == 0))[:, None], nine, x)
        y = torch.where((e & (kind == 1))[:, None], y0, y)   # y = 0
        y = torch.where((e & (kind == 2))[:, None], y1, y)   # y = 1
        y = torch.where((e & (kind == 3))[:, None], x, y)    # y = x

    c, carries = digit_add(x, y)                              # family: x + y = c
    h = family_hash(x, y)
    in_val = (h % d.val_mod) < d.val_lt
    loss_mask = in_val if val_region else ~in_val

    # ---- choose renderings; fact-family pairs share the underlying family
    r = torch.randint(0, 4, (bsz,), device=device)
    if d.p_family > 0 and force_lens is None:
        npair = int(bsz * d.p_family / 2)
        if npair > 0:
            src = torch.arange(npair, device=device)
            dst = torch.arange(bsz - npair, bsz, device=device)
            for t in (x, y, c, carries):
                t[dst] = t[src]
            h[dst] = h[src]; loss_mask[dst] = loss_mask[src]
            la[dst] = la[src]; cell_ids[dst] = cell_ids[src]
            r[dst] = (r[src] + 1 + torch.randint(0, 3, (npair,), device=device)) % 4

    Lc = c.shape[1]
    xp = torch.cat([x, torch.zeros(bsz, Lc - L, dtype=torch.long, device=device)], dim=1)
    yp = torch.cat([y, torch.zeros(bsz, Lc - L, dtype=torch.long, device=device)], dim=1)

    plus = torch.full((bsz,), TOK_PLUS, device=device)
    minus = torch.full((bsz,), TOK_MINUS, device=device)
    # renderings: 0: x+y=c  1: y+x=c  2: c-y=x  3: c-x=y
    a_d = torch.where((r == 0)[:, None], xp, torch.where((r == 1)[:, None], yp, c))
    b_d = torch.where((r == 0)[:, None], yp, torch.where((r == 1)[:, None], xp,
          torch.where((r == 2)[:, None], yp, xp)))
    ans = torch.where((r <= 1)[:, None], c, torch.where((r == 2)[:, None], xp, yp))
    op = torch.where(r <= 1, plus, minus)

    ans_slots = Lc  # covers the longest possible answer for this batch
    tokens, abacus, role, pad_mask, ans_t, carry_t = render(
        a_d, b_d, op, ans, carries, ans_slots, d.abacus_max, train_offset)
    return {
        "tokens": tokens, "abacus": abacus, "role": role, "pad_mask": pad_mask,
        "ans_target": ans_t, "carry_target": carry_t,
        "loss_mask": loss_mask, "cell_ids": cell_ids, "is_sub": (r >= 2),
    }


def build_val_sets(cfg, sampler, device):
    """Fixed held-out sets: per-cell in-dist (val hash region), OOD lengths,
    and family-inverse (train-region families rendered as subtraction)."""
    d = cfg.data
    sets = {}
    for ci, (b, qi) in enumerate(sampler.cells):
        got = []
        while sum(g["tokens"].shape[0] for g in got) < d.val_set_size:
            batch = make_batch(4096, cfg, sampler, device, val_region=True, train_offset=False)
            keep = batch["loss_mask"] & (batch["cell_ids"] == ci)
            if keep.any():
                got.append({k: v[keep] for k, v in batch.items()})
        merged = {k: torch.cat([g[k] for g in got])[: d.val_set_size] for k in got[0]}
        sets[f"cell_{b}_{qi}"] = merged
    ood = make_batch(d.val_set_size, cfg, sampler, device,
                     force_lens=(d.ood_min_digits, d.ood_max_digits), train_offset=False)
    ood["loss_mask"] = torch.ones_like(ood["loss_mask"])
    sets["ood_length"] = ood
    inv = make_batch(4096, cfg, sampler, device, val_region=False, train_offset=False)
    keep = inv["loss_mask"] & inv["is_sub"]
    sets["family_inverse"] = {k: v[keep][: d.val_set_size] for k, v in inv.items()}
    return sets


"""MathCore v0 — the model.

prelude (unique)  ->  [ weight-shared core ] x R with input re-injection  ->  coda (unique)
Fully bidirectional attention (non-AR). No global positional encoding (NoPE);
digits carry Abacus place embeddings. Two heads read the answer slots:
  ans_head   : digit logits per slot, one shot (parallel decode, image-decoder style)
  carry_head : carry-bit logits per slot (Phase 1 CoT-as-trace supervision)
Deep supervision: both heads applied after every recurrence step.
"""


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class Attention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.hd = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.qn = RMSNorm(self.hd)   # QK-Norm
        self.kn = RMSNorm(self.hd)

    def forward(self, x, pad_mask):
        B, S, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.qn(q.view(B, S, self.h, self.hd)).transpose(1, 2)
        k = self.kn(k.view(B, S, self.h, self.hd)).transpose(1, 2)
        v = v.view(B, S, self.h, self.hd).transpose(1, 2)
        m = pad_mask[:, None, None, :]                     # True = attend
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        return self.o(y.transpose(1, 2).reshape(B, S, D))


class SwiGLU(nn.Module):
    def __init__(self, d, dff):
        super().__init__()
        self.w1 = nn.Linear(d, dff, bias=False)
        self.w2 = nn.Linear(d, dff, bias=False)
        self.w3 = nn.Linear(dff, d, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class Block(nn.Module):
    def __init__(self, d, h, dff):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn = Attention(d, h)
        self.mlp = SwiGLU(d, dff)

    def forward(self, x, pad_mask):
        x = x + self.attn(self.n1(x), pad_mask)
        return x + self.mlp(self.n2(x))


class MathCore(nn.Module):
    def __init__(self, mcfg, abacus_max):
        super().__init__()
        d, h, dff = mcfg.d_model, mcfg.n_heads, mcfg.d_ff
        self.tok = nn.Embedding(mcfg.vocab_size, d)
        self.abacus = nn.Embedding(abacus_max + 1, d, padding_idx=0)
        self.role = nn.Embedding(4, d, padding_idx=0)   # 0 none | 1 op-A | 2 op-B | 3 ans slot
        self.prelude = nn.ModuleList(Block(d, h, dff) for _ in range(mcfg.n_prelude))
        self.core = nn.ModuleList(Block(d, h, dff) for _ in range(mcfg.n_core))
        self.coda = nn.ModuleList(Block(d, h, dff) for _ in range(mcfg.n_coda))
        self.inject = RMSNorm(d)
        self.out_norm = RMSNorm(d)
        self.ans_head = nn.Linear(d, mcfg.ans_vocab, bias=False)
        self.carry_head = nn.Linear(d, 2, bias=False)
        self.r_default = mcfg.r_steps
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
            if m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].zero_()

    def forward(self, tokens, abacus, role, pad_mask, ans_slots, r=None):
        """Returns lists (len R) of ans_logits [B, M, 11] and carry_logits [B, M, 2]."""
        r = r or self.r_default
        e = self.tok(tokens) + self.abacus(abacus) + self.role(role)
        for blk in self.prelude:
            e = blk(e, pad_mask)
        s = torch.zeros_like(e)
        ans_all, carry_all = [], []
        for _ in range(r):
            s = self.inject(s + e)              # input re-injection each latent step
            for blk in self.core:
                s = blk(s, pad_mask)
            h = s
            for blk in self.coda:
                h = blk(h, pad_mask)
            h = self.out_norm(h[:, -ans_slots:])   # answer slots are the tail
            ans_all.append(self.ans_head(h))
            carry_all.append(self.carry_head(h))
        return ans_all, carry_all

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


"""MathCore v0 — training.

python train.py            # full run (GPU, BF16)
python train.py --smoke    # tiny CPU end-to-end sanity run + generator unit tests
"""




# ---------- correctness unit tests (generator vs Python bigints) -------------
def test_generator(device):
    torch.manual_seed(0)
    B, L = 256, 15
    lens = torch.randint(1, L + 1, (B,), device=device)
    x = sample_numbers(B, lens, L, device)
    y = sample_numbers(B, torch.randint(1, L + 1, (B,), device=device), L, device)
    s, carries = digit_add(x, y)

    def to_int(row):
        return int("".join(str(int(v)) for v in reversed(row.tolist())) or "0")

    for i in range(B):
        xi, yi, si = to_int(x[i]), to_int(y[i]), to_int(s[i])
        assert xi + yi == si, f"add mismatch: {xi}+{yi} != {si}"
        # subtraction rendering correctness: (x+y) - y == x by construction
    ln = digit_len(s)
    for i in range(8):
        assert ln[i] == len(str(to_int(s[i]))), "digit_len mismatch"
    print("[test] generator matches Python bigints on 256 random samples ✓")


# ---------- loss / eval -------------------------------------------------------
def compute_loss(ans_all, carry_all, batch, lam_trace):
    """Answer CE: FINAL step only, over digit slots + ONE terminator PAD
    (no gradient dilution across trivial trailing PADs).
    Carry CE: every step (the Phase-1 scaffold), same slot mask, annealed by lam."""
    tgt, ctg = batch["ans_target"], batch["carry_target"]
    lm = batch["loss_mask"].float()
    M = tgt.shape[1]
    lans = (tgt != ANS_PAD).sum(1)
    j = torch.arange(M, device=tgt.device)[None, :]
    slot_w = ((tgt != ANS_PAD) | (j == lans[:, None])).float()
    denom = slot_w.sum(1).clamp(min=1)

    la = F.cross_entropy(ans_all[-1].transpose(1, 2), tgt, reduction="none")
    la = (la * slot_w).sum(1) / denom

    lc = torch.zeros_like(la)
    if lam_trace > 0:
        for k in range(len(carry_all)):
            l = F.cross_entropy(carry_all[k].transpose(1, 2), ctg, reduction="none")
            lc = lc + (l * slot_w).sum(1) / denom
        lc = lc / len(carry_all)
    return ((la + lam_trace * lc) * lm).sum() / lm.sum().clamp(min=1)


@torch.no_grad()
def exact_match(model, batch, r=None):
    ans_all, _ = model(batch["tokens"], batch["abacus"], batch["role"],
                       batch["pad_mask"], batch["ans_target"].shape[1], r=r)
    pred = ans_all[-1].argmax(-1)
    # canonical read: the answer ends at the first PAD; ignore anything after it
    M = pred.shape[1]
    ispad = pred == ANS_PAD
    first = torch.where(ispad.any(1), ispad.float().argmax(1),
                        torch.full((pred.shape[0],), M, dtype=torch.long, device=pred.device))
    j = torch.arange(M, device=pred.device)[None, :]
    pred = torch.where(j > first[:, None], torch.full_like(pred, ANS_PAD), pred)
    return (pred == batch["ans_target"]).all(dim=1).float().mean().item()


def lam_trace_at(step, cfg):
    t = cfg.train
    s1, s2 = t.phase2_start_frac * t.steps, t.phase2_end_frac * t.steps
    if step < s1:
        return t.lambda_trace
    if step >= s2:
        return 0.0
    p = (step - s1) / max(s2 - s1, 1)
    return t.lambda_trace * 0.5 * (1 + math.cos(math.pi * p))


def lr_at(step, cfg):
    t = cfg.train
    w = int(t.warmup_frac * t.steps)
    if step < w:
        return t.lr * (step + 1) / w
    p = (step - w) / max(t.steps - w, 1)
    return t.lr * (t.min_lr_frac + (1 - t.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * p)))




@torch.no_grad()
def run(model, batch, r):
    ans_all, _ = model(batch["tokens"], batch["abacus"], batch["role"],
                       batch["pad_mask"], batch["ans_target"].shape[1], r=r)
    pred = ans_all[-1].argmax(-1)
    M = pred.shape[1]
    ispad = pred == 10  # ANS_PAD
    first = torch.where(ispad.any(1), ispad.float().argmax(1),
                        torch.full((pred.shape[0],), M, dtype=torch.long, device=pred.device))
    j = torch.arange(M, device=pred.device)[None, :]
    pred = torch.where(j > first[:, None], torch.full_like(pred, 10), pred)
    ok_slot = pred == batch["ans_target"]
    return ok_slot, ok_slot.all(dim=1)


def cascade_len(carry_t):
    B, M = carry_t.shape
    best = torch.zeros(B, dtype=torch.long, device=carry_t.device)
    cur = torch.zeros_like(best)
    for j in range(M):
        cur = torch.where(carry_t[:, j] == 1, cur + 1, torch.zeros_like(cur))
        best = torch.maximum(best, cur)
    return best



# ================== driver ==================
def train_main(cfg):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda"
    torch.manual_seed(cfg.train.seed)
    test_generator(device)
    sampler = GridSampler(cfg.data, device)
    model = MathCore(cfg.model, cfg.data.abacus_max).to(device)
    print(f"[model] params: {model.n_params()/1e6:.1f}M | effective depth: "
          f"{cfg.model.n_prelude + cfg.model.n_core * cfg.model.r_steps + cfg.model.n_coda}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, betas=(0.9, 0.95),
                            weight_decay=cfg.train.weight_decay, fused=(device == "cuda"))
    print("[data] building fixed validation sets (one-time)...")
    val_sets = build_val_sets(cfg, sampler, device)
    for k, v in val_sets.items():
        print(f"    {k}: {v['tokens'].shape[0]} samples")

    log = open(cfg.train.log_path, "w", newline="")
    logw = csv.writer(log)
    logw.writerow(["step", "loss", "lam_trace", "lr", "tok_s"] + list(val_sets.keys()))
    best, t0, tok_count = 0.0, time.time(), 0

    for step in range(cfg.train.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        lam = lam_trace_at(step, cfg)
        r = (torch.randint(cfg.train.r_min, cfg.train.r_max + 1, (1,)).item()
             if cfg.train.randomize_r_always else cfg.model.r_steps)
        batch = make_batch(cfg.train.batch_size, cfg, sampler, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            ans_all, carry_all = model(batch["tokens"], batch["abacus"], batch["role"],
                                       batch["pad_mask"], batch["ans_target"].shape[1], r=r)
            loss = compute_loss(ans_all, carry_all, batch, lam)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        opt.step()
        tok_count += batch["tokens"].numel()

        if (step + 1) % cfg.train.eval_every == 0 or step == cfg.train.steps - 1:
            model.eval()
            accs = {k: exact_match(model, v, r=cfg.train.r_max) for k, v in val_sets.items()}
            model.train()
            tok_s = tok_count / (time.time() - t0)
            cells = [v for k, v in accs.items() if k.startswith("cell_")]
            mean_cell = sum(cells) / len(cells)
            print(f"step {step+1:>6} | loss {loss.item():.4f} | λ_trace {lam:.3f} | "
                  f"{tok_s/1e3:.0f}k tok/s | in-dist {mean_cell:.3f} | "
                  f"OOD {accs['ood_length']:.3f} | inverse {accs['family_inverse']:.3f}")
            logw.writerow([step + 1, f"{loss.item():.5f}", f"{lam:.4f}",
                           f"{opt.param_groups[0]['lr']:.6f}", f"{tok_s:.0f}"]
                          + [f"{accs[k]:.4f}" for k in val_sets])
            log.flush()
            errs = torch.tensor([1 - accs[f"cell_{b}_{q}"]
                                 for (b, q) in sampler.cells], device=device)
            sampler.update(errs, cfg.train.adapt_mix)
            if mean_cell >= best:
                best = mean_cell
                torch.save({"model": model.state_dict(), "cfg": cfg,
                            "sampler_w": sampler.weights, "step": step + 1},
                           cfg.train.ckpt_path)
    log.close()
    print(f"[done] best in-dist exact match: {best:.3f} | ckpt: {cfg.train.ckpt_path}")


def _load(ckpt):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = MathCore(cfg.model, cfg.data.abacus_max).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg, device


def run_eval(ckpt, n=512, r_max=8):
    model, cfg, device = _load(ckpt)
    sampler = GridSampler(cfg.data, device)
    # lens = [(1, 3), (4, 6), (7, 10), (11, 15), (16, 20), (21, 24)]
    lens = [(16, 20), (21, 24), (25, 30), (31, 40), (41, 60), (61, 100)]
    rs = list(range(1, r_max + 1))
    print(f"{'digits':>8} | " + " ".join(f"R={r:<2}" for r in rs))
    print("-" * (11 + 6 * len(rs)))
    for lo, hi in lens:
        batch = make_batch(n, cfg, sampler, device, force_lens=(lo, hi), train_offset=False)
        batch["loss_mask"] = torch.ones_like(batch["loss_mask"])
        row = [exact_match(model, batch, r=r) for r in rs]
        tag = " (OOD)" if lo > cfg.data.max_digits else ""
        print(f"{lo:>3}-{hi:<3}{tag:>6}| " + " ".join(f"{a:.2f} " for a in row))


def run_diag(ckpt, n=8192):
    model, cfg, device = _load(ckpt)
    sampler = GridSampler(cfg.data, device)
    R0 = cfg.train.r_max
    print("== per-cell exact match (len_bucket x carry_q) ==")
    for ci, (b, qi) in enumerate(sampler.cells):
        lo, hi = sampler.buckets[b]
        w = torch.zeros(len(sampler.cells), device=device); w[ci] = 1.0
        sampler.weights = w
        batch = make_batch(2048, cfg, sampler, device, train_offset=False)
        _, em = run(model, batch, R0)
        print(f"  digits {lo:>2}-{hi:<2} carry_q={sampler.qs[qi]:.1f}: {em.float().mean():.3f}")
    sampler.weights = torch.full((len(sampler.cells),), 1 / len(sampler.cells), device=device)

    batch = make_batch(n, cfg, sampler, device, train_offset=False)
    ok_slot, em = run(model, batch, R0)
    print("\n== exact match vs longest carry cascade ==")
    casc = cascade_len(batch["carry_target"])
    for c in range(0, 8):
        m = casc == c if c < 7 else casc >= 7
        if m.any():
            tag = f"{c}" if c < 7 else "7+"
            print(f"  cascade {tag:>2}: acc {em[m].float().mean():.3f}   (n={int(m.sum())})")
    print("\n== error rate per slot (place 10^j) ==")
    err = 1 - ok_slot.float().mean(0)
    print("  " + " ".join(f"{e:.3f}" for e in err.tolist()))
    s = batch["is_sub"]
    print(f"\n== op ==\n  add: {em[~s].float().mean():.3f}   sub: {em[s].float().mean():.3f}")
    print("\n== R sweep (exact match) ==")
    for lo, hi in [(4, 6), (11, 15), (16, 24)]:
        b2 = make_batch(2048, cfg, sampler, device, force_lens=(lo, hi), train_offset=False)
        row = []
        for r in range(1, 9):
            _, em2 = run(model, b2, r)
            row.append(em2.float().mean().item())
        tag = " OOD" if lo > cfg.data.max_digits else ""
        print(f"  {lo:>2}-{hi:<2}{tag}: " + " ".join(f"R{r}={a:.2f}" for r, a in enumerate(row, 1)))



def predict(model, cfg, device, a, b, op):
    with torch.no_grad():

        op_tok = TOK_PLUS if op=="+" else TOK_MINUS

        def num_to_digits(n):
            n = str(abs(int(n)))
            return torch.tensor(
                [int(x) for x in reversed(n)],
                dtype=torch.long
            )

        da = num_to_digits(a)
        db = num_to_digits(b)

        L = max(len(da), len(db))

        a_pad = torch.zeros(
            1,L,dtype=torch.long,device=device
        )
        b_pad = torch.zeros(
            1,L,dtype=torch.long,device=device
        )

        a_pad[0,:len(da)] = da.to(device)
        b_pad[0,:len(db)] = db.to(device)

        ans = torch.zeros(
            1,L+1,dtype=torch.long,device=device
        )

        carry = torch.zeros(
            1,L+1,dtype=torch.long,device=device
        )

        tok,ab,role,pm,_,_=render(
            a_pad,
            b_pad,
            torch.tensor([op_tok],device=device),
            ans,
            carry,
            L+1,
            cfg.data.abacus_max,
            False
        )

        ans_all,_=model(
            tok,
            ab,
            role,
            pm,
            L+1,
            r=cfg.train.r_max
        )

        pred=ans_all[-1].argmax(-1)[0]

        digits=[]

        for x in pred:
            x=x.item()

            if x==ANS_PAD:
                break

            digits.append(str(x))

        out="".join(reversed(digits))

        return out.lstrip("0") or "0"

# ================== Chat Inference ==================
import re

def chat(ckpt):

    model,cfg,device=_load(ckpt)

    print("\nMathCore Infinite Chat")
    print("Examples:")
    print("1+2-3+10+5")
    print("999+1000-20+5")
    print("exit\n")

    while True:

        expr=input("You: ").replace(" ","")

        if expr.lower()=="exit":
            break

        try:

            nums=re.findall(r'\d+',expr)
            ops=re.findall(r'[\+\-]',expr)

            if len(nums)==0:
                print("Bot: invalid")
                continue

            current=nums[0]

            for i,op in enumerate(ops):

                nxt=nums[i+1]

                current=predict(
                    model,
                    cfg,
                    device,
                    current,
                    nxt,
                    op
                )

            print("Bot:",current)

        except Exception as e:
            print("Error:",e)

if __name__ == "__main__":
    if MODE in ("train", "smoke"):
        cfg = smoke_config() if MODE == "smoke" else RunConfig()
        if STEPS: cfg.train.steps = STEPS
        if BATCH: cfg.train.batch_size = BATCH
        train_main(cfg)
    elif MODE == "eval":
        run_eval(CKPT)
    elif MODE == "diag":
        run_diag(CKPT)
    elif MODE == "chat":
        chat(CKPT)    