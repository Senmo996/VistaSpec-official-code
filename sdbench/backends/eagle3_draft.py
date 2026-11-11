"""EAGLE-3 drafter for Qwen3-VL inside the shared sdbench tree framework.

Weights are a SpecForge-format EAGLE-3 checkpoint (fc, midlayer, norm, lm_head, d2t, t2d); token
embeddings are the target's. The drafter reads the concatenation of three target layers per position.
Positions follow the target's interleaved mRoPE: prompt rows take the target's three-axis positions and
later rows the text position (sequence index plus rope delta) on all three axes.

Tree construction is a port of MMSpec/EAGLE topK_genrate (top-k expansion for `depth` steps, then a
global top-(total_token-1) re-ranking), so trees have the same 59/5/10 shape as the other backends.
Row r of the draft cache holds (embedding of token r+1, target feature of position r); tree rows are
written after the committed rows and discarded after each proposal.

Hooks for the method components: `column_bias` (float tensor over committed rows or None) is added to
every draft attention score on those key columns (the turn-aware context as a mask); `crop(keep)` instead drops
the prompt rows the turn-aware context hides before they reach the cache, keeping every row's original position
(single layer: dropped rows never influence a visible one, so trees equal the masked ones while the per-step
attention shrinks from the whole history to the kept rows); `feature_transform(h, first_row)` rewrites the
fc-projected target features of committed rows before the layer (the visual-history rectifier); first_row is the
cache slot, which for a cropped prompt is below the prompt length once generation starts at `self.kept`.
"""
import math

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class Attention(nn.Module):
    def __init__(self, hidden, heads, kv_heads, head_dim):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        self.q_proj = nn.Linear(2 * hidden, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(2 * hidden, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(2 * hidden, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, hidden, bias=False)


class MLP(nn.Module):
    def __init__(self, hidden, inner):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inner, bias=False)
        self.up_proj = nn.Linear(hidden, inner, bias=False)
        self.down_proj = nn.Linear(inner, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        h, eps = c['hidden_size'], c['rms_norm_eps']
        self.hidden_norm, self.input_layernorm, self.post_attention_layernorm = RMSNorm(h, eps), RMSNorm(h, eps), RMSNorm(h, eps)
        self.self_attn = Attention(h, c['num_attention_heads'], c['num_key_value_heads'], c['head_dim'])
        self.mlp = MLP(h, c['intermediate_size'])


def attention_mask(bias, groups, dtype):
    """Additive mask [n, end] repeated for the grouped query rows; padded rows keep the efficient kernel aligned."""
    n, end = bias.shape
    buf = torch.zeros((groups * n, (end + 15) // 16 * 16), dtype=dtype, device=bias.device)
    buf[:, :end] = bias.repeat(groups, 1)
    return buf[:, :end][None, None]


def grouped_attention(q, k, v, bias, scale, mask=None):
    """q [B, kv*g, n, hd]; k, v [B, kv, end, hd]; bias [n, end] additive.

    The g query heads sharing one key/value head are stacked along the query axis, so keys and values are
    never repeated. A single query uses plain matmul attention (fastest for one row); several queries use
    PyTorch's memory-efficient SDPA kernel, which is forced so that a silent fallback cannot change timing.
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel
    B, heads, n, hd = q.shape
    kv = k.shape[1]
    g = heads // kv
    qg = q.reshape(B, kv, g * n, hd)
    if n == 1:
        scores = torch.matmul(qg, k.transpose(-1, -2)) * scale + bias
        out = torch.matmul(torch.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype), v)
    else:
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION if q.is_cuda else SDPBackend.MATH]):  # CPU only in unit tests
            out = nn.functional.scaled_dot_product_attention(
                qg, k, v, attn_mask=mask if mask is not None else attention_mask(bias, g, q.dtype), scale=scale)
    return out.reshape(B, heads, n, hd)


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Eagle3Draft(nn.Module):
    def __init__(self, config, embed, total_token=59, depth=5, top_k=10, chunk=512):
        super().__init__()
        c = config
        rope = c.get('rope_scaling') or {}
        if c.get('num_hidden_layers') != 1 or not rope.get('mrope_interleaved') or c['head_dim'] * c['num_attention_heads'] != c['hidden_size']:
            raise ValueError('expected a one-layer EAGLE-3 drafter with interleaved mRoPE')
        self.config = c
        self.fc = nn.Linear(3 * c['hidden_size'], c['hidden_size'], bias=False)
        self.midlayer = Layer(c)
        self.norm = RMSNorm(c['hidden_size'], c['rms_norm_eps'])
        self.lm_head = nn.Linear(c['hidden_size'], c['draft_vocab_size'], bias=False)
        self.register_buffer('d2t', torch.zeros(c['draft_vocab_size'], dtype=torch.long))
        self.register_buffer('t2d', torch.zeros(c['vocab_size'], dtype=torch.bool))
        object.__setattr__(self, 'embed', embed)  # shared with the target; not part of the state dict
        hd = c['head_dim']
        self.register_buffer('inv_freq', 1.0 / (c['rope_theta'] ** (torch.arange(0, hd, 2, dtype=torch.int64).float() / hd)),
                             persistent=False)
        self.section = rope['mrope_section']
        self.total_tokens, self.depth, self.top_k, self.chunk = total_token - 1, depth, top_k, chunk
        self.column_bias = None
        self.feature_transform = None  # optional f(fc_output, first_row) -> rectified features
        self.length = 0

    # ---- per-request state -------------------------------------------------------------------
    def begin(self, capacity, prompt_positions, delta):
        """prompt_positions: [3, P] target mRoPE positions; delta: int rope delta for later rows."""
        w = self.fc.weight
        kv, hd = self.config['num_key_value_heads'], self.config['head_dim']
        self.cache = torch.empty((2, kv, capacity, hd), dtype=w.dtype, device=w.device)
        self.prompt_positions, self.delta, self.length = prompt_positions.to(w.device), int(delta), 0
        self.column_bias = self.feature_transform = None
        self.dropped, self.kept = 0, None

    def crop(self, keep):
        """keep: bool tensor over the prompt rows (on the drafter device). Returns the kept row indices; call before the
        first extend and pass features/tokens indexed by them. Later rows keep their original positions."""
        if self.length:
            raise ValueError('crop must precede the first committed row')
        rows = keep.nonzero().flatten()
        self.prompt_positions = self.prompt_positions[:, rows]
        self.kept = int(rows.numel())
        self.dropped = int(keep.numel()) - self.kept
        return rows

    def release(self):
        self.cache = self.prompt_positions = self.column_bias = self.feature_transform = None
        self.length, self.dropped, self.kept = 0, 0, None

    def positions(self, start, n):
        """Three-axis positions of draft cache slots start..start+n-1 (Python ints, no device sync). Slots past the
        (possibly cropped) prompt are generated rows: text position = slot + dropped prompt rows + rope delta."""
        P, device, shift = self.prompt_positions.shape[1], self.prompt_positions.device, self.delta + self.dropped
        if start >= P:
            return (torch.arange(start, start + n, device=device) + shift)[None].expand(3, -1)
        inside = self.prompt_positions[:, start:min(start + n, P)]
        if start + n <= P:
            return inside
        tail = (torch.arange(P, start + n, device=device) + shift)[None].expand(3, -1)
        return torch.cat((inside, tail), dim=1)

    def rope(self, pos3):
        freqs = pos3[..., None].float() * self.inv_freq  # [3, n, hd/2]
        f = freqs[0].clone()
        for dim, offset in ((1, 1), (2, 2)):
            idx = slice(offset, self.section[dim] * 3, 3)
            f[..., idx] = freqs[dim, ..., idx]
        emb = torch.cat((f, f), dim=-1)
        return emb.cos(), emb.sin()

    # ---- one layer over a block of rows -------------------------------------------------------
    def layer(self, emb, hidden, pos3, start, bias):
        """Process n rows written at cache[start:start+n]; bias is [n, start+n] additive."""
        m, a = self.midlayer, self.midlayer.self_attn
        n = hidden.shape[0]
        x = torch.cat((m.input_layernorm(emb), m.hidden_norm(hidden)), dim=-1)
        q = a.q_proj(x).view(n, a.heads, a.head_dim).transpose(0, 1)
        k = a.k_proj(x).view(n, a.kv_heads, a.head_dim).transpose(0, 1)
        v = a.v_proj(x).view(n, a.kv_heads, a.head_dim).transpose(0, 1)
        cos, sin = self.rope(pos3)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        end = start + n
        self.cache[0, :, start:end] = k
        self.cache[1, :, start:end] = v
        if self.column_bias is not None:
            cols = min(end, self.column_bias.shape[0])
            bias = bias.clone()
            bias[:, :cols] += self.column_bias[:cols]
        out = grouped_attention(q[None], self.cache[0, :, :end][None], self.cache[1, :, :end][None], bias,
                                1.0 / math.sqrt(a.head_dim))[0]
        out = out.transpose(0, 1).reshape(n, -1)
        hidden = hidden + a.o_proj(out)
        return hidden + m.mlp(m.post_attention_layernorm(hidden))

    def causal(self, n, start):
        minimum = torch.finfo(torch.float32).min
        bias = torch.zeros((n, start + n), device=self.fc.weight.device)
        bias[:, start:] = torch.triu(torch.full((n, n), minimum, device=bias.device), diagonal=1)
        return bias

    def extend(self, features, tokens):
        """Commit rows (target features [n, 3H], next tokens [n]); returns the last row's output."""
        out = None
        for b in range(0, features.shape[0], self.chunk):
            f, t = features[b:b + self.chunk], tokens[b:b + self.chunk]
            n, start = f.shape[0], self.length
            h = self.fc(f)
            if self.feature_transform is not None:
                h = self.feature_transform(h, start)
            out = self.layer(self.embed(t).to(f.dtype), h, self.positions(start, n), start, self.causal(n, start))
            self.length += n
        return out[-1]

    # ---- tree proposal (port of MMSpec/EAGLE topK_genrate) -----------------------------------
    @torch.no_grad()
    def propose(self, features, tokens):
        device, k = self.fc.weight.device, self.top_k
        root = tokens[-1:]
        last = self.extend(features, tokens)
        N = self.length
        minimum = torch.finfo(torch.float32).min
        logp = torch.log_softmax(self.lm_head(self.norm(last)), dim=-1)
        top = torch.topk(logp, k)
        scores = top.values
        scores_list, parents_list = [scores[None]], [torch.zeros(1, dtype=torch.long, device=device)]
        ids = top.indices + self.d2t[top.indices]
        ss_token = [ids[None]]
        hidden = last[None].expand(k, -1)
        tree_mask = torch.eye(k, device=device)[None, None]
        init = tree_mask
        cs_index = torch.arange(k, device=device)
        for i in range(self.depth):
            start = N + k * i
            bias = torch.zeros((k, start + k), device=device)
            visible = tree_mask[0, 0] > 0  # [k, k*(i+1)] over the tree rows so far
            bias[:, N:] = torch.where(visible, 0.0, minimum)
            out = self.layer(self.embed(ids).to(hidden.dtype), hidden, self.positions(N + i, 1).expand(3, k), start, bias)
            parents_list.append(cs_index + 1 + k * k * max(0, i - 1) + (k if i > 0 else 0))
            logp = torch.log_softmax(self.lm_head(self.norm(out)), dim=-1)
            top = torch.topk(logp, k, dim=-1)
            cu = top.values + scores[:, None]
            best = torch.topk(cu.view(-1), k)
            cs_index, scores = best.indices, best.values
            out_ids = cs_index // k
            hidden = out[out_ids]
            ids = top.indices.view(-1)[cs_index]
            ids = ids + self.d2t[ids]
            ss_token.append(top.indices + self.d2t[top.indices])
            scores_list.append(cu)
            tree_mask = torch.cat((tree_mask[:, :, out_ids], init), dim=3)
        return assemble(torch.cat(scores_list, 0).view(-1), torch.cat(ss_token, 0).view(-1),
                        torch.cat(parents_list, 0), root, self.total_tokens, k)


def assemble(scores, tokens, parents, root, total, top_k):
    """Re-rank all expanded nodes and build tokens, retrieve indices, tree mask and depths (EAGLE)."""
    top_index = torch.sort(torch.topk(scores, total).indices).values
    draft = torch.cat((root, tokens[top_index]))
    draft_parents = parents[top_index // top_k].long()
    mask_index = torch.searchsorted(top_index, draft_parents - 1, right=False)
    mask_index[draft_parents == 0] = -1
    mask_index = (mask_index + 1).tolist()
    tree = torch.eye(total + 1).bool()
    tree[:, 0] = True
    for i in range(total):
        tree[i + 1].add_(tree[mask_index[i]])
    depth = tree.sum(dim=1) - 1
    noleaf = set(mask_index)
    leaves = [i for i in range(total + 1) if i not in noleaf]
    width = int(depth.max()) + 1
    retrieve = []
    pos = depth.tolist()
    for leaf in leaves:
        path, node = [-1] * width, leaf
        for j in reversed(range(pos[leaf] + 1)):
            path[j] = node
            node = mask_index[node - 1]
        retrieve.append(path)
    return draft[None], torch.tensor(retrieve, dtype=torch.long), tree.float()[None, None], depth.to(root.device)


def evaluate_greedy(logits, candidates):
    """Longest prefix of a tree path that matches the target's greedy choices (EAGLE evaluate_posterior)."""
    match = (candidates[:, 1:].to(logits.device) == logits[:, :-1].argmax(-1)).int()
    lengths = torch.cumprod(match, dim=1).sum(dim=1)
    accepted = int(lengths.max())
    best = int(torch.argmax(lengths)) if accepted > 0 else 0
    return best, accepted, logits[best, accepted]
