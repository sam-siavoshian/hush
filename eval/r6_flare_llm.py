"""FLARE-LLM (Zhang et al. 2026: FLARE's encoder + a projector + Qwen2.5-7B with LoRA) as a judge of finished sentences, on a processor with 15 GB of memory. Research only.

  python eval/r6_flare_llm.py convert CK.pt QWEN_FOLDER OUT     # merges LoRA, 8-bit weights in groups of 64; fetches Qwen's parts one by one and drops each after use
  from eval.r6_flare_llm import Judge; Judge(OUT)(features, sentences) -> log-probability of each

Written from the paper and the authors' published settings; none of their code is used. What Qwen sees: "A", one projected vector per picture, the prompt, <|endoftext|>, the
sentence in lower case, <|endoftext|>. Weights are 8-bit, the arithmetic is bf16. All sentences go through in one pass as a tree: what they begin with in common is computed once."""
import json, os, subprocess, sys
import torch, torch.nn.functional as F

GROUP, PROMPT = 64, 'transcribe the video: '
QWEN = 'https://huggingface.co/Qwen/Qwen2.5-7B/resolve/d149729398750b98c0af14eb82c78cfe92750796/'


def load_plain(path):
    """The tensors of a fairseq checkpoint; every class that is not a tensor becomes an empty shell, nothing of it is run."""
    import collections, pickle, _codecs
    class Shell:
        def __init__(self, *a, **k): pass
        def __setstate__(self, s): pass
        def __setitem__(self, k, v): pass
    ok = {('collections', 'OrderedDict'): collections.OrderedDict, ('_codecs', 'encode'): _codecs.encode, ('torch._utils', '_rebuild_tensor_v2'): torch._utils._rebuild_tensor_v2,
          **{('torch', n): getattr(torch, n) for n in ('FloatStorage', 'DoubleStorage', 'BFloat16Storage', 'HalfStorage', 'LongStorage')}}
    class Reader(pickle.Unpickler):
        def find_class(self, m, n): return ok.get((m, n)) or Shell
    class Safe: Unpickler = Reader; load = staticmethod(lambda f, **k: Reader(f, **k).load()); __name__ = 'safe'
    return torch.load(path, map_location='cpu', pickle_module=Safe, weights_only=False)['model']


def pack(w):
    r, c = w.shape; g = w.float().view(r, -1, GROUP); s = (g.abs().amax(-1, keepdim=True) / 127).clamp(min=1e-9)
    return (g / s).round().clamp(-127, 127).to(torch.int8).view(r, c), s[..., 0].to(torch.bfloat16)


def unpack(p):
    q, s = p; return (q.view(q.shape[0], -1, GROUP).to(torch.bfloat16) * s[..., None]).view(q.shape)


def convert(ck, folder, out):
    from safetensors import safe_open
    m = load_plain(ck); os.makedirs(out, exist_ok=True); lora = {}
    for k, v in m.items():
        if 'lora_' in k: n, side = k.split('.lora_'); lora.setdefault(n.replace('llm.base_model.model.', ''), {})[side[0]] = v.float()
    torch.save({k: v.float() for k, v in m.items() if k.startswith('modality_projection.')}, f'{out}/projector.pt'); print(len(lora), 'LoRA pairs', flush=True)
    index = json.load(open(f'{folder}/model.safetensors.index.json'))['weight_map']; used = set()
    for part in sorted(set(index.values())):
        names = [n for n, p in index.items() if p == part]
        if all(os.path.exists(f'{out}/{n}.pt') for n in names): used |= {n[:-7] for n in names}; continue
        path = f'{folder}/{part}'
        if not os.path.exists(path): subprocess.run(['curl', '-fsSL', '--retry', '3', '-o', path + '.part', QWEN + part], check=True); os.replace(path + '.part', path)
        with safe_open(path, 'pt') as f:
            for n in names:
                w, base = f.get_tensor(n), n[:-7] if n.endswith('.weight') else n
                if base in lora and n.endswith('weight'): B, A = lora[base]['B'], lora[base]['A']; used.add(base)
                else: B = None
                assert B is None or w.dim() == 2
                if w.dim() == 2 and 'embed' not in n:                                              # a few rows at a time: the output layer alone is 2 GB in 32 bits
                    rows = [pack(w[i:i + 4096].float() + (0 if B is None else 2.0 * (B[i:i + 4096] @ A))) for i in range(0, len(w), 4096)]      # alpha 32 / r 16 = 2
                    x = tuple(torch.cat(c) for c in zip(*rows))
                else: x = w.to(torch.bfloat16)
                torch.save(x, f'{out}/{n}.pt.tmp'); os.replace(f'{out}/{n}.pt.tmp', f'{out}/{n}.pt')
        os.remove(path); print(part, 'done', flush=True)
    assert set(lora) <= used, sorted(set(lora) - used)[:3]


class Judge:
    def __init__(self, folder, tokenizer, layers=28, heads=28, kv=4, dim=3584, theta=1e6):
        from transformers import AutoTokenizer
        self.tok, self.n, self.h, self.kv, self.d = AutoTokenizer.from_pretrained(tokenizer), layers, heads, kv, dim // heads; self.theta = theta
        g = lambda n: torch.load(f'{folder}/{n}.pt', weights_only=True)
        self.emb = torch.load(f'{folder}/model.embed_tokens.weight.pt', weights_only=True, mmap=True); self.norm, self.head = g('model.norm.weight').float(), g('lm_head.weight')
        W = 'input_layernorm.weight post_attention_layernorm.weight self_attn.q_proj.weight self_attn.q_proj.bias self_attn.k_proj.weight self_attn.k_proj.bias self_attn.v_proj.weight ' \
            'self_attn.v_proj.bias self_attn.o_proj.weight mlp.gate_proj.weight mlp.up_proj.weight mlp.down_proj.weight'.split()
        self.L = [[g(f'model.layers.{i}.{w}') for w in W] for i in range(layers)]
        p = f'{folder}/projector.pt'; self.p = {k.split('.', 1)[1]: v for k, v in torch.load(p, weights_only=True).items()} if os.path.exists(p) else None
        self.eos = self.tok.convert_tokens_to_ids('<|endoftext|>'); self.a, self.prompt = self.tok.encode('A'), self.tok.encode(PROMPT) + [self.eos]

    def project(self, f):
        p = self.p; x = F.linear(F.gelu(F.linear(f.float(), p['0.weight'], p['0.bias'])), p['2.weight'], p['2.bias']); return F.layer_norm(x, x.shape[-1:], p['3.weight'], p['3.bias'])

    @torch.no_grad()
    def run(self, x, pos, mask):
        """x (N, D) embeddings, pos (N), mask (N, N) True where a place may look -> hidden states."""
        rms = lambda v, w: (v.float() * v.float().pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt() * w.float())
        a = pos[:, None].float() * self.theta ** (-torch.arange(0, self.d, 2).float() / self.d); a = torch.cat([a, a], -1); cos, sin = a.cos(), a.sin(); N = len(x); bf = torch.bfloat16
        turn = lambda v: (v.float() * cos + torch.cat([-v[..., self.d // 2:], v[..., :self.d // 2]], -1).float() * sin).to(bf)
        lin = lambda v, w, b=None: F.linear(v, unpack(w), b); x = x.float()
        for n1, n2, q, qb, k, kb, v, vb, o, gate, up, down in self.L:
            y = rms(x, n1).to(bf); split = lambda t, h: t.view(N, h, self.d).transpose(0, 1)
            Q, K, V = turn(split(lin(y, q, qb), self.h)), turn(split(lin(y, k, kb), self.kv)), split(lin(y, v, vb), self.kv); r = self.h // self.kv
            y = F.scaled_dot_product_attention(Q[None], K.repeat_interleave(r, 0)[None], V.repeat_interleave(r, 0)[None], attn_mask=mask[None, None])[0]
            x = x + lin(y.transpose(0, 1).reshape(N, -1), o).float(); y = rms(x, n2).to(bf); x = x + lin(F.silu(lin(y, gate)) * lin(y, up), down).float()
        return rms(x, self.norm)

    def tree(self, sentences):
        """Nodes [(token, parent or -1)] and, per sentence, its path."""
        nodes, seen, paths = [], {}, []
        for s in sentences:
            at, path = -1, []
            for t in self.tok.encode(s):
                if (at, t) not in seen: seen[at, t] = len(nodes); nodes.append((t, at))
                at = seen[at, t]; path.append(at)
            paths.append(path)
        return nodes, paths

    @torch.no_grad()
    def __call__(self, f, sentences):
        """f (T, 768): what FLARE's encoder makes of the lips."""
        head = torch.cat([self.emb[self.a].float(), self.project(f), self.emb[self.prompt].float()]); return self.score(head, sentences)

    @torch.no_grad()
    def score(self, head, sentences):
        nodes, paths = self.tree([s.lower() for s in sentences]); P, N = len(head), len(nodes); mask = torch.zeros(P + N, P + N, dtype=torch.bool)
        mask[:P, :P] = torch.ones(P, P, dtype=torch.bool).tril(); mask[P:, :P] = True; pos = torch.arange(P + N)
        for i, (_, up) in enumerate(nodes):
            if up >= 0: mask[P + i, P:] = mask[P + up, P:]; pos[P + i] = pos[P + up] + 1
            else: pos[P + i] = P
            mask[P + i, P + i] = True
        x = torch.cat([head, self.emb[[t for t, _ in nodes]].float()]) if nodes else head
        lp = F.linear(self.run(x, pos, mask)[P - 1:].to(torch.bfloat16), unpack(self.head)).float().log_softmax(-1)      # row 0: after the head; row i + 1: after node i
        return [sum(lp[a + 1, b].item() for a, b in zip([-1] + p[:-1], [nodes[i][0] for i in p])) + lp[(p[-1] if p else -1) + 1, self.eos].item() for p in paths]


if __name__ == '__main__': convert(*sys.argv[2:5])
