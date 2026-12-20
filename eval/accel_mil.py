"""Run a converted Core ML (ML Program) function without Core ML, to check the conversion on Linux.

Core ML itself only predicts on macOS. This reads the .mlpackage back into coremltools' MIL form and executes
the ~25 operation types the Hush encoders use with PyTorch, so the *converted graph and its stored weights*
(16-bit if converted that way) can be compared with the original network here. Arithmetic is done in 32-bit:
this checks the graph and the weight rounding, not the 16-bit arithmetic of the Mac GPU / Neural Engine
(`python -m hush.accel_bench` measures that on the Mac).
"""
import numpy as np
import torch
import torch.nn.functional as F


def load_program(path):
    import coremltools as ct
    from coremltools.converters.mil.frontend.milproto.load import load as mil_load
    ml = ct.models.MLModel(path, skip_model_load=True)
    spec = ml.get_spec()
    return mil_load(spec, specification_version=spec.specificationVersion, file_weights_dir=ml.weights_dir)


def _t(v):
    if isinstance(v, np.ndarray):
        if v.dtype == np.float16 or v.dtype == np.float64:
            v = v.astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(v))
    return v


def run(prog, function, feeds):
    """feeds: {input name: tensor}. Returns {output name: tensor}."""
    fn = prog.functions[function]
    env = {k: v.float() for k, v in feeds.items()}

    def val(var):
        if isinstance(var, (list, tuple)):
            return [val(v) for v in var]
        if var.name in env:
            return env[var.name]
        if var.val is not None:
            return _t(var.val) if isinstance(var.val, np.ndarray) else var.val
        raise KeyError(var.name)

    def lst(v):
        return [int(i) for i in (v.tolist() if hasattr(v, 'tolist') else v)]

    ops = [op for op in fn.operations]
    last = {}  # variable name -> index of the last operation that reads it (to free memory early)
    for i, op in enumerate(ops):
        for v in op.inputs.values():
            for u in (v if isinstance(v, (list, tuple)) else [v]):
                last[u.name] = i
    keep = {o.name for o in fn.outputs}
    for i, op in enumerate(ops):
        t = op.op_type
        if t == 'const':
            continue
        a = {k: val(v) for k, v in op.inputs.items()}
        x = a.get('x')
        if t == 'cast':
            out = x.float() if 'fp' in a['dtype'] else x.long()
        elif t == 'pad':
            p = lst(a['pad'])  # MIL: [dim_k begin, dim_k end, ...] for the last len/2 dims, first dim first
            assert a.get('mode', 'constant') == 'constant'
            pairs = [p[i:i + 2] for i in range(0, len(p), 2)]
            out = F.pad(x, [q for pr in reversed(pairs) for q in pr], value=float(a.get('constant_val', 0.0)))
        elif t == 'slice_by_index':
            n = x.dim(); b, e = lst(a['begin']), lst(a['end'])
            s = lst(a['stride']) if 'stride' in a else [1] * n
            bm = [bool(i) for i in a['begin_mask']] if 'begin_mask' in a else [False] * n
            em = [bool(i) for i in a['end_mask']] if 'end_mask' in a else [False] * n
            sq = [bool(i) for i in a['squeeze_mask']] if 'squeeze_mask' in a else [False] * n
            idx = tuple((b[i] if sq[i] else slice(None if bm[i] else b[i], None if em[i] else e[i], s[i])) for i in range(n))
            out = x[idx]
        elif t == 'stack':
            out = torch.stack(a['values'], int(a['axis']))
        elif t == 'concat':
            out = torch.cat(a['values'], int(a['axis']))
        elif t == 'conv':
            w, bias = a['weight'], a.get('bias')
            nd = w.dim() - 2
            strides = lst(a['strides']) if 'strides' in a else [1] * nd
            dil = lst(a['dilations']) if 'dilations' in a else [1] * nd
            pt = a.get('pad_type', 'valid')
            if pt == 'custom':
                p = lst(a['pad']); assert all(p[2 * i] == p[2 * i + 1] for i in range(nd)); pad = [p[2 * i] for i in range(nd)]
            else:
                assert pt == 'valid'; pad = [0] * nd
            f = F.conv1d if nd == 1 else F.conv2d
            out = f(x, w, bias, strides, pad, dil, int(a.get('groups', 1)))
        elif t == 'max_pool':
            p = lst(a['pad']); assert a['pad_type'] == 'custom' and p[0] == p[1] and p[2] == p[3]
            out = F.max_pool2d(x, lst(a['kernel_sizes']), lst(a['strides']), [p[0], p[2]], ceil_mode=bool(a.get('ceil_mode', False)))
        elif t == 'silu':
            out = x * torch.sigmoid(x)
        elif t == 'sigmoid':
            out = torch.sigmoid(x)
        elif t == 'relu':
            out = torch.relu(x)
        elif t == 'add':
            out = x + a['y']
        elif t == 'sub':
            out = x - a['y']
        elif t == 'mul':
            out = x * a['y']
        elif t == 'real_div':
            out = x / a['y']
        elif t == 'reduce_mean':
            out = x.mean(lst(a['axes']), keepdim=bool(a.get('keep_dims', False)))
        elif t == 'linear':
            out = F.linear(x, a['weight'], a.get('bias'))
        elif t == 'expand_dims':
            out = x
            for ax in sorted(lst(a['axes'])):
                out = out.unsqueeze(ax)
        elif t == 'squeeze':
            out = x
            for ax in sorted(lst(a['axes']), reverse=True):
                out = out.squeeze(ax)
        elif t == 'layer_norm':
            axes = lst(a['axes']); assert axes in ([-1], [x.dim() - 1])
            out = F.layer_norm(x, x.shape[-1:], a.get('gamma'), a.get('beta'), float(a.get('epsilon', 1e-5)))
        elif t == 'reshape':
            out = x.reshape(lst(a['shape']))
        elif t == 'transpose':
            out = x.permute(lst(a['perm']))
        elif t == 'matmul':
            y = a['y']
            if a.get('transpose_x', False): x = x.transpose(-1, -2)
            if a.get('transpose_y', False): y = y.transpose(-1, -2)
            out = torch.matmul(x, y)
        elif t == 'softmax':
            out = torch.softmax(x, int(a['axis']))
        elif t == 'split':
            if 'split_sizes' in a:
                out = torch.split(x, lst(a['split_sizes']), int(a['axis']))
            else:
                out = torch.chunk(x, int(a['num_splits']), int(a['axis']))
        else:
            raise NotImplementedError(f'MIL op {t}')
        outs = out if isinstance(out, (tuple, list)) else [out]
        assert len(outs) == len(op.outputs), t
        for var, o in zip(op.outputs, outs):
            assert var.shape is None or tuple(var.shape) == tuple(o.shape), (t, var.name, var.shape, tuple(o.shape))
            env[var.name] = o
        del a, x, out, outs
        for v in op.inputs.values():
            for u in (v if isinstance(v, (list, tuple)) else [v]):
                if last.get(u.name) == i and u.name in env and u.name not in keep:
                    del env[u.name]
    return {o.name: env[o.name] for o in fn.outputs}


def summary(prog):
    """{function: (counts of operation types, input shapes)}."""
    import collections
    out = {}
    for name, fn in prog.functions.items():
        out[name] = (dict(collections.Counter(op.op_type for op in fn.operations)),
                     {k: tuple(v.shape) for k, v in fn.inputs.items()})
    return out
