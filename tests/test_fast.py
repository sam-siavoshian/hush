import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from espnet.nets.pytorch_backend.transformer.attention import MultiHeadedAttention
from hush.fast import _cached_src_attention
import types


def test_cached_source_attention_matches():
    torch.manual_seed(0)
    att = MultiHeadedAttention(4, 32, 0.0).eval()
    ref = MultiHeadedAttention(4, 32, 0.0).eval(); ref.load_state_dict(att.state_dict())
    att._plain_forward = att.forward; att._mem = att._k = att._v = att._mem_shape = None
    att.forward = types.MethodType(_cached_src_attention, att)
    mem = torch.randn(9, 32)
    with torch.no_grad():
        for step in range(3):  # the cache is reused across steps
            q = torch.randn(5, 1, 32)
            m = mem.expand(5, *mem.shape)
            assert torch.allclose(att(q, m, m, None), ref(q, m, m, None), atol=1e-5)
        other = torch.randn(7, 32)  # a new sentence: recomputed, not stale
        m = other.expand(5, *other.shape); q = torch.randn(5, 1, 32)
        assert torch.allclose(att(q, m, m, None), ref(q, m, m, None), atol=1e-5)
