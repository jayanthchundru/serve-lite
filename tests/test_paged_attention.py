import torch
import math 

from servelite.attention.paged_attention import paged_attention
from servelite.kv_cache.paged_kv_cache import PagedKVCache
from servelite.kv_cache.sequence_kv_manager import SequenceKVManager


def test_paged_attention_output_shape():
    cache = PagedKVCache(
        num_blocks=4,
        block_size=2,
        num_heads=2,
        head_dim=4,
        dtype=torch.float32,
        device="cpu",
    )

    request_cache = SequenceKVManager(cache)

    for _ in range(3):
        key = torch.randn(2, 4)
        value = torch.randn(2, 4)
        request_cache.append_token(key, value)

    query = torch.randn(2, 4)

    output = paged_attention(query, request_cache)

    assert output.shape == (2, 4)

def test_paged_attention_matches_manual_attention():
    cache = PagedKVCache(
        num_blocks=4,
        block_size=2,
        num_heads=2,
        head_dim=4,
        dtype=torch.float32,
        device="cpu",
    )

    request_cache = SequenceKVManager(cache)

    keys = []
    values = []

    for _ in range(3):
        key = torch.randn(2, 4)
        value = torch.randn(2, 4)

        keys.append(key)
        values.append(value)

        request_cache.append_token(key, value)

    query = torch.randn(2, 4)

    output = paged_attention(query, request_cache)

    keys_tensor = torch.stack(keys, dim=0).transpose(0, 1)
    values_tensor = torch.stack(values, dim=0).transpose(0, 1)

    query_tensor = query.unsqueeze(1)

    scores = torch.matmul(query_tensor, keys_tensor.transpose(-1, -2))
    scores = scores / math.sqrt(query.size(-1))

    weights = torch.softmax(scores, dim=-1)
    expected_output = torch.matmul(weights, values_tensor).squeeze(1)

    assert torch.allclose(output, expected_output, atol=1e-6)

