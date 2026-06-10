import torch

from servelite.kv_cache.paged_kv_cache import PagedKVCache
from servelite.kv_cache.sequence_kv_manager import SequenceKVManager


def test_request_kv_manager_append_and_read():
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

    # Add 3 tokens.
    # Since block_size = 2:
    # token 0,1 use first block
    # token 2 uses second block
    for _ in range(3):
        key = torch.randn(2, 4)
        value = torch.randn(2, 4)

        keys.append(key)
        values.append(value)

        request_cache.append_token(key, value)

    assert request_cache.num_tokens == 3
    assert request_cache.block_table.num_blocks() == 2
    assert cache.allocator.num_used_blocks == 2

    # Read every token back by logical token index.
    for token_idx in range(3):
        read_key, read_value = request_cache.read_token(token_idx)

        assert torch.allclose(read_key, keys[token_idx])
        assert torch.allclose(read_value, values[token_idx])

    request_cache.free()

    assert request_cache.num_tokens == 0
    assert request_cache.block_table.num_blocks() == 0
    assert cache.allocator.num_used_blocks == 0
    assert cache.allocator.num_free_blocks == 4

def test_request_kv_manager_read_all_tokens():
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

    all_keys, all_values = request_cache.read_all_tokens()

    assert all_keys.shape == (3, 2, 4)
    assert all_values.shape == (3, 2, 4)

    assert torch.allclose(all_keys, torch.stack(keys, dim=0))
    assert torch.allclose(all_values, torch.stack(values, dim=0))