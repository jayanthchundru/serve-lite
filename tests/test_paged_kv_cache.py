import torch

from servelite.kv_cache.paged_kv_cache import PagedKVCache


def test_paged_kv_cache_write_and_read():
    # Small CPU cache for testing.
    cache = PagedKVCache(
        num_blocks=4,
        block_size=8,
        num_heads=2,
        head_dim=4,
        dtype=torch.float32,
        device="cpu",
    )

    # Allocate one physical block.
    block_id = cache.allocate_block()

    # Fake key/value for one token.
    # Shape: [num_heads, head_dim]
    key = torch.randn(2, 4)
    value = torch.randn(2, 4)

    # Write KV into block_id at offset 0.
    cache.write(block_id, offset=0, key=key, value=value)

    # Read KV back from the same location.
    read_key, read_value = cache.read(block_id, offset=0)

    # Check that stored and retrieved values match.
    assert torch.allclose(read_key, key)
    assert torch.allclose(read_value, value)

    # Free the block after request is done.
    cache.free_block(block_id)

    assert cache.allocator.num_used_blocks == 0
    assert cache.allocator.num_free_blocks == 4