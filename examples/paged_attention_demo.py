# examples/paged_attention_demo.py

import time

import torch

from servelite.attention.paged_attention import paged_attention
from servelite.kv_cache.paged_kv_cache import PagedKVCache
from servelite.kv_cache.sequence_kv_manager import SequenceKVManager


def main():
    num_blocks = 128
    block_size = 16
    num_heads = 8
    head_dim = 64
    num_tokens = 1024

    cache = PagedKVCache(
        num_blocks=num_blocks,
        block_size=block_size,
        num_heads=num_heads,
        head_dim=head_dim,
        dtype=torch.float32,
        device="cpu",
    )

    seq_cache = SequenceKVManager(cache)

    start = time.time()

    for token_idx in range(num_tokens):
        # Fake query/key/value for one generated token.
        query = torch.randn(num_heads, head_dim)
        key = torch.randn(num_heads, head_dim)
        value = torch.randn(num_heads, head_dim)

        # Store current token KV into paged KV cache.
        seq_cache.append_token(key, value)

        # New query attends to all tokens stored so far.
        output = paged_attention(query, seq_cache)

    end = time.time()

    elapsed = end - start

    print("=" * 50)
    print("ServeLite PagedAttention Demo")
    print("=" * 50)
    print(f"Generated tokens:      {num_tokens}")
    print(f"Block size:            {block_size}")
    print(f"Blocks used:           {cache.allocator.num_used_blocks}")
    print(f"Blocks free:           {cache.allocator.num_free_blocks}")
    print(f"Total time:            {elapsed:.4f} sec")
    print(f"Average ms/token:      {(elapsed / num_tokens) * 1000:.4f}")
    print(f"Output shape:          {tuple(output.shape)}")
    print("=" * 50)

    seq_cache.free()


if __name__ == "__main__":
    main()