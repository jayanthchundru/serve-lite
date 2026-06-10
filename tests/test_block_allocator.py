from servelite.kv_cache.block_allocator import BlockAllocator
from servelite.kv_cache.block_table import BlockTable


def test_allocator_and_block_table():
    allocator = BlockAllocator(num_blocks=4)
    table = BlockTable()

    # allocate 3 physical KV blocks
    block_ids = allocator.allocate_many(3)

    assert len(block_ids) == 3
    assert allocator.num_used_blocks == 3
    assert allocator.num_free_blocks == 1

    # map logical blocks to physical blocks
    table.extend(block_ids)

    assert table.num_blocks() == 3
    assert table.get_physical_block(0) == block_ids[0]
    assert table.get_physical_block(1) == block_ids[1]
    assert table.get_physical_block(2) == block_ids[2]

    # free blocks after request finishes
    released_blocks = table.clear()
    allocator.free_many(released_blocks)

    assert allocator.num_used_blocks == 0
    assert allocator.num_free_blocks == 4