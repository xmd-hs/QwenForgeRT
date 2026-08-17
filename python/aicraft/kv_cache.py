from dataclasses import dataclass
import numpy as np

@dataclass
class PagedKVCache:
    num_blocks: int
    block_tokens: int
    num_heads: int
    head_dim: int
    dtype: object = np.float32

    def __post_init__(self):
        shape = (self.num_blocks, 2, self.block_tokens, self.num_heads, self.head_dim)
        self.data = np.zeros(shape, dtype=self.dtype)
        self.free = list(range(self.num_blocks))
        self.tables = {}

    def allocate(self, request_id, tokens):
        blocks = (tokens + self.block_tokens - 1) // self.block_tokens
        if blocks > len(self.free):
            raise MemoryError("KV cache exhausted")
        ids = [self.free.pop() for _ in range(blocks)]
        self.tables[request_id] = ids
        return ids

    def release(self, request_id):
        self.free.extend(self.tables.pop(request_id, []))

    def usage(self):
        return {"used_blocks": self.num_blocks - len(self.free), "total_blocks": self.num_blocks}
