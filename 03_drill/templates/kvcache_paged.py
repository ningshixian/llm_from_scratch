"""默写题: vLLM PagedAttention KV Cache Manager
要求: 实现物理块池分配 (Prefill 按 ceil(L/block_size))、Decode 跨页扩容、释放与按 block_table 读取计算 Attention。
"""
import math
import torch
import torch.nn.functional as F


class RequestState:
    def __init__(self, request_id: int, prompt_len: int):
        self.request_id = request_id
        self.seq_len = prompt_len
        self.block_table: list[int] = []


class PagedKVCacheManager:
    def __init__(self, num_blocks: int, block_size: int, num_kv_heads: int, head_dim: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.k_pool = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim)
        self.v_pool = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim)
        self.free_blocks: list[int] = list(range(num_blocks))

    def allocate_for_prefill(self, req: RequestState, k: torch.Tensor, v: torch.Tensor) -> None:
        raise NotImplementedError("TODO: allocate physical blocks and write prefill KV")

    def append_for_decode(self, req: RequestState, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        raise NotImplementedError("TODO: append 1 decode token KV, allocating new block when crossing boundary")

    def release(self, req: RequestState) -> None:
        raise NotImplementedError("TODO: release physical blocks back to free_blocks")

    def paged_attention_decode(self, req: RequestState, q: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: gather KV via block_table and compute attention for q [H_kv, D_h]")
