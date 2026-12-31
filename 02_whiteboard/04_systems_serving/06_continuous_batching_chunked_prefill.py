"""
Continuous Batching + Chunked Prefill 调度面试裸代码

核心考点：
1. 静态批处理 (Static Batching) 痛点：必须等 batch 内最长请求生成完才能一起释放与接纳新请求，GPU 空转
2. Continuous Batching (Iteration-level Scheduling):
   - 每轮迭代结束后立刻踢出已到达 EOS / max_tokens 的请求并归还 KV Blocks
   - 在 Slot 上限、KV Block 显存上限、每轮 Token 预算 (max_num_batched_tokens) 下动态补充 waiting 请求
3. Chunked Prefill: 将长 Prompt 拆成不超过 prefill_chunk_size 的块，与 Decode 请求混排在同一批中，避免长 Prefill 阻塞已有 Decode 请求的 TPOT
"""

from dataclasses import dataclass


@dataclass
class InferRequest:
    req_id: str
    remaining_prefill: int
    remaining_decode: int
    kv_blocks: int
    status: str = "waiting"  # waiting / active / completed

    @property
    def phase(self) -> str:
        return "prefill" if self.remaining_prefill > 0 else "decode"


class ContinuousBatchScheduler:
    def __init__(
        self,
        max_batch_size: int,
        total_kv_blocks: int,
        max_num_batched_tokens: int,
        prefill_chunk_size: int,
    ):
        self.max_batch_size = max_batch_size
        self.free_kv_blocks = total_kv_blocks
        self.max_num_batched_tokens = max_num_batched_tokens
        self.prefill_chunk_size = prefill_chunk_size
        self.active: list[InferRequest] = []
        self.waiting: list[InferRequest] = []

    def add_request(self, req: InferRequest) -> None:
        self.waiting.append(req)

    def _token_demand(self, req: InferRequest) -> int:
        if req.phase == "prefill":
            return min(req.remaining_prefill, self.prefill_chunk_size)
        return 1 if req.remaining_decode > 0 else 0

    def step(self) -> dict:
        """执行一轮调度：释放已完成请求 -> 接纳等待队列 -> 推进一轮计算。"""
        # 1. 回收已完成请求的槽位与 KV Blocks
        still_active, completed = [], []
        for req in self.active:
            if req.status == "completed":
                self.free_kv_blocks += req.kv_blocks
                completed.append(req.req_id)
            else:
                still_active.append(req)
        self.active = still_active

        # 2. 计算 active 请求本轮占用的 token 预算
        used_tokens = sum(self._token_demand(r) for r in self.active)
        free_tokens = self.max_num_batched_tokens - used_tokens
        free_slots = self.max_batch_size - len(self.active)

        # 3. 按 FCFS + 资源三重门槛（Slot / KV Block / Token Budget）接纳新请求
        while self.waiting:
            cand = self.waiting[0]
            demand = self._token_demand(cand)
            if free_slots <= 0 or self.free_kv_blocks < cand.kv_blocks or free_tokens < demand:
                break
            self.waiting.pop(0)
            cand.status = "active"
            self.active.append(cand)
            free_slots -= 1
            self.free_kv_blocks -= cand.kv_blocks
            free_tokens -= demand

        # 4. 模拟本轮迭代执行并更新剩余工作量
        scheduled = []
        for req in self.active:
            amt = self._token_demand(req)
            scheduled.append((req.req_id, req.phase, amt))
            if req.phase == "prefill":
                req.remaining_prefill -= amt
                if req.remaining_prefill == 0 and req.remaining_decode == 0:
                    req.status = "completed"
            else:
                req.remaining_decode -= amt
                if req.remaining_decode == 0:
                    req.status = "completed"

        return {
            "scheduled": scheduled,
            "completed_released": completed,
            "waiting_count": len(self.waiting),
            "free_kv_blocks": self.free_kv_blocks,
        }


if __name__ == "__main__":
    sched = ContinuousBatchScheduler(
        max_batch_size=2,
        total_kv_blocks=6,
        max_num_batched_tokens=6,
        prefill_chunk_size=4,
    )
    sched.add_request(InferRequest("r1", remaining_prefill=6, remaining_decode=2, kv_blocks=3))
    sched.add_request(InferRequest("r2", remaining_prefill=2, remaining_decode=1, kv_blocks=2))
    sched.add_request(InferRequest("r3", remaining_prefill=2, remaining_decode=1, kv_blocks=2))

    # 第 1 轮：r1 消耗 4 prefill tokens，r2 消耗 2 prefill tokens，r3 因 max_batch_size=2 等待
    s1 = sched.step()
    assert s1["scheduled"] == [("r1", "prefill", 4), ("r2", "prefill", 2)]
    assert s1["waiting_count"] == 1 and s1["free_kv_blocks"] == 1

    # 第 2 轮：r1 继续 chunked prefill(2)，r2 已进入 decode(1) 并在本轮完成
    s2 = sched.step()
    assert s2["scheduled"] == [("r1", "prefill", 2), ("r2", "decode", 1)]

    # 第 3 轮：r2 释放槽位与 2 个 KV blocks，r3 立刻被接纳与 r1(decode) 同批执行
    s3 = sched.step()
    assert s3["completed_released"] == ["r2"]
    assert s3["scheduled"] == [("r1", "decode", 1), ("r3", "prefill", 2)]
    print("all continuous batching checks passed")
