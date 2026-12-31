"""
ZeRO (1/2/3) 状态分片账本与 Pipeline Parallelism (GPipe vs 1F1B) 调度面试裸代码

覆盖高频考点：
1. ZeRO-1/2/3 显存占用（以参数量 Φ、DP 并行度 P、FP16 参数+梯度+FP32 Adam 16Φ 为例）：
   - DP:     2Φ + 2Φ + 12Φ = 16Φ
   - ZeRO-1: 2Φ + 2Φ + 12Φ / P （切分优化器状态）
   - ZeRO-2: 2Φ + (2Φ + 12Φ) / P （再切分梯度，梯度用 Reduce-Scatter）
   - ZeRO-3: 16Φ / P （再切分参数，前向/反向按层 All-Gather 参数）
2. Pipeline Parallelism:
   - Bubble Ratio = (p - 1) / (m + p - 1)（p 为 stage 数，m 为 micro-batch 数）
   - GPipe (Fill-Drain) vs 1F1B: 理论气泡率相同，但 1F1B 提前释放反向激活，峰值激活从 O(m) 降至 O(p)
"""


def zero_memory_bytes_per_gpu(num_params: int, dp_size: int, stage: int) -> dict[str, float]:
    """计算 FP16 混合精度 + Adam (b_p=2, b_g=2, b_o=12) 下单卡常驻状态字节数。"""
    assert stage in (0, 1, 2, 3) and dp_size >= 1
    p_bytes = 2.0 * num_params
    g_bytes = 2.0 * num_params
    o_bytes = 12.0 * num_params
    if stage >= 1:
        o_bytes /= dp_size
    if stage >= 2:
        g_bytes /= dp_size
    if stage >= 3:
        p_bytes /= dp_size
    return {
        "params": p_bytes,
        "grads": g_bytes,
        "optimizer": o_bytes,
        "total": p_bytes + g_bytes + o_bytes,
    }


def build_pipeline_schedule(p: int, m: int, policy: str = "1f1b") -> dict:
    """模拟 p 个 stage、m 个 micro-batch 在 fill_drain (GPipe) 与 1f1b 下的调度与峰值激活。"""
    assert p > 0 and m > 0 and policy in ("fill_drain", "1f1b")
    all_fwd = {("F", s, k) for s in range(p) for k in range(m)}
    all_bwd = {("B", s, k) for s in range(p) for k in range(m)}
    done = set()
    timeline = []
    peak_live_activations = [0] * p

    while len(done) < len(all_fwd) + len(all_bwd):
        step_events = []
        fwd_remaining = bool(all_fwd - done)
        for s in range(p):
            ready_f = [("F", s, k) for k in range(m) if ("F", s, k) not in done and (s == 0 or ("F", s - 1, k) in done)]
            ready_b = [("B", s, k) for k in range(m) if ("B", s, k) not in done and ("F", s, k) in done and (s == p - 1 or ("B", s + 1, k) in done)]
            if policy == "fill_drain":
                cand = ready_f if fwd_remaining else ready_b
            else:
                # 1F1B 核心：一旦反向就绪就优先执行反向以尽早释放激活显存
                cand = ready_b if ready_b else ready_f
            if cand:
                step_events.append(cand[0])
        done.update(step_events)
        timeline.append(step_events)

        for s in range(p):
            live = sum(1 for k in range(m) if ("F", s, k) in done and ("B", s, k) not in done)
            peak_live_activations[s] = max(peak_live_activations[s], live)

    total_slots = len(timeline) * p
    active_slots = len(all_fwd) + len(all_bwd)
    bubble_ratio = 1.0 - active_slots / total_slots
    return {
        "policy": policy,
        "steps": len(timeline),
        "bubble_ratio": bubble_ratio,
        "peak_live_activations": peak_live_activations,
    }


if __name__ == "__main__":
    # 1. ZeRO 显存对比（以 1B 参数、8 卡 DP 为例）
    z0 = zero_memory_bytes_per_gpu(10**9, dp_size=8, stage=0)["total"]
    z1 = zero_memory_bytes_per_gpu(10**9, dp_size=8, stage=1)["total"]
    z2 = zero_memory_bytes_per_gpu(10**9, dp_size=8, stage=2)["total"]
    z3 = zero_memory_bytes_per_gpu(10**9, dp_size=8, stage=3)["total"]
    assert z0 == 16e9 and z1 == 5.5e9 and z2 == 3.75e9 and z3 == 2e9

    # 2. Pipeline Fill-Drain vs 1F1B 对比 (p=4 stages, m=12 micro-batches)
    gpipe = build_pipeline_schedule(p=4, m=12, policy="fill_drain")
    onef1b = build_pipeline_schedule(p=4, m=12, policy="1f1b")
    expected_bubble = (4 - 1) / (12 + 4 - 1)
    assert abs(gpipe["bubble_ratio"] - expected_bubble) < 1e-6
    assert abs(onef1b["bubble_ratio"] - expected_bubble) < 1e-6
    # 关键结论：GPipe 峰值激活随 m 线性增长 (O(m)=12)；本贪心 1F1B 峰值 <= 2p-1=7（Megatron 标准 1F1B 限制 warmup=p-s，峰值严格为 p）
    assert gpipe["peak_live_activations"][0] == 12
    assert onef1b["peak_live_activations"][0] <= 2 * 4 - 1
    assert onef1b["peak_live_activations"][0] < gpipe["peak_live_activations"][0]
    print("all ZeRO and Pipeline Parallelism checks passed")
