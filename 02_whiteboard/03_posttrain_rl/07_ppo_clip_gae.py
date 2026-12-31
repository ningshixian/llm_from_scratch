import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical

"""标准 PPO (Classic Actor-Critic PPO-Clip)
标准 PPO 重点在于计算广义优势估计（GAE）以及 Actor 的比率截断损失 $L^{CLIP}$。
"""

class PPONetwork(nn.Module):
    """同时输出动作分布对数几率 (Actor) 与状态价值 (Critic)"""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim)
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state):
        logits = self.actor(state)
        value = self.critic(state)
        return logits, value


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    计算广义优势估计 (Generalized Advantage Estimation)
        rewards : 每个时间步收集到的奖励 shape (T,)
        values  : 每个状态的价值估计 shape (T+1,)
        gamma   : 折扣因子 γ
        lam     : GAE 的衰减参数 λ
    返回：
        # advantages: 评价每个动作相对平均水平好多少 (给 Actor 用)
        # returns: 累计期望回报真值 (给 Critic 当回归目标)
    """
    T = rewards.size(0)                     # 时间步数 T，终止时间步为 t=T-1
    advantages = torch.zeros_like(rewards)  # 优势估计数组
    gae = 0                                 # 初始化 GAE 累计值为 0

    for t in reversed(range(T)):    # 从后往前计算
        # dones[t]=1 表示终止步，无下一状态贡献
        next_non_terminal = 1.0 - dones[t].float()
        # TD Error (时序差分误差): (真实奖励 + 对未来的折现预测) - 当前预测
        delta = rewards[t] + gamma * values[t + 1] * next_non_terminal - values[t]
        gae = delta + gamma * lam * next_non_terminal * gae
        advantages[t] = gae

    returns = advantages + values[:-1]
    return advantages, returns  # 优势 回报


def ppo_update_step(
    model: PPONetwork,
    optimizer: torch.optim.Optimizer,
    states: torch.Tensor,
    actions: torch.Tensor,  # 历史行为的索引 [batch_size, 1]
    old_log_probs: torch.Tensor,    # 当初采样的的概率
    returns: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
    c1: float = 0.5,   # 价值函数损失权重
    c2: float = 0.01   # 熵正则化系数 (鼓励探索)
) -> dict:
    """单个 Batch 的 PPO 优化计算"""
    # 优势归一化（降低方差，unbiased=False 防止 B=1 时 NaN）
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

    # 计算新策略的分布
    logits, values = model(states)  # logits: [batch_size, action_dim]
    log_probs = F.log_softmax(logits, dim=-1)   # log(π(a|s)), 形状: [batch_size, action_dim]
    new_log_probs = log_probs.gather(dim=-1, index=actions).squeeze(-1)  # [B] 与 advantages 对齐，避免 [B, B] 静默广播
    old_log_probs = old_log_probs.squeeze(-1).detach()
    entropy = -(log_probs.exp() * log_probs).sum(dim=-1).mean()  # 熵: H = - sum(p * log(p))

    # 1. 策略比率 r_t(theta)
    ratio = torch.exp(new_log_probs - old_log_probs)

    # 2. Actor Loss (取最小值，并取负号因为是梯度下降)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    actor_loss = -torch.min(surr1, surr2).mean()

    # 3. Critic Loss (MSE)=(V_new - V_target)^2
    critic_loss = (values.squeeze(-1) - returns).pow(2).mean()

    # 总损失
    total_loss = actor_loss + c1 * critic_loss - c2 * entropy

    # --- 反向传播与更新 ---
    optimizer.zero_grad()
    total_loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
    optimizer.step()

    return {
        "loss": total_loss.item(),
        "actor_loss": actor_loss.item(),
        "critic_loss": critic_loss.item(),
        "entropy": entropy.item()
    }


# # ==========================================
# # 采样阶段 / Rollout 
# # ==========================================
# @torch.no_grad()
# def rollout():
#     """收集一条完整的轨迹 (Trajectory)
#     缓存每一步的 state、采样的 action、旧策略的 log_prob、Critic 预估的 value、环境即时反馈的 reward 以及终止标志 done。
#     """
#     model.eval()
#     buffer = []
#     state, _ = env.reset()

#     for t in range(rollout_steps):  # 假设玩 200 步
#         # 1. 前向纯推理
#         logits, value = model(state)
#         action = sampling(F.softmax(logits, dim=-1), 1).item()
#         log_prob = F.log_softmax(logits, dim=-1)[action].item()  # 提取对应动作的 log_prob

#         # 2. 与环境交互一步
#         next_state, reward, done, _, _ = env.step(action)

#         # 3. 存入 Buffer
#         buffer.append({
#             "state": state,
#             "action": action,
#             "log_prob": log_prob,
#             "value": value.item(),
#             "reward": reward,
#             "done": done
#         })

#         # 4. 进入下一步，如果死了就重新开局
#         if done:
#             state, _ = env.reset()
#         else:
#             state = next_state

#     _, next_value = model(state)
#     return buffer, next_value.item()


# # ==========================================
# # 单轮训练循环
# # ==========================================
# EPOCHS = 4
# BATCH_SIZE = 64
# model = PPONetwork(state_dim, action_dim)
# optimizer = torch.optim.Adam(model.parameters(), lr=lr)

# def train_step() -> dict:
#     """主入口: 串联 Rollout -> GAE -> Mini-batch 更新"""
#     # 阶段 1: 采样数据 (Rollout)
#     buffer, last_value = rollout(env, model, rollout_steps=200)
#     values = [x["value"] for x in buffer] + [last_value]

#     # 阶段 2: 计算 GAE
#     with torch.no_grad():
#         advantages, returns = compute_gae(rewards, values, dones)
#         advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)   # 优势归一化(Batch-level)

#     # 阶段 3: 多轮小批量更新 (PPO Update)
#     # PPO 的核心特性：同一批数据可以重复训练多个 Epoch (如 4~10 次)
#     model.train()
#     dataset_size = len(buffer)
#     for epoch in range(EPOCHS):
#         permutation = torch.randperm(dataset_size)  # 随机打乱样本索引
        
#         for i in range(0, dataset_size, BATCH_SIZE):
#             batch_idx = permutation[i : i + BATCH_SIZE]
#             # 取出当前 mini-batch 的切片
#             metrics = ppo_update_step(
#                 model=model,
#                 optimizer=optimizer,
#                 states=states[batch_idx],
#                 actions=actions[batch_idx],
#                 old_log_probs=old_log_probs[batch_idx],
#                 returns=returns[batch_idx],
#                 advantages=advantages[batch_idx]
#             )
# 
#             # 打印当前训练损失
#             print(f"Loss: {metrics['loss']:.4f} | Entropy: {metrics['entropy']:.4f}")