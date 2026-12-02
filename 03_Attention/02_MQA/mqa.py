import torch
import torch.nn as nn

class MultiQueryAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # 每个头的维度,记为 head_dim

        # Q 独立投影,K/V 共享投影（输出维度为 head_dim）
        self.Wq = nn.Linear(d_model, d_model) 
        self.Wk = nn.Linear(d_model, self.d_k)  # K: [1 × head_dim]
        self.Wv = nn.Linear(d_model, self.d_k)  # V: [1 × head_dim]
        self.wo = nn.Linear(d_model, d_model)
        
        # # 注册为模型的缓冲区,用于存储因果掩码
        # self.register_buffer('mask', torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1))  # 上三角

    def forward(self, x, past_kv=None):
        B, T, D = x.shape  # T: Prefill 阶段为 prompt 长度,Decode 阶段为 1

        print("-----PyTorch broadcast KV----")
        Q = self.Wq(x).view(B, T, self.n_heads, self.d_k) # Q: [H × head_dim]
        # K[B, 1, T, d_k] ->  K[B, H, T, d_k] -> K^T[B, H, d_k, T]
        K = self.Wk(x).unsqueeze(1).expand(B, self.n_heads, T, self.d_k)
        V = self.Wv(x).unsqueeze(1).expand(B, self.n_heads, T, self.d_k)
        # 通过 unsqueeze 和隐式广播实现 K/V 的共享。

        # 2. 转置(Heads 维度到第二维,便于矩阵乘法)
        Q = Q.transpose(1, 2)
        # K = K.transpose(1, 2)
        # V = V.transpose(1, 2)
        
        score = (Q @ K.transpose(-2, -1)) / (self.d_k ** 0.5) 
        score = torch.softmax(score, dim=-1)
        output = score @ V
        print("Multi-Query-attention", output.shape)
        
        # 合并 heads
        output = output.transpose(1, 2).contiguous().view(B, T, -1)
        output = self.wo(output)
        
        return output


if __name__ == "__main__":
    batch_size, seq_len, d_model, n_heads = 2, 4, 8, 2
    x = torch.randn(batch_size, seq_len, d_model)
    attn = MultiQueryAttention(d_model, n_heads)
    output = attn(x)
    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    