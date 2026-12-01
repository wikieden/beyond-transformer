"""第 43 章 混合架构与统一框架：几层 attention 就够？Jamba 的 1 : 7 让 KV cache 小 8 倍；
RWKV 的 WKV 是“按通道指数衰减 + 当前 token 加分”的加权平均，也能写成递推；
第 37–42 章的模型都能写成 S_t = (门) ⊙ S_{t−1} · (擦除) + (写入)，只是门和擦除不同。

讲义：beyond-transformer/notes/lessons/43-hybrid.md
运行：uv run python ch43_hybrid.py
"""

import numpy as np



# 下面三个参照实现照抄自第 38、39、42 章（ch38_retnet.recurrent、ch39_gla.recurrent、ch42_deltanet.step），
# 抄过来是为了让本章 notebook 单独也能跑；状态形状和读出方式保持各章原样。
def retnet_recurrent(q, k, v, g):
    s = np.zeros((q.shape[1], v.shape[1]))
    out = []
    for qn, kn, vn in zip(q, k, v):
        s = g * s + np.outer(kn, vn)
        out.append(qn @ s)
    return np.array(out)


def gla_recurrent(q, k, v, a):
    s = np.zeros((q.shape[1], v.shape[1]))
    out = []
    for qt, kt, vt, at in zip(q, k, v, a):
        s = at[:, None] * s + np.outer(kt, vt)
        out.append(qt @ s)
    return np.array(out)


def delta_step(s, k, v, kind, beta=1.0, alpha=1.0):
    if kind == "gated_delta":
        s = alpha * s
    return s - beta * np.outer(s @ k - v, k)


def kv_cache_gib(n_attn_layers, n_kv_heads, d_head=128, tokens=256 * 1024, bytes_per=2):
    """KV cache = 2（K 和 V）× 层数 × KV 头数 × 头维度 × token 数 × 字节。只有 attention 层有。"""
    return 2 * n_attn_layers * n_kv_heads * d_head * tokens * bytes_per / 2**30


def ssm_state_mib(n_ssm_layers, d_model=4096, expand=2, n_state=16, bytes_per=2):
    """Mamba 层的状态：每层 (E·D) × N 个数，和上下文长度无关。"""
    return n_ssm_layers * expand * d_model * n_state * bytes_per / 2**20


def pattern(layers=8, a=1, m=7):
    """a : m 的混合：每 a + m 层里 a 层 attention（A）、m 层 Mamba（M）。attention 放在哪一层是设计选择，这里放在每组中间。"""
    group = ["M"] * m
    for i in range(a):
        group.insert((m + a) // 2 + i, "A")
    return "".join(group * (layers // (a + m)))


def wkv_direct(w, u, k, v):
    """RWKV 式 (16)：wkv_t = (Σ_{i<t} e^{−(t−1−i)w + k_i} v_i + e^{u + k_t} v_t) / (同样的权重求和)。按通道算。"""
    t_len = len(k)
    out = []
    for t in range(t_len):
        num = np.exp(u + k[t]) * v[t]
        den = np.exp(u + k[t])
        for i in range(t):
            wt = np.exp(-(t - 1 - i) * w + k[i])
            num = num + wt * v[i]
            den = den + wt
        out.append(num / den)
    return np.array(out)


def wkv_recurrent(w, u, k, v):
    """同一个量的递推：a_t、b_t 是分子、分母的累加，每步乘 e^{−w} 衰减；当前 token 额外加 e^{u + k_t}。"""
    a = np.zeros_like(v[0])
    b = np.zeros_like(v[0])
    out = []
    for kt, vt in zip(k, v):
        out.append((a + np.exp(u + kt) * vt) / (b + np.exp(u + kt)))
        a = np.exp(-w) * a + np.exp(kt) * vt
        b = np.exp(-w) * b + np.exp(kt)
    return np.array(out)


def unified(q, k, v, kind, gamma=0.9, alpha=None, beta=None):
    """统一递推（状态 S 是 d_v × d_k，读出 o = S q）：
       linear   S = S + v kᵀ
       retnet   S = γ S + v kᵀ
       gla      S = S · diag(α_t) + v kᵀ（按 key 维度逐列衰减）
       mamba2   S = a_t S + v kᵀ（标量门）
       delta    S = S (I − β k kᵀ) + β v kᵀ
       gdelta   S = a_t S (I − β k kᵀ) + β v kᵀ"""
    d_v, d_k = v.shape[1], k.shape[1]
    s = np.zeros((d_v, d_k))
    out = []
    for t in range(len(q)):
        kt, vt = k[t], v[t]
        if kind == "linear":
            s = s + np.outer(vt, kt)
        elif kind == "retnet":
            s = gamma * s + np.outer(vt, kt)
        elif kind == "gla":
            s = s * alpha[t][None, :] + np.outer(vt, kt)
        elif kind == "mamba2":
            s = alpha[t] * s + np.outer(vt, kt)
        elif kind == "delta":
            s = s @ (np.eye(d_k) - beta[t] * np.outer(kt, kt)) + beta[t] * np.outer(vt, kt)
        elif kind == "gdelta":
            s = alpha[t] * s @ (np.eye(d_k) - beta[t] * np.outer(kt, kt)) + beta[t] * np.outer(vt, kt)
        out.append(s @ q[t])
    return np.array(out)


def check_unified(seed=0):
    """用统一递推重算前几章的模型，和那几章的代码比。"""
    rng = np.random.default_rng(seed)
    n, d = 12, 4
    q, k, v = (rng.normal(size=(n, d)) for _ in range(3))
    kn = k / np.linalg.norm(k, axis=1, keepdims=True)
    av = rng.uniform(0.7, 1, (n, d))
    a1 = rng.uniform(0.7, 1, n)
    bt = rng.uniform(0.2, 1, n)
    res = {}
    res["RetNet（第 38 章）"] = np.abs(unified(q, k, v, "retnet", gamma=0.9) - retnet_recurrent(q, k, v, 0.9)).max()
    res["GLA（第 39 章）"] = np.abs(unified(q, k, v, "gla", alpha=av) - gla_recurrent(q, k, v, av)).max()
    s = np.zeros((d, d))
    ref = []
    for t in range(n):
        s = delta_step(s, kn[t], v[t], "gated_delta", beta=bt[t], alpha=a1[t])
        ref.append(s @ q[t])
    res["Gated DeltaNet（第 42 章）"] = np.abs(unified(q, kn, v, "gdelta", alpha=a1, beta=bt) - np.array(ref)).max()
    return res


def main():
    print("第一步 混合：KV cache 只跟 attention 层有关（256K 上下文，16 bit）")
    rows = [("LLaMA-2 7B：32 层全 attention、32 个 KV 头", 32, 32), ("Mistral 7B：32 层全 attention、8 个 KV 头（GQA）", 32, 8),
            ("Jamba：32 层里 4 层 attention（1 : 7）、8 个 KV 头", 4, 8)]
    for name, la, kv in rows:
        print(f"  {name}：{kv_cache_gib(la, kv):.0f} GiB")
    print(f"  Jamba 另外 28 层 Mamba 的状态：{ssm_state_mib(28):.0f} MiB，和上下文长度无关")
    print(f"  1 : 7 的排法（每 8 层一组，示意）：{pattern(32)}")

    print("\n第二步 RWKV 的 WKV：直接求和 = 递推")
    rng = np.random.default_rng(0)
    k, v = rng.normal(size=(10, 4)), rng.normal(size=(10, 4))
    w, u = np.array([0.1, 0.5, 1.0, 3.0]), np.full(4, 0.5)
    print(f"  4 个通道衰减 w = {w.tolist()}：两种算法最大误差 {np.abs(wkv_direct(w, u, k, v) - wkv_recurrent(w, u, k, v)).max():.1e}")
    print(f"  隔 10 步的权重 e^(−10w)：{np.round(np.exp(-10 * w), 5).tolist()}（有的通道记得久、有的只看眼前）")

    print("\n第三步 统一框架：一个递推重算前几章的模型")
    for name, err in check_unified().items():
        print(f"  {name}：和那章的代码最大误差 {err:.1e}")


if __name__ == "__main__":
    main()
