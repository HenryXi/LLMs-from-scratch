# 学习笔记：从零构建大模型

这是我学习《Build a Large Language Model (From Scratch)》配套代码的笔记目录。
原项目：https://github.com/rasbt/LLMs-from-scratch

笔记都放在 `notes/` 下，不改原项目文件，方便同步作者的更新。

## 当前进度（下次从这里继续）

- **正在学**：附录 A，A.7 典型训练循环
- **下一步**：从 notebook 标题 `A.7 A typical training loop` 开始，逐步理解 epoch、每批的前向计算、loss、梯度清零、反向传播和优化器更新
- **已掌握**：A.2 tensor、点积、矩阵乘法和形状规则 `[m, n] @ [n, p] → [m, p]`；A.3、A.4 自动求导和梯度下降（参数往梯度反方向走，loss 变小），计算图和 `grad_fn`，`w` 与 `w.grad` 的区别，`with torch.no_grad():` 暂停记录计算图；`nn.Linear` 参数数 = 输入数 × 节点数 + 节点数，三层网络参数总数为 2213；ReLU 逐元素把负数变为 0、非负数保持不变且不改变形状，非线性层让多层网络不再只是一个线性变换；`NeuralNetwork(50, 3)` 接收形状 `[1, 50]` 的一条样本，经过 `forward` 和三层 Linear 后输出形状 `[1, 3]` 的 logits

### 学习日志

| 日期 | 内容 |
|---|---|
| 2026-12-16 | 开始附录 A。学会点积、矩阵乘法、形状规则；开始学自动求导 |
| 2026-12-16 | 完成梯度实验：手动更新一次参数，loss 从 0.085 降到 0.072。纠正了把梯度当成参数值的误解 |
| 2026-12-17 | 弄懂 `-=` 为什么用减号；`.item()` 只能用在单个数的 tensor 上，梯度形状和参数一样 |
| 2026-12-21 | 分清 `w`（位置）和 `w.grad`（梯度）；理解 `loss` 是 Tensor 对象，`grad_fn` 记录来历组成计算图；没有 `requires_grad` 时 `backward()` 报错 |
| 2026-12-21 | 理解 `with torch.no_grad():`：手动更新参数时暂停记录计算图，不是检查改法对不对 |
| 2026-12-22 | 开始 A.5。用节点理解 `nn.Linear`：每个节点做一次点积加偏置；算出 `nn.Linear(50, 30)` 有 1530 个参数 |
| 2026-12-23 | 算出三层网络参数分别为 1530、620、63，总计 2213；理解 ReLU 的逐元素规则和加入非线性层的直觉 |
| 2026-12-23 | 理解 `NeuralNetwork(50, 3)` 的输入输出含义，以及 `forward` 规定输入经过网络的路线；区分输入特征、模型参数和 logits |
| 2026-12-24 | 理解 A.5 先用随机输入做前向计算，再用 softmax 把 logits 转成总和为 1 的概率；注意此时还没有训练模型 |
| 2026-12-24 | 完成 A.5：理解多层网络构建、前向计算、logits 与 softmax 概率；下一步进入 A.6 学习 Dataset 和 DataLoader |
| 2026-12-25 | 开始 A.6：弄清 `batch_size` 表示每批最多样本数；7 条样本、每批 3 条且不丢尾批会分成 3、3、1 共 3 批；`shuffle` 只改变顺序 |
| 2026-12-25 | 完成 A.6：理解 Dataset 按索引提供特征和标签，DataLoader 自动组成 batch；进入 A.7 学习典型训练循环 |

## 学习目标

通过跑代码、改代码，理解 LLM 的底层原理：文本怎么变成数字、注意力怎么算、GPT 怎么搭起来、模型怎么训练和微调。

## 起点

- 看过书的前几章
- 听过 Q、K、V，知道注意力机制的大意，但不了解细节

## 主线：一条数据流

```
文本 → 分词(ch02) → 词向量(ch02) → 注意力(ch03) → GPT 模型(ch04) → 训练(ch05) → 微调(ch06/07)
```

后面每章都直接用前一章写的代码，所以按顺序学，不跳章。

## 学习路线与进度

| 顺序 | Notebook | 重点 | 投入 | 进度 |
|---|---|---|---|---|
| 0 | `appendix-A/01_main-chapter-code/code-part1.ipynb` | PyTorch 基础：tensor 形状、矩阵乘法 `@`、`nn.Module`、`nn.Linear`（基础不牢再看） | 1 天 | A.5、A.6 已完成；A.7 进行中 |
| 1 | `ch02/01_main-chapter-code/ch02.ipynb` | BPE 分词、滑动窗口造训练样本、token embedding + 位置 embedding | 快速过 | [ ] |
| 2 | `ch03/01_main-chapter-code/ch03.ipynb` | **核心**：从简化注意力一步步加到多头注意力 | 最多 | [ ] |
| 3 | `ch04/01_main-chapter-code/ch04.ipynb` | LayerNorm、GELU、残差连接、Transformer block，拼成完整 GPT 并生成文本 | 多 | [ ] |
| 4 | `ch05/01_main-chapter-code/ch05.ipynb` | loss 计算、训练循环、temperature / top-k 采样、加载 GPT-2 权重 | 多 | [ ] |
| 5 | `ch06`、`ch07` | 微调成分类器、指令微调成对话助手 | 按兴趣 | [ ] |

## 第 3 章的四步（重点）

1. **不带权重的简化注意力**：点积算相似度 → softmax → 对词向量加权求和。理解注意力在“做什么”。
2. **加上可训练的 W_q、W_k、W_v**：Q、K、V 的来历，以及为什么要除以 √d_k。
3. **因果掩码（causal mask）**：生成时不能偷看后面的词，把未来位置遮掉。
4. **多头注意力**：把上面这套并行做多份。

学完后用 `ch03/01_main-chapter-code/multihead-attention.ipynb` 复习，它把整条流程浓缩在一个 notebook 里。

## 学习方法

- **每个 cell 都跑，打印 `.shape`。** 大部分难点是看懂 tensor 形状怎么变。比如注意力权重的形状 `[batch, heads, seq_len, seq_len]` 就是“每个词对每个词打分”。
- **改参数看结果。** 换输入句子、改 `num_heads`、去掉 mask，观察输出变化。
- **合上 notebook 自己写一遍。** 学完第 3 章，不看书写出 `MultiHeadAttention` 类。
- **做习题。** 每章的 `exercise-solutions.ipynb` 是答案，先自己做再对照。
- **对照 `previous_chapters.py` 读。** 第 4 章起会 import 它，里面就是前几章写过的代码。
- **做实验时复制一份 notebook 再改**（如 `ch03-my.ipynb`），或放进 `notes/`，避免和上游更新冲突。

## 主线之后（进阶 bonus）

- `ch04/03_kv-cache`：KV cache，推理加速的关键
- `ch04/04_gqa`、`ch04/07_moe`：分组查询注意力、混合专家
- `ch05/07_gpt_to_llama`、`ch05/11_qwen3`：从 GPT 一步步改成 Llama、Qwen3

## 笔记目录

- [00-环境搭建](00-环境搭建.md)
- [A-PyTorch基础](A-PyTorch基础.md)
  - [A2-矩阵乘法练习.ipynb](A2-矩阵乘法练习.ipynb)：tensor 形状和矩阵乘法的练习
  - [A4-梯度实验.ipynb](A4-梯度实验.ipynb)：自动求导和手动更新参数的实验
