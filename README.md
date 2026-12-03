# mint-repro · SDAT 与策略 Transformer 的对照实现（学习用）

> **这不是官方实现，也不声称复现任何论文指标。**
> 本仓库是我为读懂 MINT 的动作分词与策略结构而写的**对照/学习用**代码：SDAT 多尺度动作 tokenizer、
> 策略 Transformer、意图注入的最小实现。结构参考官方 MINT 仓库与论文（arXiv:2602.08602，MIT），
> 但代码为我重写的精简版本，**不含官方权重**。

## 目的

把“动作 chunk → 多尺度 token → 自回归解码 → 动作”这条链路缩到能在 CPU/单卡上几分钟跑通，
用来验证自己对论文里几个关键设计的理解：

| 设计点 | 我在这个仓库里怎么验证 |
|---|---|
| 多尺度动作 token 化 | `mint/` 里 SDAT 分词器，粗 token 对应意图、细 token 对应执行细节 |
| 动作重建误差 | `scripts/smoke_test.py` 用合成数据检查 encode/decode 往返误差 |
| 意图条件 | 策略侧把意图向量拼进 token 序列，检查长程拼接是否稳定 |
| 分词器训练 | `scripts/train_sdat.py` 在 LIBERO 动作片段上训练分词器 |

## 目录

```
mint/                 SDAT、策略 Transformer、意图注入
scripts/smoke_test.py 合成数据冒烟测试（分词器 + 策略前向）
scripts/train_sdat.py 分词器训练入口
checkpoints/          本地训练的分词器检查点（未随仓库分发）
```

## 跑法

```bash
python scripts/smoke_test.py     # 不需要数据与权重
python scripts/train_sdat.py --help
```

## 与官方实现的关系

- 官方仓库：<https://github.com/huangrm/MINT>（论文 arXiv:2602.08602，MIT）
- 我没有把官方代码搬进本仓库；如果要做**结果级**复现，请用 `mint-eval` / `MINT30M` 两个仓库，
  那两处跑的是官方实现与官方权重。
- 本仓库的定位是“读懂了没有”的自检，不是 benchmark。

## 许可

MIT，与上游一致。若引用方法，请引用原作者论文，不要引用本仓库。
