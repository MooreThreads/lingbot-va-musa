# LingBot-VA on Moore Threads MUSA / S5000

本仓库在 MTT S5000 上验证过两套 LeRobot 数据：

| 数据集 | 已验证训练配置 | 详细说明 |
|---|---|---|
| LIBERO-LONG (`libero-long-lerobot`) | 8 卡、MBS=1、梯度累积=10、5000 steps、Flash SDPA | [`docs/libero_long_s5000.md`](docs/libero_long_s5000.md) |
| RoboTwin (`robotwin-clean-and-aug-lerobot`) | 8 卡、MBS=40、固定 8 latent frames、Flash SDPA、20-step clean run | [`docs/s5000_musa_porting_report.md`](docs/s5000_musa_porting_report.md) |

两套验证的数据形状、batch size 和验收范围不同，不能直接比较 step time 或显存结果。

## 环境

`embodied-keep` 基于 **training-suite v2.1.4-rc1-4.3.5 (musa-train)**：

- Python 3.10
- PyTorch 2.7.1 + torch_musa
- **torchada**（CUDA API 兼容层，flex_attention 必需）
- 8× MTT S5000

## 安装依赖

```bash
docker exec -it embodied-keep bash
cd /workspace/lingbot-va
bash script/install_musa_deps.sh
```

## 冒烟测试

```bash
export LINGBOT_DEVICE=musa
bash script/run_musa_smoke.sh
```

看到 `SMOKE_OK` 且 `flex_compile_out` 在 `musa:0` 上成功，即表示 torchada + flex attention 通路正常。

## Flex Attention

MUSA 上 **不能** 直接用裸 `torch_musa` + `musa:` 设备跑 flex attention。

正确方式：

1. 安装并 `import torchada`（代码已在 `bootstrap_musa()` 里自动完成）
2. 使用 `cuda:0` 设备字符串（由 torchada 映射到 MUSA）
3. 训练时使用 `attn_mode="flex"` + `torch.compile(flex_attention)`（LingBot-VA 默认即是）

未安装 torchada 时，会自动降级为 `torch` attention（SDPA）。

## 推理 / 服务

```bash
export LINGBOT_DEVICE=musa
export PYTHONPATH=/workspace/lingbot-va/wan_va:$PYTHONPATH
python3 wan_va/wan_va_server.py --config-name va_demo_cfg
```

模型 `transformer/config.json` 里推理请用 **`attn_mode: "torch"`** 或 `"flashattn"`，不要用 `"flex"`。

## 训练

```bash
export LINGBOT_DEVICE=musa
bash script/run_va_posttrain_musa.sh
```

分布式后端默认 `nccl`（torchada 会自动映射到 MCCL）。

## RoPE 算子后端

`wan_va/modules/rope_fused.py` 把 attention 里的 3D RoPE 从原来的

```python
view_as_complex(x.to(torch.float64).reshape(B, L, H, -1, 2)) * freqs
```

换成一个 fused kernel，并按可用性分三层选择：

| 后端 | 条件 | 说明 |
|---|---|---|
| `mu_space` | 装了 muSPACE wheel，且张量在 `musa` 设备上 | `mu_space.ops.rope_3d`，MUSA C kernel，自带 autograd 反向 |
| `triton` | 没装 muSPACE，但有 triton | 单 kernel，反向复用同一个 kernel（`SIGN=-1`） |
| `eager` | 总是可用 | 原来的 fp64 complex 表达式，作为数值基准 |

安装 muSPACE（可选，装上才会走 `mu_space` 那一层）。最省事的是从 MUSA 的包索引装与工具链
匹配的变体：

```bash
# 工具链 4.3.8 用 +musa4.3.8，5.2.0 用 +musa5.2.0；版本需 >= 0.1.4（带 rope_3d）
pip install "mu-space==0.1.4+musa5.2.0" \
    --index-url https://dl.mthreads.com/repo/api/pypi/pypi/simple
```

`+musa<x.y.z>` 是本地版本标签，同一个版本在索引里有多个变体，而 PEP 440 下 `+musa5.2.0` 大于
`+musa4.3.8`，所以**不写全 `==` 时 pip 会挑 5.2.0 那个**，在 4.3.8 环境里就会装错；要么写全，
要么用下面的源码构建。

> **0.1.4 还没发到索引上**：`https://dl.mthreads.com/repo/api/pypi/pypi/simple` 目前最新是
> `0.1.3+musa5.2.0` / `0.1.3+musa4.3.8`，所以上面那条 `== 0.1.4+...` 现在会报
> `No matching distribution found`。0.1.4 发布前用源码构建拿 `rope_3d`；发布后上面的命令即可用。

从源码构建（要跟 master，或索引里还没有需要的版本时）：

```bash
git clone https://github.com/MooreThreads/muSPACE.git
cd muSPACE
export MUSA_ARCH=31

# MUSA 版的 TVM FFI 运行时，不在 muSPACE wheel 里
pip install "apache-tvm-ffi>=0.1.9.post3" --index-url https://dl.mthreads.com/repo/api/pypi/pypi/simple

python -m pip wheel . --no-build-isolation --no-deps --wheel-dir dist
python -m pip install --force-reinstall --no-deps dist/mu_space-*.whl
```

**版本要求**：`rope_3d` 是 muSPACE 0.1.4 新增的算子，公开仓库的 `v0.1.0` tag 与索引上目前的
0.1.3 都还没有它。装完确认一下：

```bash
python -c "from mu_space.ops import rope_3d; print(rope_3d)"
```

版本不带 `rope_3d` 时本模块不会报错，会自动回落到 `triton`（或 `eager`），并 warn 一次说明
是哪个后端、因为什么原因被跳过——用 `LINGBOT_ROPE_BACKEND` 或 `rope_backend(x, freqs)` 可以看
当前实际选中的后端。显式钉了 `LINGBOT_ROPE_BACKEND` 但该后端跑不了时，warning 会直接指出
「这次 A/B 测的不是 fused kernel」。

### 批量与表格形状

两个 kernel 都支持 `B > 1`（`batch_native_attention` 的 `MBS > 1` 场景），但表格必须是
**按 batch 的广播形状** `[B, L, 1, D/2]`：

* `mu_space.ops.rope_3d` 自己走表行，因此要求 `freqs.shape[0] == x.shape[0]`——传 `[1, L, 1, D/2]`
  给 `B=2` 的激活会被拒绝（`freqs batch must match x`），本模块会给出明确原因后回落。
* `triton` 后端同样要求 `[B, L, 1, D/2]`。
* 表里**不能有 head 轴**（`[B, L, H, D/2]`）：kernel 按下标取行，带 head 轴会读到错行而静默算错
  （实测 `max_abs` 1.49）。这类输入现在会在入口被拒绝。

`eager` 路径仍然接受 `[B, L, H, D/2]`（它按复数乘法广播），所以需要 per-head 表时应显式
`LINGBOT_ROPE_MODE=eager`。

`LINGBOT_ROPE_MODE` 控制是否启用 fused 路径：

- `eager`（默认）：始终走原来的 fp64 表达式，不改变任何数值；
- `kernel`：优先 `mu_space`，其次 `triton`，都不可用时回退到 `eager` 并 warn 一次。

`LINGBOT_ROPE_BACKEND=mu_space|triton` 可以把 fused 后端钉到某一个，便于 A/B 对照。

### 注意 torchada

`mu_space.ops.rope_3d` 的 FFI 入口按 DLPack 设备类型校验，只接受 MUSA 张量。torchada 把
`cuda:N` **映射成 MUSA 设备**：装了 torchada 之后 `torch.device("cuda:0")` 就是
`device(type='musa', index=0)`，`torch.empty(device="cuda:0")` 拿到的张量
`.device.type == "musa"`（torchada 0.1.86 与 0.1.116 实测一致）。

因此**默认训练路径（torchada 开启）就会命中 `mu_space`**，不需要为了 RoPE 关掉 torchada——
关掉反而会失去 flex attention。`LINGBOT_DISABLE_TORCHADA=1` 只适用于没有 torchada 的环境：
此时设备字符串变成 `musa:N`、`default_attn_mode()` 把 flex/flashattn 降级成 SDPA，但 RoPE 仍然
走 `mu_space`。

两种模式下 RoPE 都是同一个 kernel，差别只在 attention 后端：

| 模式 | attention | RoPE |
| --- | --- | --- |
| torchada 开（默认） | flex（BlockMask） | `mu_space` |
| torchada 关 | torch SDPA | `mu_space` |

用 `rope_backend(x, freqs)` 可以确认当前实际命中的是哪一层。

### 对照数据

`script/validate_rope_backends.py` 用模型自己的 `WanRotaryPosEmbed` 造表、按
`[1, 1024, 24, 128]` bf16 的激活做三方对照（单卡 S5000，bf16，warmup 20 /
iterations 100 / repeats 5，设备事件计时）：

| 后端 | 前向 p50 (ms) | 前向+反向 p50 (ms) | 对 eager 前向加速 | 对 eager 前向+反向加速 |
|---|---:|---:|---:|---:|
| `eager` | 0.1840 | 0.3760 | 1.00x | 1.00x |
| `mu_space` | 0.0467 | 0.1290 | 3.94x | 2.92x |
| `triton` | 0.0652 | 0.2032 | 2.82x | 1.85x |

数值上三个后端在 bf16 的一个 ulp 内一致：前向对 `eager` 的 max_abs 为 `7.812e-03`
（即 |y|≈1 处的单个 bf16 ulp），反向 max_abs 为 `1.562e-02`，`mu_space` 与 `triton`
互相之间同样是一个 ulp。`--steps 20` 的 20 步权重轨迹对比中，两个 fused 后端对
`eager` 轨迹的最大漂移为 `5.859e-03`（相对 `7.407e-02`，出现在数值极小的元素上），
每步中位耗时分别为 `0.1557 ms`（`mu_space`）与 `0.2419 ms`（`triton`），`eager` 为
`0.4474 ms`。

### 为什么是一个 ulp

两条路径的中间精度不同，但都只做**一次** bf16 舍入：`eager` 在 complex128（fp64）里做复乘、
结果落回 bf16；fused 在 fp32 里做 FMA、结果同样落回 bf16。RoPE 是逐元素的 2×2 旋转
（`y0 = x0·c − x1·s`，`y1 = x0·s + x1·c`），没有归约、没有累加，所以 fp32 与 fp64 的中间误差
（相对 ~1e-7）只会偶尔把最后一次舍入推到相邻档位，既不会累积，也不存在随序列长度放大的通道。

实测差异因此就是一个 bf16 ulp（相对 `7.8e-3` ≈ 2⁻⁷，即相邻的两个 bf16 值）：前向 max_abs
`7.812e-03`（|y|≈1 处）、反向 `1.562e-02`（|g|≈2–4 处），都在 bf16 的 `1e-2` 容差内；20 步
权重轨迹的最大漂移 `5.859e-03` 也停在同一量级。也就是说 fused 给出的是"正确舍入值的相邻档位"，
不是精度退化。需要与旧实现逐位相同时，把 `LINGBOT_ROPE_MODE` 留在默认的 `eager`。

## 环境变量

| 变量 | 说明 |
|---|---|
| `LINGBOT_DEVICE=musa` | 强制使用 MUSA |
| `LINGBOT_DISABLE_TORCHADA=1` | 禁用 torchada（flex 降级为 torch SDPA；RoPE 仍走 `mu_space`） |
| `LINGBOT_DIST_BACKEND=nccl` | 分布式后端（torchada 下推荐 nccl） |
| `LINGBOT_DISABLE_FLEX=1` | 禁用 flex attention 编译 |
| `LINGBOT_ROPE_MODE=eager\|kernel` | RoPE 是否走 fused kernel（默认 `eager`，逐位不变） |
| `LINGBOT_ROPE_BACKEND=mu_space\|triton` | 把 fused RoPE 后端钉到某一个，用于 A/B |

## 注意

- 代码通过 `cuda:` 设备字符串 + torchada 运行在 MUSA 上
- 容器内通常无法访问 GitHub，代码需从本机打包同步
- 预训练权重需提前放到 `/workspace` 或 PVC 挂载路径
