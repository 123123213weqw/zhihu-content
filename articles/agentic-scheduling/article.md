---
title: Agentic 负载怎么调度:prefill 和 decode 抢的是什么,chunk 该切多大
topics: []
status: published
url: https://zhuanlan.zhihu.com/p/2111429792125998317
id: 2111429792125998317
created: 2026-12-02
published: 2026-12-02
tags: [llm-serving, scheduling, vllm, prefill-decode, chunked-prefill, cuda-graph]
column: c_2108645240148185763
---

agent 一多,推理服务的负载就变了。一次对话变成几十次工具调用,每次只输出几十到几百个 token,但系统提示和工具定义一次比一次长。

这类负载怎么调度,和聊天机器人不是一回事。这篇按资源、形状、长度三件事讲清楚:prefill 和 decode 为什么抢同一批 SM,边界在哪,chunk 该切多大,短序列和长序列分别怎么调。

## 一、agentic 负载长什么样

四个特征。

轮次多、单轮短。一次工具调用就是一轮,输出几十到几百 token,请求却来得很密。

前缀长且重复。系统提示、工具定义、历史对话占 prompt 的大头,真正新增的只有几百 token。

长度不可预测。工具返回多长、模型要不要继续想,事先不知道。

突发。一个 agent 循环里,几个子任务同时发出来。

所以它既不能像离线批处理那样攒大 batch,也不能像单轮聊天那样一锤子买卖。

## 二、动态 batching:一个预算,decode 先吃

以 vLLM V1 为例。它不区分 prefill 阶段和 decode 阶段,只算每个请求还有多少 token 没算:

$$\text{remaining} = \text{prompt} + \text{generated} - \text{computed}$$

每步给一个 token 预算,默认 2048,按三条约束往里塞:每步算多少 token,由 `max_num_batched_tokens` 定;同时跑多少条序列,由 `max_num_seqs` 定;KV 放不放得下,由可用块数定。

分配顺序是 decode 优先。正在解码的序列先吃预算,剩下的才给 prefill。prefill 太长就切块,这一轮算不完的标成 partial,下一轮接着算。V1 里 chunked prefill 默认是开的。

这一条对 agentic 特别重要:一个几万 token 的 prompt 不能把 decode 的 TPOT 堵死。

## 三、为什么两者抢同一批 SM

先看各自在 SM 里干什么。

prefill 是 GEMM。M 是这一步的 token 数,几百到几千,K 和 N 是隐藏维。张量核被喂满,CTA 活得长,占着共享内存和寄存器不放。

decode 是 GEMV 加 attention。M 只有 batch 那么大,每个权重读一次、乘一行激活。张量核也在用,但每次 MMA 很小,利用率常常只有个位数到两成;时间花在等 HBM。

冲突有两层。第一层是槽位:CTA 一旦上了 SM 就不被抢占,prefill 的长 CTA 把 SM、共享内存、寄存器占满,decode 的 CTA 只能排队。

第二层是延迟隐藏。decode 要靠足够的常驻 warp 才能盖住显存延迟,带宽乘延迟就是需要多少字节在飞。prefill 把占用率压下去,decode 的在飞请求不够,带宽也喂不满,两头都亏。

再加一层 L2 的争用:prefill 在流式读权重、写 KV,decode 也在读,缓存被冲掉。

![三行时间线示意图。第一行只有 decode:五个绿色小块,每块标着 10,表示一步 10 毫秒。第二行只有 prefill:一根长长的蓝色条,标着一个长 prefill 50 毫秒。第三行混在一起:同一段时间里 prefill 的块一直占着 SM,下面只有两个 decode 小块,中间一段红色虚线箭头标着 decode 等了 41 毫秒](images/fig1_contend.png)

## 四、流量和形状

| | prefill | decode |
|---|---|---|
| 主要读 | 权重,每步一次;前缀 KV | 权重,每步一次;全部上下文的 KV |
| 主要写 | 新 token 的 KV,连续大块 | 每请求一个 token 的 KV,小块 |
| 形状 | GEMM 的 M 等于 chunk;attention 是块乘前缀 | GEMV 的 M 等于 batch;attention 是 batch 乘上下文 |
| 受限 | 算力,M 够大时 | 带宽,B 小或上下文长时 |
| 调度含义 | 想要大 M,别把 GEMM 切碎 | 想要大 B 和足够占用率 |

形状怎么影响调度,三个具体的。

**M 的大小。** prefill 的 chunk 是 2048,GEMM 是 2048 乘隐藏维,张量核满负荷;切到 128,M 只有 128,wave 都填不满。decode 的 B 从 1 涨到 128,读一次权重服务 128 行,单位 token 的权重流量降 128 倍,这就是小 batch 加 batch 几乎不花时间的原因。

**KV 的排布。** prefill 写 KV 是连续块,好写;decode 读 KV 按页表 gather,一块 16 个 token,地址不连续,有效带宽比理论低。上下文越长,这部分越重。

**attention 的形状。** prefill 是块乘前缀,越大越像 GEMM;decode 是 batch 乘上下文,上下文长到几万时,一个 query 要扫几万个 KV,flash-decoding 要把 KV 切段并行扫再合并,切几段本身就是调度参数。

## 五、边界不是一个 batch 数

把一步的算术强度写出来。prefill 和 decode 是同一个式子,只是 X 的含义不同:

$$\text{AI} = \frac{2NX}{N b_w + X k}$$

$N$ 是参数量,$b_w$ 是每个权重的字节数,$k$ 是每 token 的 KV 字节数。prefill 里 X 是 chunk 的 token 数;decode 里 X 是 batch,但字节项要乘上下文长度 $L$:

$$\text{AI}_{\text{decode}} = \frac{2 N B}{N b_w + B L k}$$

脊线是机器的算力除以带宽,$R = C/BW$。AI 低于脊线是带宽受限,高于脊线是算力受限。

令 AI 等于脊线,解出进入算力受限的 batch:

$$B^* = \frac{R N b_w}{2N - R L k}$$

分母很关键。$R L k \ge 2N$ 时无解,意思是这条上下文下,**无论 batch 多大都进不了算力受限**。

代你那张 C500 的数。27B,BF16,每 token KV 64 KB,脊线 124.8;显存 64 GB,权重占 54 GB,剩下 10 GB 放 KV。

| 上下文 | B* | 显存放得下的 B | 满了以后的 AI | 结论 |
|---|---|---|---|---|
| 512 | 135 | 298 | 251 | 能进算力受限 |
| 4K | 329 | 37 | 31 | 进不去 |
| 32K | 无解 | 4 | 3.5 | 永远带宽受限 |

H100 FP8 的脊线是 591,权重 27 GB,结论类似:512 上下文,B* 是 467,显存能放 1579 条,进得去;4K 以上分母就非正了,永远进不去。

![两张对数坐标图,横轴是 decode 的 batch,纵轴是算术强度。左图 C500 BF16,右图 H100 FP8。每张图三条曲线,分别是上下文 512、4K、32K,都从低处往上走然后饱和;红色虚线是脊线,左图 125,右图 591。曲线上有圆点标着显存放得下的最大 batch:左图 298、37、4,右图 1579、197、24。只有 512 那条的圆点在脊线之上](images/fig2_boundary.png)

这张图解释了一个常见的误判:以为"batch 加到 300 就能吃满算力"。上下文一长,B* 就跑到了显存容量之外,你根本到不了那里。

## 六、prefill 的边界是 chunk 大小

prefill 那边反过来。KV 写只占 $T k$,权重占 $N b_w$,所以

$$\text{AI}_{\text{prefill}} \approx \frac{2T}{b_w}$$

BF16 下就是 AI 约等于 T,FP8 下约等于 2T。C500 的脊线是 125,所以 chunk 只要大于 125 个 token,prefill 就是算力受限。128 的 chunk 刚好在脊线上,512 是 512,2048 是 2043。

这意味着 chunk 不能切太小。切到 64,M 只有 64,张量核吃不满,算力池被用成了带宽池,白瞎。

## 七、chunked prefill 怎么算

调度器每步做同一件事:

```
remaining = prompt_len + generated - computed
budget    = max_num_batched_tokens
先给 decode:每条 1 个 token
剩下的给 prefill: chunk = min(remaining, budget_left)
```

这一轮算 chunk 个 token,KV 追加进去,`computed` 加上 chunk;没算完的下一轮接着来。attention 只看已算的前缀加这个 chunk,因果掩码保证看不到未来。

一个容易误解的点:chunk 切小**不会**让总计算量变大很多,attention 的 query-KV 对总数还是 $T^2/2$ 量级。多出来的是发射次数和小 GEMM 的效率损失。所以 chunk 的代价不是重算,是切碎。

## 八、chunk 多大

三个约束一起定。

**TPOT 预算。** 一块的耗时约等于 chunk 乘每 token 的 prefill 时间,要让这一步不把 decode 顶爆:

$$\text{chunk} \le \frac{\text{TPOT}_{\text{SLO}} - t_{\text{decode}}}{t_{\text{prefill}}}$$

**GEMM 效率。** chunk 太小,M 小,张量核吃不满,一般低于 128 到 256 就开始掉效率。这是下限。

**KV 预算。** chunk 越大,这一步写的 KV 越多,显存峰值越高。这是硬约束。

代一组数。8192 token 的 prompt,每 token prefill 20 微秒,decode 一步 10 毫秒,SLO 15 毫秒:

- chunk 上限是 (15 − 10) / 0.02 = 250。
- 切 250,TTFT 是 494 毫秒;不切,TTFT 是 174 毫秒;切到 64,TTFT 1444 毫秒。
- TPOT 从 11.3 毫秒一路涨到 173.8 毫秒。

![一张对数坐标图,横轴是 chunk 大小,纵轴是毫秒。蓝线是 TTFT,从 chunk 64 的 1444 毫秒单调降到 chunk 8192 的 174 毫秒;橙线是 TPOT,从 11 毫秒涨到 174 毫秒;红虚线是 15 毫秒的 SLO。左边 chunk 小于 250 的区域加了浅蓝底,标着 TPOT 守得住的区间,并标出 chunk 250 时 TTFT 是 494 毫秒](images/fig3_chunk.png)

vLLM 的做法是给一个总预算,decode 先吃,剩下的给 prefill,再给长 prompt 加一个 `long_prefill_token_threshold` 上限,防止一个超长 prompt 把整步占满。本质是按 SLO 反推,不是拍一个固定值。

## 九、短序列和长序列,分开优化

阈值是经验值,换卡要重测。

| 长度 | 谁主导 | 优化什么 |
|---|---|---|
| prompt 小于 256,输出短 | 发射和分配开销 | CUDA Graph、PDL、megakernel;别开 chunked prefill;尽量合并 batch |
| prompt 256 到 2K | prefill 算力加 decode 权重带宽 | chunk 给足 1K 到 2K、前缀缓存、decode 加大 batch |
| prompt 2K 到 32K | attention 的平方项开始显眼 | FlashAttention、chunk 分段、PD 分离、KV 量化 |
| prompt 超过 32K | decode 的 KV 带宽 | MLA 或 GQA、KV 量化、前缀复用、稀疏或线性 attention、context parallel |
| 输出超过 1K | decode 步数多 | 投机解码、一次验证多个 token、decode 侧大 batch |

agentic 请求大多落在第一、二档:prompt 里系统提示占大头,新增只有几百 token。所以前缀缓存和按前缀路由的收益,通常比换 kernel 大一个数量级。

一条 32K 上下文的请求,KV 是 2.15 GB;25 条这样的请求,KV 就等于整个 BF16 权重。这也是长上下文要先算显存账的原因。

## 十、多卡:PD 分离和 EP

单卡上 prefill 和 decode 的干扰消不掉。多卡的第一件事就是把它们分开:prefill 一个池,decode 一个池,KV 通过 NVLink 或 RDMA 搬过去。这叫 PD 分离,DistServe 和 Mooncake 都是这个思路。

DeepSeek 线上 V3/R1 的配置可以当参照:

| 池子 | 路由专家 | MLA 与共享专家 | 部署单元 | 每 GPU |
|---|---|---|---|---|
| prefill | EP32 | DP32 | 4 节点 | 9 个路由专家加 1 个共享 |
| decode | EP144 | DP144 | 18 节点 | 2 个路由专家加 1 个共享 |

decode 的 EP 大得多,因为 decode 要很大的全局 batch 才能让每个专家有足够的行可算,而单卡放不下 256 个专家,只能摊到更多卡上。prefill 算力密集,每卡多放专家更划算。

平衡靠三样:池子配比按实测的 prefill 和 decode 吞吐算;KV 传输要跟计算重叠,DeepSeek 的 decode 把 attention 拆成五段流水,prefill 用双 batch 交错;专家会变热,要有 EPLB 把热专家搬走。

## 十一、CUDA Graph 和变长

固定输出长度,比如 1024 或 2048,又固定 batch,整张图能一次捕获、一直回放,这是最舒服的情况。

agentic 不是这样。prompt 长度每轮不同,decode 的 batch 每秒在变。vLLM 的做法是分段加桶:

- decode 按 batch 分桶,默认从 1、2、4 开始,8 到 256 每 8 一档,256 以上每 16 一档,上限 512,Blackwell 是 1024。
- 来了 37 条请求,补到 40 条跑 40 的图,多的 3 条是 padding,算完丢掉。
- attention 的序列长度是动态的,进不了图,所以图在 attention 前后切开,attention 走 eager,其余走图。默认模式叫 `FULL_AND_PIECEWISE`。
- prefill 一般不做整图捕获,形状太多,捕获成本比收益高。

判断标准很简单:形状固定就全图,形状会变就分桶加分段,别指望一张图吃所有形状。

## 十二、怎么验证你调对了

1. 扫 chunk,画 TTFT 和 TPOT 两条曲线,交点就是 SLO 能接受的位置。
2. 扫 decode batch,画每步时间:平的段是带宽受限,斜的段是算力受限,拐点就是 B*。
3. 用 NCU 看混合负载下 decode kernel 的 Memory Throughput 和 Compute 两个百分比,和纯 decode 时比,掉多少就是被 prefill 抢走多少。
4. 看时间线里 prefill kernel 的时长和 decode 的 gap,gap 突然变长的地方就是冲突点。
5. 看前缀命中率,低于预期先修缓存和路由,再谈 kernel。

## 十三、面试里会问的

**1. 为什么 prefill 和 decode 会抢同一批 SM?**

答:prefill 是 GEMM,张量核吃满,CTA 活得长,占着 SM、共享内存和寄存器;CTA 不可抢占,decode 的块只能排队。decode 又需要足够占用率来藏显存延迟,占用率被压下去,带宽也喂不满。

**2. 为什么 decode 的边界不是一个固定 batch?**

答:decode 的字节里 KV 要乘上下文长度。上下文越长,KV 占比越大,算术强度越低。公式解出来的 B* 在长上下文下会超过显存放得下的 batch,甚至无解,所以永远进不了算力受限。

**3. chunk 切小了有什么代价?**

答:总计算量几乎不变,但小 GEMM 的张量核利用率低,发射次数多。切到 128 以下,算术强度掉到脊线附近,prefill 从算力受限变成带宽受限。

**4. PD 分离解决什么,又带来什么成本?**

答:解决 prefill 和 decode 互相抢 SM 的问题,两边可以按各自的瓶颈配资源。成本是 KV 要跨池搬,搬的时间要藏进计算里,还要按实测吞吐配池子比例、做前缀感知的路由。

**5. CUDA Graph 怎么处理变长?**

答:分桶加 padding,decode 按 batch 桶捕获;attention 这类随序列长度变的算子切出图外,走 eager,其余部分捕获成图,也就是分段图。形状固定的场景才值得整图。

## 十四、哪些是实测,哪些是推算

实测和官方数字:vLLM V1 的默认预算 2048、chunked prefill 默认开、桶列表和上限;DeepSeek 的 EP32 与 EP144、每 GPU 的专家数;C500 的 BF16 GEMM 229.6 TFLOPS 和 1.84 TB/s。

推算有四个。算术强度、脊线、B*、显存放得下的 batch,都是公式算的。chunk 那张图里的 TTFT 和 TPOT 是按每 token 20 微秒、decode 一步 10 毫秒估的,是模型不是实测。

还有两个口径要说明。KV 每 token 64 KB 用的是 Qwen3.8-27B 的配置;显存 64 GB 里权重按 BF16 的 54 GB 算,实际部署还要留激活和碎片。

## 十五、总结

**1. agentic 负载是长前缀、短输出、多轮次、突发。**

**2. 动态 batching 是一个预算,decode 先吃,prefill 切块。**

**3. prefill 和 decode 抢的是 SM 槽位和延迟隐藏能力。**

**4. decode 的边界不是 batch 数,是 batch 乘上下文;上下文一长,永远带宽受限。**

**5. prefill 的边界是 chunk 大小,切到 128 以下就掉出算力区。**

**6. chunk 是拿 TPOT 换 TTFT 的旋钮,按 SLO 反推。**

**7. 单卡靠 chunk 和优先级,多卡靠 PD 分离和 EP。**

如果这个系列对你有用,点个赞或关注专栏,更新会持续。

---

*vLLM: V1 的 `SchedulerConfig` 与 `gpu_model_runner` (默认预算, chunked prefill, 桶列表, `FULL_AND_PIECEWISE`), 文档 docs.vllm.ai 的 Scheduler 一节。*

*DeepSeek: DeepSeek-V3/R1 推理系统概览, 2025 年 3 月 (prefill EP32/DP32, decode EP144/DP144, 双 batch 交错与五段流水, EPLB)。*

*调度: Orca, OSDI 2022 (continuous batching); Sarathi-Serve, OSDI 2024 (chunked prefill 与 stall-free batching); DistServe, OSDI 2024 (PD 分离); Mooncake, arXiv 2407.00079 (KVCache 为中心的分离架构)。*

*性能模型: Williams, Waterman, Patterson, Roofline: An Insightful Visual Performance Model for Multicore Architectures, CACM 52(4), 2009。*

*C500 的实测数取自本专栏《在沐曦 C500 上优化 Qwen3.8-27B》一篇。推算的过程在 `calc.py` 里, 结果在 `bench/calc_summary.json`, 原始数字在 `bench/sched.json`。文中数字截至 2026 年 12 月 2 日。*
