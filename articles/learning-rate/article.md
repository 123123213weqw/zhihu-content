---
title: 学习率:一步走多远。一个 1e-4 清零代码能力,放大 50 倍也没让一扇门学会看题
topics: []
status: published
url: https://zhuanlan.zhihu.com/p/2110855941553919652
id: 2110855941553919652
created: 2026-11-30
published: 2026-11-30
tags: [training, learning-rate, optimizer, llm, experiment]
---

gated-loops 仓库里记着一次事故。Qwen3-1.7B 在合成 Python 语料上微调 1000 步,学习率 1e-4,HumanEval 从 0.622 掉到 0.000:164 道题一道不过,全是稳定地错。

同一批运行里,训练损失降到了 0。

两件事一起发生,说明问题不在优化没做好,在走得太远。

这篇讲学习率对训练做了什么,为什么同一个数在一处是良药、在另一处是毒药,以及它管不到的东西。数据来自这个仓库的原始日志,和几篇论文。

## 一、它只改一个东西:步长

一次普通更新是这样:

$$\theta_{t+1} = \theta_t - \eta\, g_t$$

$g_t$ 是这一步的梯度,$\eta$ 是学习率。梯度决定方向,学习率决定这一步迈多远。

打个比方,梯度是罗盘,学习率是步幅。罗盘指对了,步子太大一样会跨过目标。

所以它不改"往哪走",但它能让你走不动、走过站,或者原地来回跳。

## 二、上限是 2/L

把损失在谷底附近近似成一个二次型,$\frac{1}{2}L\theta^2$,梯度是 $L\theta$,更新变成

$$\theta_{t+1} = (1 - \eta L)\,\theta_t$$

要收敛,必须 $|1 - \eta L| < 1$,也就是

$$0 < \eta < \frac{2}{L}$$

$L$ 是这一处的曲率,取所有方向里最陡的那个。所以学习率的上限不是拍出来的,由地形最陡的地方定。一个偏大的学习率,会先在最陡的方向上炸,别的方向还没事。

![一张折线图,同一个二次型 L 等于 1,四条轨迹。横轴是步数 0 到 8,纵轴是参数取值。0.5 倍学习率每步减半,慢慢收敛到谷底;1.0 倍一步就到谷底然后不动;1.5 倍在正负之间来回跳,幅度每次减半,也收敛;2.1 倍越过了 2 这条界线,正负交替,幅度每次乘 1.1,发散到 2 以上。图注给出推导:损失取二分之一的 Lθ²,更新是 θ ← (1 − ηL)θ,绝对值小于 1 收敛,等于 1 原地跳,大于 1 越跳越大](images/fig1_quadratic.png)

图里 2.1 倍那一条,就是"越过 2"的一侧。它每一步都在换方向,幅度还越来越大。

真实的网络比二次型复杂,但这条界线还在。Cohen 等 2021 年量到,训练时 Hessian 的最大特征值悬在 $2/\eta$ 的上方一点。原话是 "the maximum eigenvalue of the training loss Hessian hovers just above the numerical value 2/(step size)"。

他们把这个区域叫 edge of stability。在里面,损失短期内不单调,长期还在降。所以大学习率训练时曲线抖,不一定是坏了。

## 三、太小的代价,和一次误判

学习率太小,损失降得慢,同样的算力走不到好位置。平坦区里梯度本来就小,再乘一个小学习率,几乎不动。

但小也有好处:批里混进几个坏样本时,步子小不容易被带跑偏。所以它不是越小越差,是"太小则慢"。

麻烦在于,小学习率造成的停滞,和另一件事长得一模一样:训练步数不够。

仓库里为此撤回过三条结论,原因都是运行停得太早:

| 早先的结论 | 实际发生了什么 |
|---|---|
| 3-hop 学不会 | 学得会,要 12k 步以上 |
| 加了价格就把深度锁死 | 没有,加了价格的运行在 15k 步学会了 3-hop |
| 再多循环也教不会新的一跳 | 会,4-hop 在 24k 步学会了 |

每一跳的学会都是一个相变,发生在课程放行这一跳之后大约 1000 到 1500 步。在相变之前停掉,曲线看着就是"学不会"。

4-hop 更贵:要 6 次循环、24k 步。4 次循环只到 0.33。

所以判断"学习率太小"之前,先确认步数够。这两件事的症状一样,改法相反。

## 四、太大的代价

学习率太大的直接后果是发散:损失冲上去,或者变成 NaN。中间状态是震荡,在谷里来回横跳,平均值下不去。再轻一点是跨过最优,最后停在一个偏差的位置。

1e-4 那次是另一种:不发散,损失还很好看,但模型被推到了"记住这批数据"的方向。

训练损失到 0 也是病。窄语料上,这等于把通用能力换成了背诵。HumanEval 从 0.622 到 0.000,就是这个代价。

## 五、同一个数,换个优化器不是同一个意思

SGD 的步长是 $\eta |g|$,量纲跟着梯度走:梯度大就走得远。

Adam 和 Adafactor 每个参数除以自己的二阶矩估计,步长的量级就约等于 $\eta$,和梯度大小脱钩了。所以同一个 1e-4,在 SGD 里是很小的步子,在 Adam 系里对一个大模型微调是很大的步子。

仓库里正好有一组对照。SmolLM-135M 和 Qwen3-1.7B 都用 1e-4 配 Adafactor:135M 在 wikitext 上的微调正常,1.7B 在窄语料上 1000 步被毁。

所以"学习率 1e-4"这句话,不带上优化器、模型规模、批大小,是没有意义的。

## 六、它和批大小绑在一起

批大小翻倍,梯度的噪声降一半,可以走远一点。这条经验有正式的名字,线性缩放。Goyal 等 2017 年的原话是 "we adopt a hyper-parameter-free linear scaling rule for adjusting learning rates as a function of minibatch size"。

但它有上限。McCandlish 等 2018 年提出梯度噪声尺度,说它 "predicts the largest useful batch size",而且这个尺度 "increases as the loss decreases over a training run"。

也就是说,训练越往后,能有效利用的批越小。反过来读,就是学习率要跟着降。仓库里合成任务用的是 3e-4 余弦退火到 3e-5,一头一尾差 10 倍。

## 七、损失看不见能力

![一张折线图,Qwen3-1.7B 用 lr 1e-4 配 Adafactor 微调,横轴是步数 1000 到 8000,纵轴是验证损失 1.20 到 1.60。两条线几乎重合:不循环那条从 1.54 降到 1.23,中间块循环两次那条从 1.55 降到 1.27。整段曲线单调下降,没有异常](images/fig3_loss.png)

这是仓库里一次正常的微调,验证损失从 1.55 降到 1.27,一路平稳。

曲线看不出模型还剩下多少通用能力。同样是 1e-4,换到窄语料上跑 1000 步,损失也降,HumanEval 却从 0.622 掉到了 0.000。

仓库把这条写成了教训:训练中要复查通用能力,不能只在最后测一次。原文是 "re-check general ability during training, not only at the end"。

原因是两者的粒度不同。交叉熵是整块分布的平均拟合,一个能力掉了,平均损失只动一点点,或者被别的进步盖住。能力是局部的、脆的,要单独拿题去测。

## 八、学习率救不了不可辨识

这一节是仓库里最有意思的一组对照。

缩放门是这样:残留连接上加一个标量门,$h \leftarrow h + g \cdot \Delta$,其中 $g = \mathrm{sigmoid}(W\,\mathrm{LN}(h))$。

它学不动。原因不是梯度太小,是损失对它没有意见:把 $g$ 缩小、同时把块的输出放大,乘积不变,损失也不变。这叫规范自由,门和块的尺度可以互相抵消。

![两张折线图。左图是缩放门,横轴步数 0 到 6000,纵轴门的均值 0.09 到 0.135:1 倍学习率那条 6000 步从 0.119 到 0.121,几乎水平;50 倍学习率那条只跑了 800 步,从 0.122 到 0.126;50 倍再加 0.05 价格那条从 0.104 降到 0.098。右图是同一个门改成旋转,横轴步数 0 到 12000,纵轴角度除以 π:10 倍学习率下从 0.219 一路变化,最低 0.071,最后停在 0.147](images/fig2_gates.png)

数在图上。1 倍学习率,6000 步挪了 0.002。50 倍学习率,800 步挪了 0.0035,换算成每步是前者的 23.5 倍,绝对值还是 0.126,而且不随任务变。

但加一个价格就不一样了。同一个门,加 0.05 的惩罚(惩罚门的均值),800 步从 0.104 降到 0.098。门会动,说明梯度一直在,缺的是损失里的信号。

同一个门改成旋转,$\theta = \pi \cdot \mathrm{sigmoid}(W\,\mathrm{LN}(h))$,再把更新按这个角度转一下,它就学得动。因为 LN 去得掉尺度,去不掉旋转,块没法把这个角度吸收掉。

10 倍学习率,12k 步,角度从 0.219 走到 0.147,最低到 0.071,并且按任务和循环位置分开了。

一句话:学习率调的是步长,调不了"这个方向有没有坡"。参数化不可辨识,学习率再大也只是更快的随机游走。

## 九、怎么定

| 症状 | 可能的原因 | 先改什么 |
|---|---|---|
| 开头几百步就炸 | 学习率太大,或 warmup 不够 | 降一个量级,加 warmup |
| 长期平 | 学习率太小,或者还没到相变 | 先跑够步数,再往上试 |
| 上下抖 | 学习率大,批太小 | 降学习率,或加批 |
| 损失降,能力掉 | 语料窄,学习率大 | 降学习率,混数据,训练中跑探针 |
| 换模型后同样的数就崩 | 步长的含义变了 | 按新规模重扫 |

五条做法。

1. 先按量级扫,隔一个数量级试三个点,看曲线形状,不只看终点。
2. 开头 warmup,后段余弦退火。仓库里是 3e-4 到 3e-5。
3. 和批大小一起扫,不要把批固定死再单独找学习率。
4. 训练中跑能力探针,只靠损失会漏。
5. 记录时把学习率、批大小、优化器、精度、模型规模记在一起,换一样就重看。

## 十、业界怎么调

把公开的预训练配方摆在一起,峰值学习率从 6e-5 到 1e-2,差 167 倍。按优化器分组,就只剩两簇。

![一张散点图,横轴是参数量十亿取对数,纵轴是峰值学习率取对数。图里有两条横带:下面一条浅蓝,标着 Adam 和 AdamW,学习率从 6e-5 到 9e-4;上面一条浅橙,标着 Adafactor,学习率都在 1e-2。蓝色圆点:LLaMA 2 7B 和 OLMo 2 7B 都在 3e-4,两个点重合;OLMo 2 13B 是 9e-4;LLaMA 2 70B 是 1.5e-4;DeepSeek-V3 671B 是 2.2e-4;GPT-3 175B 最低,6e-5。橙色方点:T5-11B 和 PaLM 540B 都在 1e-2](images/fig4_industry.png)

| 模型 | 优化器 | 峰值学习率 | warmup | 衰减 | 批大小 |
|---|---|---|---|---|---|
| T5-11B | AdaFactor | 1e-2 | 1e4 步常数 | 1/sqrt(k) | 65,536 token |
| PaLM 540B | Adafactor | 1e-2 | 1e4 步常数 | 1/sqrt(k) | 1M 到 4M token |
| LLaMA 2 7B | AdamW | 3e-4 | 2000 步 | 余弦到 10% | 4M token |
| LLaMA 2 70B | AdamW | 1.5e-4 | 2000 步 | 余弦到 10% | 4M token |
| OLMo 2 7B | AdamW | 3e-4 | 2000 步 | 余弦到 10% | 4.19M token |
| OLMo 2 13B | AdamW | 9e-4 | 2000 步 | 余弦到 10% | 8.39M token |
| DeepSeek-V3 671B | AdamW | 2.2e-4 | 2k 步 | 常数到 10T token,再余弦到 2.2e-5 | 3072 到 15360 |

三行是共性。

warmup 都在 2000 到 1e4 步。后段都衰减,要么余弦到峰值的 10%,要么 1/sqrt(k)。梯度裁剪 1.0,这一条 LLaMA 2、PaLM、DeepSeek-V3、OLMo 2 都写了;β2 用 0.95 的是 LLaMA 2 和 DeepSeek-V3,PaLM 用 $1 - k^{-0.8}$。

有一处不统一,值得单独记。

LLaMA 2 从 7B 到 70B,学习率减半。OLMo 2 从 7B 到 13B,学习率乘 3。GPT-3 论文里那句 "larger models can typically use a larger batch size, but require a smaller learning rate" 是第一族的方向,OLMo 2 不按它走。

所以"大模型用小学习率"不是定律,是配方的一部分,和数据、批大小、训练多少 token 一起定。

那这些数怎么来的?公开的说法有三种。

一是从小模型迁移。μP 的摘要说 "many optimal HPs remain stable even as model size changes",在 13M 的模型上调好搬到 6.7B,只花 "only 7% of total pretraining cost"。

二是用缩放律预测。Qwen3 的技术报告说他们 "develop scaling laws for optimal hyper-parameters (e.g., learning rate scheduler, and batch size) predictions",然后给每个模型 "set the predicted optimal learning rate and batch size strategy"。

三是用噪声尺度定批。GPT-3 的原话是 "We measure the gradient noise scale during training and use it to guide our choice of batch size"。

还有一条是训练中改。PBT 让一组模型边训边变异,原话是 "PBT discovers a schedule of hyperparameter settings rather than following the generally sub-optimal strategy of trying to find a single fixed set"。

一句话:工业界不在全尺寸上扫网格。先把迁移关系或者缩放律做出来,再做少量验证。

## 十一、这些数是怎么探出来的

上一节的表是结果。过程有三种,公开的痕迹很不一样。

| 做法 | 谁公开过 | 探的是什么 | 主要代价 |
|---|---|---|---|
| 反应式 | OPT, BLOOM | 训练中盯损失,出事就降学习率、回滚 | 重启和人工 |
| 小模型迁移 | Cerebras-GPT (μP) | 40M 上扫一次,同值搬到 2.7B | 一次小扫 |
| 大网格加拟合 | Chinchilla | 400 多个 run,每个尺寸 4 个 token 预算 | 算力 |

反应式那条,OPT 的 logbook 是最好的 trace。

175B 的学习率 1.2e-4,125M 是 6.0e-4,配方大体沿用 GPT-3 那一套,不是扫出来的。真正花时间的是救:损失发散就降学习率、从更早的检查点重启,两个月里至少 35 次手动重启;梯度裁剪从 1.0 降到 0.3,稳定性才起来。

BLOOM 的记录类似。176B 用 6e-5,375M token 的 warmup,余弦计划铺了 410B token,实际只训了 366B,衰减根本没走完。104B 的早期 run 在 fp16 下出过不可逆的发散,换 bf16 才解决。全程只有一次 loss spike,自己恢复了。

小模型迁移那条,Cerebras-GPT 写得最清楚:先在 40M 的 μP 模型上调,再把同一套学习率用到 2.7B,所有规模共用一个值。

好处是方差小。μP 的损失偏离缩放律只有 0.04% 的标准差,标准参数化是 0.66%,差 16 倍。

大网格那条是 Chinchilla:400 多个模型,每个参数量下训 4 个,学习率在训练中降 10 倍,覆盖 16 倍范围的 token 预算。

他们的学习率也不是扫出来的:两个值,小模型 2e-4,大模型 1.25e-4。关键是让余弦周期对上 token 数,周期超出训练步数 25% 以上,效果明显变差。

三条路指向同一件事:没有人靠一次全尺寸网格。反应式靠监控和回滚,迁移靠代理规模,大网格靠把学习率和调度长度绑在一起,少一个自由维度。

这解释了上一节那个现象:OLMo 2 从 7B 到 13B 反而把学习率调大。配方是跟着数据、批和 token 数一起试出来的,不是从模型大小推出来的。

BLOOM 还留了一句提醒:6.7B 以上有相变,1.3B 上做的消融不敢假设能外推。代理规模的结论,到某个点会失效。

## 十二、面试里会问的

**1. 学习率的上限是 2/L。这条界线在真实训练里长什么样?**

答:二次型下更新是 θ ← (1 − ηL)θ,收敛要 |1 − ηL| < 1,所以 η < 2/L,而且 L 取最陡方向的曲率,偏大的 η 先在那个方向炸。

真实网络里这条线没消失,只是会移动。Cohen 等量到训练时 Hessian 的最大特征值悬在 2/η 上方一点,叫 edge of stability。所以在里面损失短期非单调、长期仍降,曲线抖不等于坏了;越过它才发散。

**2. 同一个 1e-4,在 135M 上正常,在 1.7B 上 1000 步就把 HumanEval 打成 0。差别在哪?**

答:两处。一是优化器:Adam 系的每参数步长量级约等于 η,与梯度大小脱钩,所以 1e-4 不是"很小的一步",而是大约 1e-4 的相对步长。二是规模与语料:模型越大、语料越窄,同样一步推得更远,而窄语料上的交叉熵只奖励记忆。

仓库里两边都是 1e-4 配 Adafactor,135M 正常,1.7B 被毁。所以学习率不是绝对值,它的含义依赖优化器、规模和批大小。

**3. 一个参数,学习率放大 50 倍还是不动;换成另一种写法,10 倍就学会了。这说明什么?**

答:说明问题不在步长,在这个参数化不可辨识。缩放门和块的输出可以互相抵消,损失对门没有坡;加大学习率只是让它更快地随机游走。

证据是同一组实验里的两件事:加上 0.05 的价格,那个门 800 步就从 0.104 动到 0.098,说明梯度一直在,缺的是损失里的信号;把它改成旋转,10 倍学习率下 12k 步从 0.219 走到 0.147,因为 LN 去得掉尺度、去不掉旋转。

所以调参的顺序是先问"这个方向有没有坡",再问"步子多大"。

**4. 训练损失一路降,能不能当作模型没坏的证据?**

答:不能。交叉熵是整块分布的平均拟合,一个局部能力掉了,平均损失可能只动一点,或者被别处的进步盖住。

仓库里 1e-4 那次,训练损失降到 0,HumanEval 从 0.622 到 0.000。可行的做法是固定一小套能力探针,每 N 步跑一次,和损失并排看;语料越窄越要这样。

**5. 有人在小模型上调好学习率,直接搬到 10 倍大的模型上,常常失效。为什么?有什么办法?**

答:失效是因为最优学习率随规模漂移。直接搬等于假设它不动,而这个假设只在特定参数化下成立。

公开的办法有三种:μP 改写参数化,让最优超参随宽度稳定,在 13M 上调好搬到 6.7B,成本只有那一轮预训练的 7%;用缩放律直接预测(Qwen3 的做法);或者先按优化器定簇,再在同族里扫两三个点验证。

前两种省的是扫描成本,第三种省的是推理成本。共同点是都不在全尺寸上扫网格。

## 十三、哪些是实测,哪些是推算

实测来自 gated-loops 仓库的原始 jsonl:门的取值序列,和 Qwen3-1.7B 两组微调的验证损失。抽取脚本是 `extract.py`,只搬运和取均值。

HumanEval 那组数来自仓库 README 的记录,评测脚本是 `eval_code.py`,164 道题;原始评测文件没有入库,所以这一条只有仓库的记录作凭据。

业界配方来自各自的技术报告,一条一条抄进 `bench/industry.json`,每条带出处。原文没写的格子留空,不补。

探索过程那一节,数也都是原文的:OPT 的 35 次手动重启、裁剪从 1.0 到 0.3、175B 与 125M 的学习率;BLOOM 的 6e-5、375M warmup、410B 计划对 366B 实际;Chinchilla 的 400 多个模型、每个尺寸 4 个 run、余弦周期超出 25% 变差;Cerebras-GPT 的 40M 到 2.7B、0.04% 对 0.66%。

论文的数:线性缩放和 warmup 取自 Goyal 等 2017,梯度噪声尺度和最大有用批取自 McCandlish 等 2018,2/η 那条取自 Cohen 等 2021。

推算的数有五个。二次型四条轨迹,是 θ ← (1 − ηL)θ 迭代出来的。164 题乘 0.622 得 102,是那组数隐含的通过题数。50 倍学习率每步挪的幅度是 1 倍时的 23.5 倍,是两个每步变化量相除。峰值学习率跨模型差 167 倍,是 1e-2 除以 6e-5。OLMo 2 那两行的批大小,是序列数乘 4096 换算的。

## 十四、总结

**1. 学习率只改步长。** 方向归梯度,距离归它。

**2. 上限由最陡的方向定。** 二次型下是 2/L,实际网络里 Hessian 悬在 2/η 上方一点;那时损失短期抖,长期还在降。

**3. 太小的停滞和"还没到相变"长得一样。** 仓库为此撤回过三条结论,判断之前先跑够步数。

**4. 同一个数换个优化器、换个规模就不是一个意思。** 1e-4 配 Adafactor,135M 正常,1.7B 1000 步清零。

**5. 损失看不见能力。** 训练中要单独跑探针。

**6. 学习率救不了不可辨识。** 没有坡的方向,再大的步子也只是随机游走。

**7. 业界不在全尺寸上扫网格。** 公开配方里学习率跨 167 倍,先按优化器分簇,再用迁移或缩放律定值。

**8. 参数是探出来的,不是扫出来的。** 反应式靠监控和回滚,迁移靠代理规模,大网格靠把学习率绑在调度长度上。

如果这个系列对你有用,点个赞或关注专栏,更新会持续。

---

*仓库: github.com/123123213weqw/gated-loops, 提交 cfdd45b。`loopgate.py` (门的实现与训练), `retrofit2.py` (预训练模型的中段循环微调), `gsm8k.py`, `eval_code.py` (HumanEval 评测), `figures.py`; `results/` 下的原始 jsonl。*

*论文: Goyal, Dollár, Girshick 等, Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour, arXiv 1706.02677; McCandlish, Kaplan, Amodei, An Empirical Model of Large-Batch Training, arXiv 1812.06162; Cohen, Kaur, Li, Kolter, Talwalkar, Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability, arXiv 2103.00065。*

*业界配方: Brown 等, Language Models are Few-Shot Learners, arXiv 2005.14165 (Table 2.1); Raffel 等, Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer, arXiv 1910.10683 (3.1.2); Chowdhery 等, PaLM: Scaling Language Modeling with Pathways, arXiv 2204.02311 (第 5 节); Touvron 等, Llama 2: Open Foundation and Fine-Tuned Chat Models, arXiv 2307.09288 (2.2 和 Table 1); DeepSeek-AI, DeepSeek-V3 Technical Report, arXiv 2412.19437 (4.2); OLMo 2 团队, 2 OLMo 2 Furious, arXiv 2501.00656 (2.3 和 Table 4); Qwen 团队, Qwen3 Technical Report, arXiv 2505.09388。*

*方法: Yang 等, Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer, arXiv 2203.03466; Jaderberg 等, Population Based Training of Neural Networks, arXiv 1711.09846。*

*探索过程: Zhang 等, OPT: Open Pre-trained Transformer Language Models, arXiv 2205.01068 (2.5 节与 logbook); BigScience Workshop, BLOOM: A 176B-Parameter Open-Access Multilingual Language Model, arXiv 2211.05100 (3.4.5 和 3.5 节); Hoffmann 等, Training Compute-Optimal Large Language Models, arXiv 2203.15556 (3.1 节); Dey 等, Cerebras-GPT: Open Compute-Optimal Language Models Trained on the Cerebras Wafer-Scale Cluster, arXiv 2304.03208。*

*推算的过程在 `calc.py` 里, 结果在 `bench/calc_summary.json`; 原始序列由 `extract.py` 抽到 `bench/raw.json`, 业界配方在 `bench/industry.json`。文中数字截至 2026 年 11 月 30 日。*
