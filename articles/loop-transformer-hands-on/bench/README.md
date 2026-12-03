# Gated Loops

Does looping a transformer's own layers buy anything that more parameters cannot?
This repository is a small-scale study, mostly negative, with two clear
positives: a mechanism result on a synthetic task, and a looped model trained
from scratch that beats the dense model with its parameters.

Everything below is backed by a figure or by raw jsonl in `results/`.

## The short version

**Looping buys serial depth, and it saves parameters, not compute.** On a task
whose depth requirement is explicit (pointer chasing with `h` hops), a 4-layer
stack looped `L` times solves it exactly when `L >= h`. But unlooped stacks of
distinct layers solve the same task just as well at 24k steps (16 distinct
layers: 0.997 on 4 hops, the loop: 1.000). What the loop saves is parameters
(3.2M against 12.7M-19M) at equal or higher compute.

**On language modelling it does not pay.** Fine-tuning a pretrained LM with a
looped middle block, at matched FLOPs, is worse than fine-tuning the same model
without the loop, on three models (135M, 1.7B SmolLM2, 1.7B Qwen3), two corpora
(wikitext, TinyStories); with three seeds on SmolLM2-1.7B the deficit is
0.036 +- 0.002 nats and the paired-bootstrap CI excludes zero in every seed.
With the block in the middle the two tie at equal tokens, on schedules that
were not matched (section 7); with four 4-layer windows and the dense model
trained on the loop's own schedule, every window is behind at equal tokens
(section 13). Weight sharing itself costs
nothing detectable: shared against unshared is -0.0025 +- 0.0027.

**On math and code the extra pass does not help.** Qwen3-1.7B on GSM8K with
thinking, all 1319 test problems: fine-tuning on its own traces takes the model
from 0.867 to 0.881, and with a 4-layer block run twice anywhere in the stack it
stays at 0.870-0.883, every paired interval containing zero. On 500 held-out
traces every loop is 0.013-0.025 nats behind the dense arm, the block at the
back least. On HumanEval and MBPP the loop arms are 0.01-0.06 below the dense
arm, and the fine-tuning they share costs 0.125 on HumanEval (section 12). The
3072-token cap behind every earlier GSM8K number in this repository was costing
9 points (section 14).

**Trained the pretraining way, on broad data, the loop is used a little, and
what it buys is its schedule, not the loop.**
Qwen3-1.7B continued for 50M tokens on web text with a fifth maths, the second
pass behind a gate that starts at zero: in every run the gate opens to about
0.015 of the second pass and stays there. With AdamW at lr 1e-5 the loop is
0.0033 nats ahead of the control at equal FLOPs on three seeds (+- 0.0005);
with Adafactor it is 0.0030 behind on two. The lead is the loop's 12% shorter
schedule: a dense model trained on that schedule matches the loop to 0.0002,
and across four rates the loop is level at the dense model's best rate and
behind below it under AdamW, behind at every rate under Adafactor. Removing
the second pass from a trained loop costs 0.0002 nats. Without the gate and
with the dense model's own schedule, a block at the front run twice at full
strength is 0.023 behind the dense model on two seeds, with a third more
compute. The optimizer moves
the control by 0.045, fifteen times the loop effect, and the best loop is
behind the best control. A gate
computed from the input grows four times as large and buys nothing over the
constant one. The pretraining itself cost a fifth of HumanEval and the whole
chat format, the same in every arm (section 16).

**A loop at the front is the best loop, and still behind the dense model.**
Every earlier run repeated a middle band of layers. With a 4-layer block at the
front (2:6) the loop looked 0.007 nats better than the dense model when both
see the same tokens, in all three seeds. That compared the loop, on a cosine
12% shorter, with the dense model at a different point of its own. Trained on
the loop's schedule, the dense model beats every window: the front one by
0.002 +- 0.001 at the last step, the others by 0.005-0.020. Among the loops,
place matters: holding the width fixed, the front beats the middle by 0.003
and the back by 0.007. A second front window (5:9), which costs nearly the
same as 2:6 to duplicate before training, ends up 0.018 worse than it: where a
loop hurts least is only roughly predicted by how it starts (section 13).

**Trained from scratch on maths, a looped model beats the dense model with its
parameters.** Every run above started from a dense checkpoint. From random
weights, on 393M tokens of maths word problems, 12 layers run twice against
12 layers once, 70.8M parameters each, three seeds: -0.0148 +- 0.0017 nats on
held-out solutions and +5.9 +- 0.2 points of held-out accuracy, at twice the
compute. Against 24 distinct layers, the same passes with twice the
parameters, it is 0.0071 +- 0.0010 nats behind. It recovers two thirds of
what doubling the layers buys. Leaving the first two and the last two layers
unshared is better still: four passes fewer, 0.0032 +- 0.0015 nats ahead of
the whole stack twice, and 0.0038 +- 0.0005 nats behind dense-24, which has
twice the parameters; with a third pass through that block, 0.0057 +- 0.0007
nats ahead of dense-24 on two seeds (section 17). On 9,205 perturbed copies of
the GSM8K test problems: loop 0.147 and mid-12 0.160 against dense-12's 0.135
and dense-24's 0.155. On 5,000 GSM-Symbolic problems the equal-parameter gain
is 3-5 points on two seeds, and against dense-24 the loops are level.

**Is the loop used at all?** Yes, but differently in the two settings. On the
synthetic task each pass of the shared block performs exactly one step of the
chase. In the fine-tuned LM the second pass is worth 0.016 nats and its update
is about 40% of the first pass's: a damped refinement the network is
calibrated to apply exactly twice, not an open-ended iteration (sections 2 and
13).

## Second pass: what changed when the holes were closed

A first audit of this repository found that most numbers rested on one seed,
none had an error bar, several tasks could not have shown an effect, and one
generation cap had invalidated a whole section. Everything below was re-run.

| hole | how it was closed | result |
|---|---|---|
| GSM8K "at the floor" (0.145) | same model, a 3072-token budget, then 8192 and all 1319 problems | **0.778** at 3072, **0.867** at 8192; the floor was the cap, both times |
| no error bars, one seed | 3 seeds, per-block losses, paired bootstrap | every retrofit comparison below has a CI |
| sharing "costs 0.018" | shared vs unshared, 3 seeds | -0.0025 +- 0.0027, sign not consistent: no cost |
| best checkpoint vs final | warmup + cosine | final is the best checkpoint in all 6 runs |
| "width cannot replace depth" | unlooped 16- and 24-layer stacks, 3 seeds, 24k steps | both match the loop; the loop saves parameters |
| is one extra pass too few? | 4 passes, 3 seeds | much worse: -0.249 +- 0.036 at equal FLOPs |
| HumanEval harness unvalidated | canonical solutions through the same sandbox | 164/164; the MBPP half of `eval_code.py` appended no tests and is replaced by `code_bench.py` |
| inference cost never measured | decode benchmark | linear in passes: 32 vs 24 passes is 0.77x |
| which layers get repeated was never varied | four 4-layer windows (2:6, 5:9, 9:13, 17:21), 3 seeds each, equal width; run twice, the second time with the training pool cleaned and 512 blocks scored | front beats middle by 0.003 and back by 0.007 at equal FLOPs; the earlier 0.027 was mostly window width |
| a loop arm ahead of the dense arm at equal tokens (section 13, second version) | the dense arm trained on the loop's own 3086-step schedule, 3 seeds (`results/retrofit11`) | behind in every window: front +0.0019 +- 0.0012 at the last step, the others +0.005 to +0.020 |
| every language run added a pass to a dense checkpoint; none trained a looped model from scratch against a dense one with as many parameters | five stacks from random weights on maths word problems, 3 seeds (`results/math_scratch`) | 12 layers twice against 12 once: **-0.0148 +- 0.0017** nats on held-out solutions and +0.059 +- 0.002 of held-out accuracy, at twice the compute; against 24 layers, +0.0071 +- 0.0010. With the first two and last two layers unshared, -0.0180 and +0.0038 |
| thinking regime never tested properly | self-distillation on own traces, four windows, 2 seeds, 500 held-out traces scored one by one, all 1319 test problems at three caps | no window differs from dense: 0.870-0.883 against 0.881; every loop 0.013-0.025 nats behind on held-out traces |
| code experiments void | the model's own passing solutions to 427 MBPP problems; harness checked against the reference solutions | fine-tuning costs 0.125 on HumanEval; the loops are a further 0.01-0.06 below dense |
| is the loop doing anything at all? | pass-by-pass probes | synthetic: one hop per pass; LM: second pass worth 0.016 nats, 40% of the first pass's update |
| does the scored text overlap the training file? | replay each run's sampler; rerun the five arms with the training pool cleaned | 30% of the validation stories are in the training file, but a run had drawn only 1.8-2.3% of the scored tokens; rerun with the pool cleaned, every contrast on the same blocks is within 0.005 of the earlier one |
| every absolute score describes the easiest 65k tokens of the validation file | score 512 blocks instead of 128, cleaned pool, 3 seeds | dense final loss 0.88 on the first 128 blocks and 1.29 on the next 384; the contrasts are within 0.002 of those on the first 128 at equal tokens |

Three things did not survive and are retracted below: the GSM8K section, the
sharing-cost decomposition and the front loop's lead over the dense model. One
thing did not change: at equal FLOPs the loop loses on next-token prediction,
by about the same margin as before. And one thing was never tried until
section 17, training a looped model from scratch against a dense model with as
many parameters, where the loop wins.

## 1. Looping buys depth; what it saves is parameters

![depth vs params](figures/fig1_depth_vs_params.png)

Pointer chasing, 4 shared layers, curriculum over hops, 24k steps. 3-hop
accuracy is at chance for `L=1`, `L=2`, and reaches 1.0 at `L=3` — identically
for 3.2M, 7.2M and 12.7M parameter models. Scaling width 4x does not move the
loop count at which the task becomes learnable. At 24k steps the same holds for
4 hops: 1.0 requires `L=6`, and `L=4` only reaches 0.33.

Two things had to be discovered the hard way:

- **Each new hop arrives as a phase change**, roughly 1000-1500 steps after the
  curriculum admits it. Runs stopped before the transition look like failures.
- **Deep supervision at every exit hurts** when early exits are unsolvable
  (`h=3` cannot be done in one pass). Supervision on the final exit only.

**Second pass (3 seeds, 24k steps, each model at its own trained depth).**

| run | params | 1-3 hops | 4 hops | 5-8 hops |
|---|---|---|---|---|
| 4 layers looped 6x (L=6) | 3.2M | 1.000 | 1.000 | chance |
| 24 distinct layers (L=1), equal compute | 19.0M | 1.000 | 0.986 | chance |
| 16 distinct layers (L=1), two thirds of the compute | 12.7M | 1.000 | 0.997 | chance |

So unlooped depth solves the task as well as looped depth, and it does not
need one layer per hop. The loop's advantage is parameters, not compute. The
earlier claim that width cannot replace depth rested on 12k-step single-seed
runs and is not established at this budget. The looped model is also tied to
its trained depth (mean of 3 seeds at L=4: 0.396 on 4 hops, L=2: 0.667 on
2 hops), which the unlooped stacks are not subject to.

## 2. Extra loops never teach a new hop

![extra loops](figures/fig2_extra_loops.png)

A model trained on <=2 hops holds accuracy out to `L=32` and never learns 3 or 4
hops at any loop count. The shared block learns to become near-identity once the
answer is settled; it does not learn to iterate further on its own.

**Correction from a pass-by-pass probe.** The explanation just given, that the
block becomes near-identity once the answer is settled, is wrong about the
mechanism. A linear probe on the state after each pass of the 4-layer block
(`probe_loop.py`), on problems that need 4 hops, reads off the node reached
after k hops at pass k+1 and not before:

| readable after pass | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| start node | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| after 1 hop | 0.17 | **1.00** | 1.00 | 1.00 | 1.00 |
| after 2 hops | 0.17 | 0.17 | **1.00** | 1.00 | 1.00 |
| after 3 hops | 0.17 | 0.20 | 0.20 | **0.99** | 1.00 |
| after 4 hops | 0.17 | 0.19 | 0.25 | 0.25 | **1.00** |

Each pass of the same block performs exactly one step of the chase. Passes
beyond what a problem needs still move the state by 10-16% per pass; they are
not identity, they merely stop changing the answer. The unlooped 24-layer model
reaches the same four nodes after 12, 16, 16 and 20 layers: it solves the task
with an uneven, one-off allocation of layers. Weight sharing is what produces
the reusable step. (One unexplained detail: on problems that need exactly 3
hops the final answer only becomes readable at pass 5, one pass late.)

## 3. A multiplicative residual gate is unidentifiable

![scale gate frozen](figures/fig3_scale_gate_frozen.png)

`h <- h + g * delta` with `g = sigmoid(W LN(h))` never moves from its initial
value: 0.119 in a 2.6M model over 6000 steps, 0.500 in a 135M pretrained LM over
2400 steps. The reason is a gauge freedom — shrinking `g` while scaling the block
output leaves the loss unchanged. Raising the gate's learning rate 50x moves it
to 0.126 and still does not make it task-dependent.

## 4. The same gate as a rotation is learnable

![rotation gate](figures/fig4_rot_gate_learns.png)

`theta = pi * sigmoid(W LN(h))` applied as a rotation of the update does learn:
LayerNorm removes scale but not rotation, so the block cannot absorb it. The
angle separates tasks and loop indices.

## 5. A priced gate can remove the loop entirely, without losing accuracy

![skip saves compute](figures/fig5_skip_saves_compute.png)

Make the angle decide whether a token runs the extra pass (straight-through hard
mask) and penalise the executed fraction: execution drops to zero while accuracy
stays at 1.0. The reason is that this run was trained on <=2 hops, and under
pressure the model folds 2 hops into a single pass.

## 6. A price applied from step 0 locks the depth shut

![price locks depth](figures/fig7_price_locks_depth.png)

With 4 loops always available and hops 1-3 mixed, no price keeps the gate open
through the 3-hop phase and 3-hop reaches 1.0. With a price the gate closes
within the first 2k steps, before the curriculum reaches 3-hop, and 3-hop never
exceeds 0.18. The gate also never separates by difficulty: it executes 0.95 of
extra loops for both 1-hop and 2-hop inputs, and closes at the same rate for
both.

## 7. Retrofitting a pretrained LM at matched FLOPs does not help

![retrofit](figures/fig6_retrofit.png)

Middle block looped twice, continued training, equal FLOPs for every pair
(looped runs take 33-36% more compute per step, so the baselines get
proportionally more steps).

| model | corpus | baseline | looped | gate |
|---|---|---|---|---|
| SmolLM-135M | wikitext-103 | **2.311** | 2.338 | 2.339 |
| SmolLM2-1.7B (2 seeds) | TinyStories 10x | **0.9461** | 0.9799 | 0.9784 |
| Qwen3-1.7B (2 seeds) | TinyStories 10x | **1.0250** | 1.0549 | 1.0577 |

Validation loss, lower is better, at matched training FLOPs; means over two
seeds. The seed-to-seed spread is at most 0.003 on SmolLM2 and at most 0.015 on
Qwen3, and the loop's deficit is 0.034 and 0.030. That is larger than the seed
noise, but it rests on two seeds per cell, and no confidence interval was
computed on the validation loss itself.

An earlier version of this repository reported that the loop lost because the
corpus was too small to avoid memorisation. That hypothesis was tested by
enlarging the pool 10x (20k -> 200k blocks, repetition 1.2 -> 0.12 passes): both
variants improved, the gap did not close.

**Second pass** (`results/retrofit8`): SmolLM2-1.7B on TinyStories, three
seeds per arm, warmup + cosine, 128 validation blocks scored per block so the
two arms of a comparison can be differenced block by block. Loss of the first
named arm minus the second; negative means the first is better. Mean +- sd
over seeds.

| comparison | equal tokens (step 2000) | equal FLOPs (final) |
|---|---|---|
| dense - loop x2 (layers 9:17) | +0.0003 +- 0.0012 | -0.0364 +- 0.0019 |
| dense - loop x4 (layers 7:13) | -0.1885 +- 0.0413 | -0.2493 +- 0.0357 |
| dense - unshared x2 | +0.0020 +- 0.0036 | -0.0339 +- 0.0039 |
| unshared x2 - shared x2 | -0.0017 +- 0.0025 | -0.0025 +- 0.0027 |

Three readings. At equal tokens the loop x2 arm ties the dense arm, so the
extra pass adds nothing that more data would not. Both arms were read at step
2000 on cosines of different length, 3086 steps against 3600, the defect that
section 13 closes for the 4-layer windows; there the tie became a deficit of
0.002-0.020 once the dense arm was trained on the loop's schedule, and this
8-layer block was not rerun that way. At equal FLOPs it loses by
0.036, which is the price of having seen 25% fewer tokens. And looping harder
is worse, not better: four passes over a six-layer block is 0.19 nats behind
even before the FLOPs accounting.

## 8. Pretrained baselines, measured the same way

Bits-per-byte on the same TinyStories text (per-token loss is not comparable
across tokenizers), plus multiple-choice accuracy and single-sequence decode
throughput on one L40.

| model | params | passes | BPB | ARC-Easy | HellaSwag | WinoGrande | tok/s |
|---|---|---|---|---|---|---|---|
| SmolLM2-1.7B | 1.71B | 24 | 0.578 | 0.680 | 0.445 | 0.585 | 13.4k |
| Qwen3-1.7B | 1.72B | 28 | 0.770 | 0.535 | 0.350 | 0.550 | 17.9k |
| SmolLM3-3B | 3.08B | 36 | 0.566 | 0.610 | 0.465 | 0.630 | 9.8k |

Two observations that shaped the study:

- **A stronger model is not stronger here.** Qwen3-1.7B is far worse than
  SmolLM2-1.7B on this corpus; its training is aimed at reasoning and code, not
  simple narrative.
- **More parameters buy very little on this corpus**: 3B gains 0.012 BPB over
  1.7B for 1.5x the per-token compute and 1.8x the memory.

## 9. GSM8K: the thinking-model test

> **Retracted on re-verification.** Everything in this section was measured with a
> 384-token generation cap. This model's own thinking traces average about 2000
> tokens, so the cap cut nearly every trace off before the answer. Given a
> 3072-token budget, the same zero-shot model scores **0.760** on GSM8K (100
> problems, mean 2006 tokens), not 0.145. The fine-tuned models below were trained
> on GSM8K's short hand-written solutions and score 0.15-0.16: the fine-tuning took
> the model from 0.76 to 0.16. Nothing here supports a claim about looping. The
> original text is kept for the record.

Qwen3-1.7B has a thinking mode, so this is the regime the loop was designed for:
a task where a chain of reasoning has to happen before the answer. Fine-tuned on
GSM8K train, scored on 200 test problems by exact final number, at matched FLOPs
(dense 1000 steps x 28 passes, looped/gated 737 steps x 38 passes).

| run | accuracy | tokens generated |
|---|---|---|
| pretrained, no fine-tuning | 0.145 | **384 (never stops)** |
| dense fine-tune | **0.156** | **131** |
| middle block looped | 0.150 | 135 |
| looped + GLM-style gate | 0.120 | 153 |

Three things to read here.

**Fine-tuning mostly teaches the model to stop.** Zero-shot it writes until the
384-token cap; after fine-tuning it answers in 131 tokens at the same accuracy.
That is where the "shorter traces" effect lives, and it comes from supervision,
not from looping.

**The loop does not shorten traces.** 135 tokens against 131, and the gated
variant is worse on both axes (0.120, 153 tokens). GLM-5.4's claim is that the
loop replaces part of the chain of thought; here it does not.

**Elastic depth fails.** The same looped checkpoint, scored at other depths:
`L=1` gives 0.16 but never terminates (384 tokens), `L=3` collapses to 0.03. A
looped model works at its trained depth and nowhere else, which matches the
depth-specialisation seen in finding 7.

Caveats, because they matter for how much this can carry: 200 problems at 15%
accuracy has a standard error of 2.5 points, so the 0.006 gap between dense and
looped is noise and the 0.036 drop for the gate is barely one standard error.
The real content is the token counts and the depth-specialisation, not the
accuracy deltas. And GSM8K turned out not to be a floor for this model: with
an 8192-token budget the base model solves 0.867 of the test set (section 14),
so there is little room left on it in which a loop could show a gain. Nothing
here rules out a loop paying on harder problems, or at 30B.

## 10. Duplicating a layer is cheap at the front, destructive at the end

Before training, run every layer twice and measure the loss change on Qwen3-1.7B
(baseline 2.075):

| what is duplicated | best case | worst case |
|---|---|---|
| one layer | layer 1: -0.041 | layer 27: +9.06 |
| a 4-layer window | 2-5: -0.073 | 24-27: +2.33 |

Nothing helps by more than 0.073, which is 3.5% of the baseline. The model has
no segment whose computation is "unfinished". Note that the best window is 2-5,
not the semantically rich 23-26, and that duplicating the last layers destroys
the output distribution. Section 15 repeats this scan with per-block CIs on
three models: a repeat is cheap in the front and the middle — on Qwen3, 2:6
even helps by 0.07 nats before any training — and expensive only at the last
positions, where on SmolLM2 layer 22 duplicated in place costs 17 nats.

## 11. Weight sharing costs nothing detectable

**The first version of this section reported a sharing cost of 0.018 and split
the loop's deficit evenly between sharing and the extra pass. That does not
replicate.** The first number came from one seed at 135M with 64 evaluation
blocks, where a difference of 0.018 is about two standard errors.

With three seeds on SmolLM2-1.7B and a paired bootstrap:

| | loss |
|---|---|
| shared block, two passes | 0.9190 +- 0.0010 |
| deep-copied block per pass (about 15% more parameters, same compute) | 0.9165 +- 0.0031 |
| unshared - shared, per seed | +0.0004, -0.0050, -0.0029 |

The sign is not consistent across seeds and the mean (-0.0025 +- 0.0027) is
indistinguishable from zero. If anything the shared block is marginally better,
with fewer parameters. So the whole deficit of the loop in finding 7 is the
extra pass not paying for itself, and none of it is the sharing constraint.

## 12. On code: fine-tuning on the model's own solutions costs more than the loop adds

**The first version of this section is void.** It fine-tuned Qwen3-1.7B on a
synthetic corpus of four function templates, which took HumanEval from 0.622 to
0.000 in both arms; the raw logs were lost. It also relied on `eval_code.py`
for MBPP, which appends no tests at all: `test_list` is already a list in the
parquet, its `literal_eval` fails, and any program that ran counted as a pass.

The experiment was rebuilt the way the math one was done. The base model, in
code-only mode, sampled 32 solutions to each of 427 MBPP training problems
(the full train and validation splits, minus the 37 whose reference solution
does not pass its own tests). 7700 of the 13,664 samples passed the tests and
849 distinct ones were kept, at most four per problem. `code_bench.py`
assembles HumanEval and MBPP programs and runs them in a subprocess sandbox; it
was checked against the reference solutions first (164 of 164 on HumanEval, 247
of 257 on the MBPP test set, which is why 247 problems are scored, and 427 of
464 on the training splits). Pass@1, greedy, with vLLM.

| model | HumanEval (164) | MBPP (247) |
|---|---|---|
| no fine-tuning | **0.634** | 0.595 |
| dense, 400 steps, 2 seeds | 0.509 | 0.615 |
| loop x2 on 2:6, equal FLOPs / equal steps | 0.467 / 0.476 | 0.595 / 0.587 |
| loop x2 on 5:9, equal FLOPs / equal steps | 0.460 / 0.457 | 0.561 / 0.561 |
| loop x2 on 9:13, equal FLOPs / equal steps | 0.451 / 0.463 | 0.589 / 0.595 |
| loop x2 on 17:21, equal FLOPs / equal steps | 0.500 / 0.494 | 0.567 / 0.587 |

Mean of two seeds; equal FLOPs is the loop at step 350 against the dense arm at
400. Paired over problems:

- **Fine-tuning itself costs 0.125 on HumanEval**, -0.146 [-0.220, -0.073] and
  -0.104 [-0.171, -0.037] in the two seeds, and gains 0.02 on MBPP with both
  intervals containing zero. The fine-tuned models answer in half the tokens (78
  against 161 on HumanEval): 400 steps over 680 short traces, about nine
  epochs, narrows them to the MBPP format.
- **The loops are 0.01-0.06 below the dense arm** on both benchmarks, at both
  reading points. With 164 and 247 problems one seed's interval is about +-0.06
  wide and most contain zero. Two come close: the loop on 17:21 is 0.049 below
  the dense arm on MBPP at equal FLOPs with both seeds' intervals excluding zero
  ([-0.093, -0.008] and [-0.089, -0.008]), and the loop on 5:9 is 0.052 below
  it on HumanEval at equal steps, both intervals just containing zero.
- **The ordering among windows is not the same on the two benchmarks**: 17:21
  is the best loop on HumanEval and the worst on MBPP. Nothing here ranks
  windows.

The loss on held-out traces (whole problems held out, 169 traces) agrees in
sign: every loop is 0.016-0.030 behind the dense arm, with intervals of about
+-0.009. But that loss rises for the dense arm too, from 0.047 before training
to 0.160 after. It measures agreement with the model's own earlier outputs,
which the fine-tuning moves away from, so it is not a measure of code quality
here; HumanEval is.

So this section cannot say whether a loop would help on code. Both arms were
narrowed by the fine-tuning, less than in the first version but by 12 points on
the harder benchmark. What it can say is that the loop never made that better:
in every placement and at both budgets it is below the dense arm.

**Thinking mode is worse than code-only on these benchmarks.** The base model
with thinking enabled, greedy, decoded once to 8192 tokens and scored at each
cap:

| cap | HumanEval | cut off | MBPP | cut off |
|---|---|---|---|---|
| 2048 | 0.268 | 113 | 0.348 | 121 |
| 3072 | 0.372 | 72 | 0.352 | 93 |
| 6144 | 0.445 | 36 | 0.389 | 57 |
| 8192 | 0.457 | 27 | 0.397 | 45 |

A larger budget helps and is not enough: code-only mode gives 0.634 and 0.595
in a third of the tokens. The code experiments were therefore run in code-only
mode.

## 13. A loop at the front is the best loop, and behind the dense model at equal tokens once the schedules match; where to put it is only roughly predicted by the untrained cost

Every retrofit run above repeated a middle band of layers, chosen by proportion.
**The first version of this section compared a 4-layer loop at the front (2:6)
with an 8-layer loop in the middle (9:17) and read the 0.027 between them as
position. That was confounded: the wider loop pays twice the extra compute, so
at equal FLOPs it sees 25% fewer tokens.** The table below holds the width
fixed. Four different 4-layer windows, each run twice, each with three seeds on
SmolLM2-1.7B / TinyStories, at equal FLOPs to the dense arm (3086 steps of 28
passes against 3600 of 24), and at equal tokens at step 2000. **The second
version read that step as a win for three of the four windows. It was not: the
loop arms were on a cosine 12% shorter than the dense arm's, so at step 2000
they ran at 0.36 of their peak rate and the dense arm at 0.49. The dense arm
was then trained on the loop's own schedule, 3086 steps and nothing else
changed, on three seeds (`scripts/run50.sh`, `results/retrofit11`). Against
that arm every window is behind, and the two columns headed "on the loop's
schedule" are the ones to read for equal tokens.**

Two things about the scoring were wrong the first time and are put right in the
numbers below (`results/retrofit10`). The runs had scored only the first 128
validation blocks, which are the easiest part of the file, and the training
pool held near-duplicates of some of what was scored. The table scores 512
blocks (262k tokens) and trains on a pool in which the 3,030 blocks sharing a
32-token window with the scored text are replaced by their nearest clean
neighbours: 1.5% of the pool, and the sampler's index sequence is unchanged.
Paired bootstrap over validation blocks, mean +- sd over seeds, loss of the
first named minus the second, so positive means the loop is worse.

| loop x2 on | to duplicate, untrained | loop - dense at step 2000, dense on its 3600-step cosine | loop - dense on the loop's schedule, step 2000 | same, last step | loop - dense, equal FLOPs |
|---|---|---|---|---|---|
| 2:6 | +0.071 | -0.0072 +- 0.0004 | +0.0038 +- 0.0024 | **+0.0019 +- 0.0012** | +0.0079 +- 0.0006 |
| 5:9 | +0.082 | +0.0064 +- 0.0042 | +0.0174 +- 0.0021 | +0.0195 +- 0.0030 | +0.0255 +- 0.0028 |
| 9:13 | +0.071 | -0.0048 +- 0.0002 | +0.0062 +- 0.0021 | +0.0047 +- 0.0012 | +0.0108 +- 0.0006 |
| 17:21 | +0.251 | -0.0011 +- 0.0009 | +0.0099 +- 0.0030 | +0.0091 +- 0.0013 | +0.0152 +- 0.0011 |

Final losses: dense on the loop's schedule 1.1975, 1.1939, 1.1957 on the three
seeds; 2:6 1.1982, 1.1969, 1.1978; 9:13 1.2009, 1.1996, 1.2008; 17:21 1.2052,
1.2035, 1.2058; 5:9 1.2144, 1.2127, 1.2185. At the last step every window is
behind in every seed.

The earlier run, on the first 128 blocks and the pool as it was, gave -0.0093,
+0.0120, -0.0052, -0.0020 at step 2000 and +0.0092, +0.0285, +0.0132,
+0.0162 at equal FLOPs, against the 3600-step dense arm. Rerun on those same
128 blocks with the cleaned pool it gives -0.0075, +0.0079, -0.0038, -0.0019
and +0.0097, +0.0293, +0.0141, +0.0170. So neither the contamination nor the
small change to the pool moved a contrast by more than 0.005, and the ordering
is the same on the easy first 128 blocks as on the 384 that follow: at step
2000 every contrast is within 0.002 between the two. At equal FLOPs the loop's
deficit is 0.002-0.005 smaller on the later blocks than on the first ones, for
all four windows.

Four things follow.

**Position is worth 0.003-0.007, not 0.027.** At equal width the front window
is 0.0028 +- 0.0002 ahead of the middle one at equal FLOPs and 0.0072 +- 0.0008
ahead of the back one; every seed's interval excludes zero, so the ordering
front > middle > back is real but small, a quarter of what the confounded
comparison suggested. The width effect comes from the earlier run, where the
8-layer loop in the middle is 0.0232 +- 0.0004 worse than the 4-layer one in
the same place (paired directly); it was not rerun.

**The untrained duplication cost is a rough guide, not a forecast.** On the 512
scored blocks, duplicating 2:6 and 9:13 before training costs +0.071 each, 5:9
+0.082, and 17:21 +0.251 (baseline 1.696). That order is not the trained one.
17:21 costs three times what the others do and trains about 0.010 better than
5:9. 2:6 and 9:13 cost the same and finish 0.0028 +- 0.0002 apart. 5:9 costs
0.011 more than 2:6 and finishes 0.0176 +- 0.0027 behind it (0.0136 +- 0.0043
at step 2000), the window furthest from the dense model. The loops share a
schedule, so every step is an equal-tokens and equal-FLOPs comparison between
them. The scan does put 5:9 above 2:6, in the direction training goes, but a
0.011 gap before training and a 0.180 one both come out as less than 0.02
after it. Telling 2:6 from 9:13 took three seeds of training each.

**Equal tokens did not mean the same schedule, and with the schedule matched
the loop loses at equal tokens too.** The two columns headed "on the loop's
schedule" compare arms that have read the same number of tokens and are at the
same point of the same cosine. There every window is behind the dense model:
by 0.004-0.017 at step 2000 and by 0.002-0.020 at the last step, nearest at the
front (2:6: +0.0019 +- 0.0012, 1.1976 against 1.1957) and furthest at 5:9. The
column against the 3600-step dense arm, which gave the front loop a lead of
0.007, compared the loop arms at 0.36 of their peak rate with the dense arm at
0.49, at a peak (1e-4) where the loss is still far above its annealed value;
being further down the schedule was worth more than the extra pass. The same
thing made the zero-gated loop of
section 16 look good under AdamW. So finding 7 holds about data as well as
compute: given the same tokens on the same schedule, the extra pass costs
0.002-0.020 nats here, and 0.008-0.026 at equal FLOPs.

The dense arm itself is moved by the schedule: at step 2000 the 3086-step arm
is 0.0110 +- 0.0023 better than the 3600-step one (-0.0131, -0.0112, -0.0086),
and at the end 0.0060 +- 0.0018 worse (+0.0079, +0.0044, +0.0059). That is the
whole of what separated the loop arms from the dense arm before.

![matched windows](figures/fig9_matched_windows.png)

Each loop against the dense arm trained on the loop's schedule, at every
step: the three-seed mean is above zero at every step for all four windows,
nearest at the front. The same four curves against the 3600-step dense arm,
in which three of them cross zero, is `figures/fig9_vs_long_cosine.png` (`fig_windows.py --dense long`).

**Where the arms separate.** Against the dense arm on its 3600-step cosine the
loops sit 0.003-0.008 behind it at step 250 (the 2:6 mean of -0.008 is one seed
at -0.030; the other two are +0.004 and +0.001), and further behind by step
500-750. From step 1250 the 2:6 arm is ahead at every evaluation in all three
seeds, by 0.005-0.008 between steps 1500 and 2500. 9:13 and 17:21 cross zero
between steps 1250 and 1750 and are 0.001-0.005 ahead until the dense arm draws
level again after step 2500. 5:9 is behind at every evaluation in all three
seeds: furthest at step 750 (+0.016), nearest at step 2000 (+0.006).

Against the dense arm on their own schedule none of them crosses: of the 96
evaluations from step 1500 to the last step (four windows, three seeds, eight
evaluations each) the loop is behind in 95, and the one exception is 2:6 on
seed 0 at step 2500, by 0.0003. The three-seed mean deficit of 2:6 runs between
+0.001 (step 750) and +0.009 (step 1500) and ends at +0.0019; 5:9 sits between
+0.015 and +0.024 at every step; 9:13 and 17:21 are furthest at step 250
(+0.016 and +0.022) and end at +0.005 and +0.009. What survives from the first
figure is the order among the loops: 2:6 is nearest the dense model at every
step and 5:9 furthest. So the difference between 2:6 and 5:9 is not in where
they start, which is why the untrained scan cannot see it, but in what happens
over the first few hundred steps. Why the block at 5:9 does not catch up is
not established here.

**What each pass contributes in the fine-tuned LM** (`probe_lm.py`; SmolLM2-1.7B
with layers 2:5 trained for two passes, 1000 steps, weights kept):

| passes of the block | 1 | 2 (trained) | 3 | 4 |
|---|---|---|---|---|
| validation loss | 0.9828 | 0.9669 | 0.9950 | 1.0739 |

The second pass is worth 0.016 nats, and no pass can be added or removed
without cost. Its update to the residual stream is about 40% of the first
pass's (relative norm 0.175 against 0.455) and under half that of an ordinary
later layer (mean 0.388 over the 18 layers after the block); a third pass moves
it less again (0.120). In the LM, then, the repeated block is a damped
refinement that the rest of the network is calibrated to apply exactly twice.
It is not the open-ended iteration the synthetic task shows, and the model
does rely on it: take it from the trained loop and the loss goes from 0.9669
to 0.9828. The loop arms carry it and still end 0.002-0.020 behind a dense
model trained on their schedule.

On Qwen3-1.7B the same windows were trained on its own GSM8K traces, and the
ordering came out the other way round (section 14): before training the front
window is among the cheapest to duplicate (held-out loss 0.254 against the dense
arm's 0.149, with 5:9 at 0.233, 17:21 at 0.278 and 9:13 at 0.340), and after
training the block at the back loses least and the one in the middle most. So
where a block is best repeated depends on the text: at the front on narrative,
at the back on arithmetic. The untrained scan does not say which, and here it
points the wrong way.

## 14. Thinking regime on math: no window differs from the dense model

Qwen3-1.7B with thinking enabled on GSM8K, fine-tuned on its own correct traces
(traces the dense model sampled on 4000 training problems; 2879 of the 3162
correct ones fit in 2560 tokens; 500 held out, 2379 trained on), AdamW at
lr 1e-5, loss on the generated tokens only. Three things changed from the
first version of this section: all four 4-layer windows of section 13 at equal
width, two seeds; the loss on each held-out trace logged, so two runs can be
compared trace by trace; and accuracy on **all 1319 test problems**, decoded
once to 8192 tokens with vLLM and scored at three caps. The in-process sampler
would have needed five hours per checkpoint for that.

**The output cap was hiding most of the model.** A trace cut off at the cap
counts as wrong. On the base model:

| cap | accuracy | problems cut off | mean tokens |
|---|---|---|---|
| 3072 | 0.778 | 278 | 1879 |
| 6144 | 0.861 | 84 | 2245 |
| 8192 | 0.867 | 51 | 2349 |

The 3072-token budget behind every earlier GSM8K number in this repository
cost 9 points. The first 200 problems, the only ones those runs scored, read
0.790 at 3072 in vLLM and 0.770 with the old sampler.

**No window differs detectably from the dense arm.** Accuracy at the 8192 cap,
mean of two seeds, with the pooled paired interval against the dense arm over
2638 problems:

| model | passes | step | accuracy | minus dense | mean tokens | cut off |
|---|---|---|---|---|---|---|
| no fine-tuning | 28 | - | 0.867 | | 2349 | 51 |
| dense | 28 | 400 | 0.881 | | 2097 | 36 |
| loop x2 on 2:6 | 32 | 350 | 0.875 | -0.006 [-0.016, +0.005] | 2127 | 33 |
| loop x2 on 2:6 | 32 | 400 | 0.878 | -0.003 [-0.014, +0.008] | 2153 | 35 |
| loop x2 on 5:9 | 32 | 350 | 0.883 | +0.002 [-0.008, +0.013] | 2086 | 34 |
| loop x2 on 5:9 | 32 | 400 | 0.879 | -0.002 [-0.013, +0.008] | 2082 | 32 |
| loop x2 on 9:13 | 32 | 350 | 0.870 | -0.011 [-0.022, +0.000] | 2100 | 38 |
| loop x2 on 9:13 | 32 | 400 | 0.876 | -0.005 [-0.016, +0.005] | 2119 | 34 |
| loop x2 on 17:21 | 32 | 350 | 0.880 | -0.001 [-0.011, +0.010] | 2125 | 46 |
| loop x2 on 17:21 | 32 | 400 | 0.883 | +0.002 [-0.008, +0.012] | 2116 | 37 |

Step 350 against the dense arm's 400 is equal FLOPs, 400 against 400 equal
steps. Every interval contains zero. Fine-tuning itself is worth +0.014
[+0.003, +0.025] over the base model at this cap, and +0.038 at 3072, where the
fine-tuned models' shorter traces are cut off less often. The traces do not get
shorter: 2080-2150 tokens against the dense arm's 2097. Untrained looping
still halves the model (0.495 at a 3072 cap for the loop on 10:20, with half
its traces cut off).

At the 3072 cap one contrast does exclude zero: the loop on 2:6 at equal FLOPs
is 0.017 behind the dense arm [-0.030, -0.003]. It does not survive a larger
cap; that arm has 232 problems cut off against the dense arm's 218, and the
difference is -0.006 [-0.017, +0.005] at 6144.

**The held-out loss sees what accuracy cannot.** Loss on the 500 held-out
traces, paired trace by trace, loop minus dense, mean +- sd over seeds; each
seed's interval is about +-0.001 wide:

| loop x2 on | before training | equal FLOPs (350 against 400) | equal steps (400) |
|---|---|---|---|
| dense | 0.149 | | |
| 2:6 | 0.254 | +0.0197 +- 0.0010 | +0.0196 +- 0.0009 |
| 5:9 | 0.233 | +0.0217 +- 0.0005 | +0.0210 +- 0.0008 |
| 9:13 | 0.340 | +0.0249 +- 0.0009 | +0.0238 +- 0.0008 |
| 17:21 | 0.278 | +0.0139 +- 0.0010 | +0.0129 +- 0.0004 |

Every loop is behind on its own held-out reasoning, and the ordering is the
reverse of the one on narrative text: the block at the back loses least and
the one in the middle most, where on TinyStories the front was best. The dense
arm's loss is flat from step 50 (0.144-0.152 at every evaluation); the loops
fall from 0.167-0.181 at step 50 to 0.159-0.170 at step 400 without catching
up.

So on math the answer to "does the extra pass help" is no, at a resolution of
about one point of accuracy: fine-tuning on its own traces takes the model
from 0.867 to 0.881, and the extra pass anywhere in the stack leaves it there
while costing 14% more per token. What the window does to the held-out loss is
measurable and is not reflected in accuracy at this size.

## 15. The layers are specialised by depth, not by function

Removing one middle layer costs almost nothing (section 10). That leaves two
readings — the layers are interchangeable, or they are specialised but redundant
— and the difference decides what a loop can mean. `layer_identity.py` asks the
question directly: inference only, 128 TinyStories validation blocks of 512
tokens, paired bootstrap over blocks. SmolLM2-1.7B (24 layers, baseline loss
1.4816), Qwen3-1.7B (28, 2.0614), SmolLM-135M (30, 1.9528).

**A few layers carry the model.** Ablation cost, worst few against the rest:

| | worst layers | everything else |
|---|---|---|
| SmolLM2-1.7B | 1: +13.14, 0: +7.98, 7: +3.24, 23: +2.13 | median +0.085, max +0.42 |
| Qwen3-1.7B | 0: +15.11, 1: +3.05, 2: +2.89 | median +0.093, max +0.28 |
| SmolLM-135M | 0: +8.12, 11: +1.70, 1: +1.05, 29: +0.65 | median +0.17, max +0.32 |

On Qwen3 the middle is not merely redundant, it is too deep: removing layer 10,
14, 15 or 27 makes the loss *better* (-0.019, -0.023, -0.026, -0.021), and
removing 10 and 14 together costs +0.024. No layer of either SmolLM is better
gone, but none of their middle layers is load-bearing either.

![layer identity](figures/fig8_layer_identity.png)

**The weights are not interchangeable — except with the neighbour.** Replace
layer i by a copy of another layer's weights (layer count unchanged, so this
measures the cost of losing layer i's own function):

| substitution | SmolLM2-1.7B | Qwen3-1.7B | SmolLM-135M |
|---|---|---|---|
| copy of i+1 into slot i | median +0.23 | median +0.16 | median +0.32 |
| copy of i+8 into slot i | median +1.63 | median +1.91 | median +0.82 |
| copy of i-8 into slot i | median +0.18 | median +0.04 | not run |
| far/next ratio | 7x | 12x | 2.6x |

A neighbouring layer can stand in for a layer; one eight layers away cannot. The
function changes smoothly with depth, and over eight layers it changes
completely. The ratio is smallest at 135M — depth specialisation grows with
model size, though these are three different families, so that is a hint rather
than a scaling law.

**What matters is the direction, not the distance.** Copying layer i-8 into slot
i leaves layer i-8 where it was and runs its weights again later; that costs a
median +0.18 on SmolLM2 (range +0.09..+0.23) and +0.04 on Qwen3 (-0.04..+0.14),
as cheap as the neighbour swap and 9x and 50x cheaper than the twin-far test,
which moves the same weights in the other direction. The sharpest pair: on
SmolLM2, putting a copy of layer 3 into slot 11 costs +0.086, while moving layer
11 back to position 3 costs +5.52. A layer's weights are matched to the state
they will see; a state that has been processed further is close enough, one that
has been processed less is not.

**Order matters globally, not locally.** Swapping two neighbours is free, and
sometimes helps; permuting the same 12 layers is catastrophic:

| | SmolLM2-1.7B | Qwen3-1.7B | SmolLM-135M |
|---|---|---|---|
| swap 3,4 | +0.022 | +0.013 | +0.031 |
| swap 11,12 | +0.050 | -0.001 | +0.195 |
| swap 15,16 | +0.094 | -0.067 | +0.124 |
| shuffle 6:17 (3 seeds) | +2.12, +6.65, +6.52 | +2.07, +3.34, +3.25 | +7.81, +6.26, +6.95 |
| reverse 6:17 | +5.25 | +4.64 | +8.44 |

Qwen3's neighbour swaps at 3,4 / 7,8 / 11,12 are +0.013, +0.012 and -0.001 with
CIs that include zero; every other number in the table excludes it.

So the model implements a *sequence* whose consecutive steps are close enough to
commute, and the sequence as a whole is load-bearing. A block is not portable in
either direction (move 2:5 after 12: +4.18/+5.93; move 10:13 to position 2:
+9.57/+3.23). A single layer is portable in one direction only: moving layer 5
to position 15 costs +0.108 on SmolLM2 and +0.007 on Qwen3 (CI includes zero),
while moving layer 11 back to position 3 costs +5.52 and +2.42. Applying a layer
to a *more* processed state is nearly harmless; applying it to a *less*
processed one is not. That is what "each layer is tuned to the statistics of the
residual stream at its depth" looks like when it is measured.

**Running a layer twice is the atom of a loop, and it costs little until the
end.** Duplicating a layer in place, or a window, before any training:

| | SmolLM2-1.7B | Qwen3-1.7B | SmolLM-135M |
|---|---|---|---|
| one layer, median over all layers | +0.10 | +0.06 | +0.06 |
| dup 2:6 | +0.079 | **-0.069** | +0.121 |
| dup 5:9 | +0.089 | not run | not run |
| dup 9:13 | +0.086 | +0.013 | +0.362 |
| dup 17:21 | +0.297 | not run | not run |
| dup 22 in place | +17.05 | +0.077 | +0.075 |
| append 2:6 at the end | +0.038 | +0.014 | +0.535 |

On SmolLM2 every layer from 2 to 21 can be run twice for between +0.014 and
+0.20 nats, one to thirteen percent of the baseline, except layer 6 (+0.41).
The ends are another matter: layers 0, 1, 23 and 22 cost +1.3, +2.3, +3.7 and
+17.1. On Qwen3 no layer costs more than +0.08, and the front window *improves*
the model by 0.07 nats before any training.

**The untrained cost is a rough guide, not a forecast.** On the 512 blocks
section 13 scores, the one window that starts expensively, 17:21 at +0.251,
ends 0.0072 +- 0.0008 behind 2:6 at equal FLOPs and +0.0091 +- 0.0013 behind
the dense model on the loop's schedule at the last step. Meanwhile 2:6, 5:9 and
9:13 cost +0.071, +0.082 and +0.071 to duplicate, and after training they
finish 0.018 apart at equal FLOPs, with 5:9 the furthest of the four from the
dense model (+0.0195 +- 0.0030). So the
scan is only a rough guide: 17:21 is three times dearer than the rest and
trains about as well as 9:13; 2:6 and 9:13 are equally cheap and finish 0.003
apart; 5:9 is 0.011 dearer than 2:6 and finishes 0.018 behind it. Telling 2:6
from 9:13 took three seeds of training each.

What the scan does explain is the direction. A loop applies a block's weights at
a later depth, which the move and twin tests above show is the cheap direction:
a state that has been processed further is close enough to what the weights
expect, a state processed less is not. That is also what the loop is not. The
repeated block is not iterating; it applies the same function to a state it has
already produced once, and the later layers absorb that as a damped refinement
(the probe in section 13: the second pass is worth 0.016 nats and moves the
state 40% as much as the first).

## 16. Continued pretraining on broad data: the gate opens, the gain is not stable

The fine-tuning runs above gave the model a few hundred steps on one kind of
text, and the kind of text, not the loop, decided what happened to everything
else (section 12). This section asks the question the other way round: train
the way the model was pretrained, on broad data and for hours, with the second
pass present from the first step behind a gate that starts at zero. Nothing is
disturbed at the start, the model has time to find a use for the extra pass if
there is one, and the gate is a direct reading of how much of it is kept.

**Setup.** Qwen3-1.7B on 80.7M tokens of FineWeb with a fifth of the tokens
being orca-math questions and answers (`scripts/mix_corpus.py`), documents
shuffled, read once in a shuffled order without replacement. 256 held-out
512-token blocks for validation, 22 of them mostly maths. lr 1e-5, cosine to a
tenth, 366 warmup steps, batch 8 x 512, fp32 master weights with bfloat16
arithmetic, AdamW. Two arms: the dense model for 13,950 steps, and the model
with a 4-layer block run twice for 12,207 steps, which is 28 x 13,950 against
32 x 12,207 layer passes: equal FLOPs. At step 0 the gate is zero and the
looped model's loss is the dense model's, 2.7057 for both (`scripts/run37.sh`).

**The gate opens, to a fraction.** The second pass's two residual branches in
each of its four layers are multiplied by a vector that starts at zero. In
every run of this section, five seeds and two optimizers, those eight vectors
reached a mean absolute value of about 0.010 by step 3000 and 0.012-0.017 by
the end, and stopped there. The model keeps about 1.5% of what the second pass
writes: not nothing, and not a pass it relies on.

**Seed 0: the loop is ahead.** Paired over validation blocks, loop minus
control, block 2:6 and block 17:21:

| contrast | block 2:6 | block 17:21 |
|---|---|---|
| equal steps, control at 12,000 | -0.0050 [-0.0059, -0.0040] | -0.0050 [-0.0059, -0.0041] |
| equal steps, control at 12,500 | -0.0038 [-0.0049, -0.0027] | -0.0038 [-0.0048, -0.0028] |
| equal FLOPs, control at 13,950 | -0.0030 [-0.0042, -0.0018] | -0.0030 [-0.0041, -0.0019] |
| equal FLOPs, the 234 web blocks | -0.0035 [-0.0047, -0.0022] | -0.0034 [-0.0046, -0.0022] |
| equal FLOPs, the 22 maths blocks | +0.0013 [-0.0019, +0.0048] | +0.0013 [-0.0014, +0.0040] |

Final losses: control 2.3307, both loops 2.3277. The two windows, one at the
front and one at the back, give the same numbers to 0.0002, which fits a pass
that is barely used: where it goes matters less than that. The whole gain is
on web text.

**Under AdamW the loop is ahead on every seed; under Adafactor it is behind
on every seed.** The same two arms were then run on seeds 0, 1 and 2 under
AdamW with every arm under one arithmetic, torch.compile and no gradient
checkpointing (`scripts/run41.sh`), and on seed 0 under Adafactor, on RTX
4090Ds, which do not hold AdamW's state for this model (`scripts/run42.sh`,
the recipe of `scripts/run40.sh`, whose seed 1 is the other Adafactor seed).
Loop minus control, paired over validation blocks:

| | seed 0 | seed 1 | seed 2 | mean +- sd |
|---|---|---|---|---|
| AdamW, equal FLOPs | -0.0036 [-0.0048, -0.0024] | -0.0036 [-0.0047, -0.0025] | -0.0027 [-0.0040, -0.0015] | -0.0033 +- 0.0005 |
| AdamW, equal steps (control at 12,000) | -0.0050 [-0.0060, -0.0041] | -0.0049 [-0.0059, -0.0038] | -0.0049 [-0.0060, -0.0038] | -0.0049 +- 0.0001 |
| Adafactor, equal FLOPs | +0.0033 [+0.0023, +0.0043] | +0.0027 [+0.0016, +0.0037] | | +0.0030 +- 0.0005 |
| Adafactor, equal steps (control at 12,000) | -0.0002 [-0.0011, +0.0008] | -0.0006 [-0.0016, +0.0003] | | -0.0004 +- 0.0003 |

Final losses: AdamW controls 2.3315, 2.3312, 2.3300 and loops 2.3278, 2.3276,
2.3272; Adafactor controls 2.2861, 2.2860 and loops 2.2894, 2.2886. The eager
seed 0 of run37 agrees with the compiled one: -0.0030 against -0.0036 at equal
FLOPs, the same arms' final losses within 0.0007, so the compilation changed
nothing that matters.
Between seeds the contrast moves by 0.0005. Between optimizers it moves by
0.006 and changes sign. And the optimizer moves the control itself by 0.045,
fifteen times the size of the loop effect. The best loop is Adafactor's, and
against its own control it is 0.0027-0.0033 behind. A loop effect that is
smaller than the choice of optimizer, and reverses with it, is not a property
of the loop.

The two optimizers agree early and part in the last third of training, loop
minus control at equal steps:

| step | AdamW (seed 0, eager; the three compiled runs within 0.001) | Adafactor (seed 1; seed 0 within 0.001) |
|---|---|---|
| 3000 | -0.0008 [-0.0015, -0.0002] | -0.0010 [-0.0017, -0.0004] |
| 6000 | -0.0033 [-0.0042, -0.0025] | -0.0020 [-0.0028, -0.0013] |
| 9000 | -0.0047 [-0.0056, -0.0037] | -0.0022 [-0.0030, -0.0014] |
| 12000 | -0.0046 [-0.0055, -0.0037] | -0.0000 [-0.0009, +0.0009] |

Under both the loop leads at first, with gates of the same size at every step.
Under AdamW the lead widens until step 9000 and holds. Under Adafactor it
closes: the Adafactor control keeps falling (2.2989 at 9000, 2.2860 at the end)
where the AdamW control had nearly flattened (2.3377, 2.3307), and the loop
does not keep up with it. What the loop adds is worth less than what a better
optimizer adds to the dense model, and under that optimizer it is worth
nothing at equal steps.

**The rate decides.** Both arms at four rates under AdamW (seed 1;
`scripts/run44.sh`, `scripts/run47.sh`) and at three under Adafactor (seed 0
at 5e-6 and 2e-5, `scripts/run45.sh`; seed 1 at 1e-5), the configuration of
run41:

| | rate | control | loop | equal steps | equal FLOPs | gate |
|---|---|---|---|---|---|---|
| AdamW | 2.5e-6 | 2.3122 | 2.3144 | +0.0008 [+0.0001, +0.0015] | +0.0022 [+0.0014, +0.0031] | 0.005-0.006 |
| AdamW | 5e-6 | 2.3116 | 2.3119 | -0.0003 [-0.0011, +0.0005] | +0.0003 [-0.0006, +0.0012] | 0.008-0.010 |
| AdamW | 1e-5 | 2.3312 | 2.3276 | -0.0049 [-0.0059, -0.0038] | -0.0036 [-0.0047, -0.0025] | 0.013-0.017 |
| AdamW | 2e-5 | 2.3907 | 2.3804 | -0.0131 [-0.0146, -0.0117] | -0.0103 [-0.0120, -0.0086] | 0.023-0.030 |
| Adafactor | 5e-6 | 2.2901 | 2.2937 | +0.0017 [+0.0009, +0.0025] | +0.0036 [+0.0027, +0.0045] | 0.007-0.010 |
| Adafactor | 1e-5 | 2.2860 | 2.2886 | -0.0006 [-0.0016, +0.0003] | +0.0027 [+0.0016, +0.0037] | 0.012-0.016 |
| Adafactor | 2e-5 | 2.2966 | 2.2993 | -0.0019 [-0.0030, -0.0007] | +0.0027 [+0.0015, +0.0040] | 0.020-0.028 |

Under AdamW the rate moves the control by 0.079 nats and the loop by 0.069:
twenty-two times the loop's lead at 1e-5. And the loop's contrast follows
where the rate sits for the control. Under AdamW the control is best at 5e-6
(2.3116), and there the two are level, -0.0003 at equal steps and +0.0003 at
equal FLOPs. Above the best rate the loop leads, by 0.0049 at 1e-5 and 0.0131
at 2e-5, where the rate is too high for either arm. Below it the loop is
behind, by 0.0008 at 2.5e-6 at equal steps and 0.0022 at equal FLOPs. Under
Adafactor the control is best at 1e-5 (2.2860), and there the two are level at
equal steps and the loop is 0.0027 behind at equal FLOPs; at 5e-6 and 2e-5,
either side of it, the loop is behind at both, by 0.002-0.004. The worse the
dense model is trained relative to its best rate, the more the loop appears to
add. A loop arm takes 12% fewer steps on a schedule of its own length, which
above the best rate is worth about what 12% less rate is: on the control's own
response that is 0.005 at 1e-5 and 0.014 at 2e-5, against 0.0036 and 0.0103
observed. The gate grows with the rate, fourfold from 2.5e-6 to 2e-5, and
explains none of it: the loop is 0.002 behind with the smallest gates under
AdamW and with the largest under Adafactor. So at the dense model's best rate
the loop is level or behind under both optimizers, and the end is bracketed on
both sides.

**A loop at full strength, on the dense model's own schedule, is 0.023
behind.** Every arm above gave the loop a gate the model kept at 1.5% and a
schedule 12% shorter. This is the loop without either: the block 2:6 run
twice at full strength from the first step, no gate, and the control's own
13,950 steps and cosine, so the loop reads the same tokens and spends a third
more compute on them. Adafactor at 1e-5, the recipe of the best control, two
seeds (`scripts/run49.sh`). The cost is paid at step 0, +0.0301 on both
seeds, and it is not earned back: loop minus control +0.020 to +0.030 at
every evaluation, and at the last step +0.0222 [+0.0200, +0.0244] and +0.0232
[+0.0211, +0.0254] (2.3083 and 2.3091 against 2.2861 and 2.2860). At equal
FLOPs, the loop at 12,000 steps, it is +0.0247 and +0.0250. This is the
comparison for a reader who does not mind the extra training compute, and the
answer is the same as at equal FLOPs. Here the model does rely on its second
pass: taken out of the trained checkpoint it costs +0.0297 [+0.0269, +0.0325]
and +0.0303 [+0.0276, +0.0331] (`scripts/probe_pass.py`), which is what the
duplication cost at step 0. The pass pays for its own insertion and adds
nothing on top: without it the 28 layers it was inserted into are 0.037 behind
the control (2.3235 against 2.2866), with it the whole loop is 0.022 behind.

**The pass itself is worth 0.0002 nats.** The gates fold into the output
projections of the exported checkpoint, so the file holds a plain 32-layer
stack in which the second pass is four layers with scaled-down weights. Take
those four out and what remains is the 28-layer model with the weights it
trained (`scripts/probe_pass.py`). The exported checkpoints, all scored the
same way in bfloat16 on the 256 blocks:

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| control, 13,950 steps | 2.3314 | 2.3312 | 2.3297 |
| loop, with the second pass | 2.3281 | 2.3283 | 2.3274 |
| loop, second pass removed | 2.3284 | 2.3285 | 2.3277 |

Removing the pass costs 0.0002-0.0003 [0.0000, 0.0004]; on the eager seed 0
and on the block at 2:6 it is the same (2.3278 against 2.3281, 2.3280 against
2.3281, the control 2.3310). The 0.003 lead is still there once the pass is
gone: it sits in the 28 layers that both arms have. So the loop's advantage
under AdamW is not computation bought with the extra pass. It is a difference
in how the base layers trained next to a pass they barely use, and the rate
table above says which difference: the lead is largest where the rate is worst,
which is where a 12% shorter schedule buys most. The loop arm's cosine schedule
is 12% shorter, so at equal steps it runs at a lower rate, 0.585 against 0.670
of peak at step 6000. The gate gradients are not it: they are 0.3% of the
clipped norm (`scripts/diag_clip.py`). It is the schedule. A dense control
trained on the loop's own schedule, 12,207 steps with the same cosine
(`scripts/run46.sh`), ends at 2.3273 against the loop's 2.3276 on seed 1:
+0.0002 [-0.0004, +0.0009] at the last step, and between -0.0001 and +0.0006
at every evaluation from step 1000 on, with the training losses equal to
0.0001. That dense model is 0.0039 [-0.0050, -0.0027] better than the control
on the long schedule, which is the loop's whole lead. And the loop with its
gate frozen at zero, the dense model in the loop's code path, tracks the dense
arm to within 0.0004. The looped model of this section is a dense model that
was given a shorter schedule.

**A gate that depends on the input buys nothing.** The constant vector can say
only "a little more of this pass". One computed from the hidden state,
tanh(W2 silu(W1 LN(h))) with a rank-64 bottleneck and W2 at zero
(`--variant mid_zero_in`), can say "here and not there". It grew three to four
times as large, to a mean absolute value of 0.041-0.069 at 17:21 and 0.022-0.045
at 2:6 against 0.013-0.017, and ended at the same loss: against the constant
gate at the same window, +0.0004 [-0.0002, +0.0010] for both (`scripts/run39.sh`).
Nothing in this setting rewards deciding the depth per input.

**What the pretraining cost.** The controls and the loops went through the
same evaluations as the base model (`scripts/run43.sh`). Controls at 13,950
steps: seed 0 eager and compiled, seeds 1 and 2; GSM8K also the Adafactor seed
0. Loops at 12,207: block 17:21 on seeds 0 (eager and compiled), 1 and 2, block
2:6 on seed 0; GSM8K also Adafactor seed 0.

| | base | controls | loops |
|---|---|---|---|
| GSM8K, the corpus's own format (1319) | 0.220 | 0.124-0.144 | 0.112-0.149 |
| HumanEval, code only (164) | 0.616 | 0.488-0.530 | 0.488-0.549 |
| MBPP, code only (247) | 0.607 | 0.575-0.587 | 0.559-0.583 |
| ARC-easy, log-likelihood (400) | 0.560 | 0.585-0.600 | 0.588-0.595 |
| HellaSwag (400) | 0.365 | 0.400-0.407 | 0.395-0.410 |
| WinoGrande (400) | 0.547 | 0.535-0.578 | 0.550-0.575 |

GSM8K is scored in the corpus's own format, a question followed by "Answer:"
and a stop at the next blank line (`eval_gsm_pt.py`), because as a chat none of
these checkpoints stops: 29 of 40 control answers and 36 of 40 loop answers on
a probe ran to the 8192-token cap. In the format the corpus teaches the arms
answer in 48-51 tokens where the base, never trained on it, uses 68. So
57M tokens of this corpus took a fifth of HumanEval, -0.085 to -0.128 against
the base in the four controls (seed 0: -0.116 [-0.189, -0.049], paired over
problems), and a third of GSM8K; MBPP fell by 0.02-0.03 with every interval
covering zero, and commonsense held or rose a little. None of it separates
the loop from the control of its own seed at equal FLOPs: HumanEval -0.030 to
+0.030 over five pairs, mean 0.000; MBPP -0.020 to +0.004; GSM8K -0.011 to
+0.006.

## 17. From scratch on maths, at equal parameters: 12 layers run twice beat 12 layers once and lose to 24

Every language experiment above started from a dense checkpoint and added a
pass to it, and once the schedules were matched the pass was behind the dense
model every time. This section trains the architectures themselves, from
random weights, on the kind of task the loop is meant for, and asks what the
synthetic task asked: what does a second pass buy when it costs no parameters?

**Setup.** The SmolLM-135M shape (hidden 576, 9 heads, 3 of them for keys and
values, intermediate 1536, vocabulary 49,152, tied embeddings), in five stacks
(`scratch_lm.py`):

| arm | distinct layers | passes per token | parameters, body and with embeddings | the repeat |
|---|---|---|---|---|
| dense-24 | 24 | 24 | 84.9M, 113.3M | none |
| dense-12 | 12 | 12 | 42.5M, 70.8M | none |
| loop-12x2 | 12 | 24 | 42.5M, 70.8M | the whole stack, twice |
| adjacent-12x2 | 12 | 24 | 42.5M, 70.8M | each pair of layers twice in a row: 0,1,0,1,2,3,2,3,... |
| mid-12 | 12 | 20 | 42.5M, 70.8M | layers 2 to 9 twice, two layers of their own at each end |

The two dense arms bracket the loop. Against dense-12 it has the same
parameters and twice the passes; against dense-24 the same passes and half the
parameters. The loop arm is dense-12 with its layers used twice, initial
weights included. The residual outputs start at 1/sqrt(2 x passes) in every
arm.

The data is maths word problems with worked solutions (`scripts/math_pool.py`):
OpenMathInstruct-2's GSM8K half, 81k problems with 964k solutions that end in
a boxed answer, and orca-math, 198k problems with one solution each. A
document is "Problem: ... Solution: ...". 1.05M documents, 280.8M tokens,
packed into 1024-token blocks and shuffled. The split is by problem: 3,000
problems are held out with every solution of theirs, one solution kept for the
loss on its tokens. What the model answers is asked on GSM8K's test set, 1,319
problems, none of which is in the pool (`scripts/math_overlap.py`).

Training: loss on every token, AdamW at 1e-3 with betas (0.9, 0.95), weight
decay 0.1 on the matrices and none on norms and embeddings, clip 1.0, 720
warmup steps, cosine to a tenth, batch 16 x 1024 tokens, 24,000 steps = 393M
tokens, 1.4 passes over the pool, the same blocks in the same order for every
arm of a seed; fp32 master weights, bfloat16 arithmetic, compiled. Scoring
(`scratch_eval.py`, `scripts/scratch_compare.py`): the loss on the solution
tokens of the held-out problems, mean per problem; greedy answers to those and
to GSM8K at a 640-token cap, the last boxed expression or number compared with
the answer. Paired over problems within a seed, mean +- sd over seeds, loss of
the first named minus the second and accuracy of the first minus the second.
Because GSM8K is too small to resolve a difference of two points, the
checkpoints are also asked GSM-Plus (`scripts/ood_problems.py`,
`scripts/eval_ood.sh`): each of its 1,319 test problems changed seven ways,
with the numbers replaced, made larger, made decimals, with a step added,
with the question reversed, reworded, or with a sentence of irrelevant detail
added. 9,205 problems, none of them in the pool.

**Three seeds** (`results/math_scratch`; adjacent-12x2 one seed so far):

| arm | passes | parameters | loss on held-out solutions | held-out accuracy (3,000) | GSM8K (1,319) | GSM-Plus (9,205) |
|---|---|---|---|---|---|---|
| dense-24 | 24 | 113.3M | 0.4061 | 0.479 | 0.268 | 0.155 |
| mid-12 | 20 | 70.8M | 0.4099 | 0.466 | 0.256 | 0.160 |
| loop-12x2 | 24 | 70.8M | 0.4131 | 0.455 | 0.246 | 0.147 |
| adjacent-12x2 | 24 | 70.8M | 0.4213 | 0.423 | 0.255 | 0.152 |
| dense-12 | 12 | 70.8M | 0.4279 | 0.396 | 0.236 | 0.135 |

| first minus second | loss on held-out solutions | held-out accuracy | GSM8K | GSM-Plus |
|---|---|---|---|---|
| loop-12x2 - dense-12, same parameters | **-0.0148 +- 0.0017** | **+0.059 +- 0.002** | +0.010 +- 0.020 | **+0.012 +- 0.007** |
| loop-12x2 - dense-24, same passes | +0.0071 +- 0.0010 | -0.024 +- 0.022 | -0.022 +- 0.007 | -0.008 +- 0.004 |
| dense-12 - dense-24 | +0.0218 +- 0.0014 | -0.083 +- 0.023 | -0.032 +- 0.014 | -0.020 +- 0.005 |
| mid-12 - dense-12, same parameters | **-0.0180 +- 0.0016** | **+0.070 +- 0.017** | +0.020 +- 0.020 | **+0.025 +- 0.004** |
| mid-12 - dense-24 | +0.0038 +- 0.0005 | -0.013 +- 0.025 | -0.012 +- 0.005 | +0.004 +- 0.006 |
| mid-12 - loop-12x2 | -0.0032 +- 0.0015 | +0.011 +- 0.016 | +0.010 +- 0.004 | +0.013 +- 0.006 |
| adjacent-12x2 - loop-12x2 (seed 0) | +0.0096 | -0.040 | +0.014 | +0.003 |

On GSM-Plus the discordant pairs of the accuracy comparison, first arm right
and second wrong against the other way round, McNemar's test within a seed:
mid-12 against dense-12, 812/564, 788/542 and 754/568 on the three seeds,
p < 0.001 in each; loop-12x2 against dense-12, 720/641 (p = 0.034), 760/580
(p < 0.001) and 718/648 (p = 0.062).

Loss by seed, loop minus dense-12: -0.0167 [-0.0182, -0.0152], -0.0141
[-0.0156, -0.0126], -0.0135 [-0.0150, -0.0120]; loop minus dense-24: +0.0063
[+0.0047, +0.0078], +0.0082 [+0.0067, +0.0096], +0.0068 [+0.0053, +0.0082].
Every one of those intervals excludes zero, and so do the three for held-out
accuracy against dense-12 (+0.058, +0.061, +0.058). On GSM8K one or two seeds
in three do; on GSM-Plus, where an interval is about 0.007 either side, two
seeds in three for the loop against dense-12 and all three for mid-12.

Four things follow.

**At equal parameters the loop wins, and the win is two thirds of what
doubling the layers buys.** Twelve layers run twice are 0.0148 nats better on
held-out solutions than twelve layers run once, and 5.9 points better at
getting the answer right. Doubling the layers is worth 0.0218 nats and 8.3
points. The second pass recovers 68% of the loss and 71% of the accuracy.

**At equal passes it loses, having closed two thirds of the gap.** With half
the parameters of dense-24 the loop is 0.0071 nats behind it, where dense-12
is 0.0218 behind. On the two accuracy measures it is 0.024 +- 0.022 and 0.022
+- 0.007 behind, which the seeds agree on in two cases out of three and one
out of three.

**The lead over dense-12 is there early and does not grow.** Loop minus
dense-12 on held-out solutions, mean of three seeds: -0.011 at step 2000,
-0.014 at 4000, and between -0.013 and -0.016 from there to the end. Seed 1
is within 0.008 of dense-12 until step 3500 and 0.014 ahead at the end; the
other two lead by 0.01-0.05 from the first 500 steps. Against dense-24 the
loop is level until step 8000 (+0.0015) and falls behind after, to +0.0071:
the extra parameters pay late.

![from scratch](figures/fig10_from_scratch.png)

**Where the repeat sits matters as much as how many passes it makes.** mid-12
runs layers 2 to 9 twice and keeps two layers of its own at each end. It
makes four passes fewer than the whole stack twice and is 0.0032 +- 0.0015
nats better than it (-0.0021, -0.0050, -0.0026; every interval excluding
zero), and 1.1 points better on both accuracy measures (+0.011 +- 0.016 on
held-out accuracy, +0.010 +- 0.004 on GSM8K). It recovers 83% of the loss
between dense-12 and dense-24, where the whole stack twice recovers 68%.
Against dense-24 it is level on GSM8K, -0.012 +- 0.005 with no interval
excluding zero, and 0.013 +- 0.025 behind on held-out accuracy, the seeds on
both sides of zero (+0.015, -0.024, -0.030). adjacent-12x2, each
pair of layers twice in a row, has loop-12x2's parameters and its passes and
a third of its gain: -0.0071 against dense-12 and +0.0096 against loop-12x2
on its one seed, and 0.040 behind it on held-out accuracy. So the first two
and last two layers are better left unshared, and the shared block wants to
be whole rather than a pair of neighbours. How many to leave unshared was
measured, seed 0: with one layer of its own at each end (layers 1 to 10 run
twice, 22 passes) the model reads 0.4106; with two (20 passes) 0.4095; with
four (layers 4 to 7 twice, 16 passes) 0.4177. One layer is not better than
two and costs two more passes; four repeats too little of the stack, and the
difference is mostly the four passes it does not make. GSM-Plus agrees:
0.1552 with one layer against 0.1666 with two (637/742 discordant, p = 0.005),
0.1437 with four, and 0.1515 for the adjacent repeat.

**A third pass through the middle keeps paying, and at three the 42.5M model
is ahead of dense-24.** mid-12x3 runs layers 2 to 9 three times, 28 passes,
two seeds: 0.3991 and 0.3999 on held-out solutions, 0.0094 +- 0.0014 better
than the same block twice (-0.0104, -0.0084) and 0.0057 +- 0.0007 better than
dense-24 (-0.0062, -0.0052), which has twice the parameters and four fewer
passes. On GSM8K it reads 0.2949 and 0.2782 against dense-24's 0.2707 and
0.2767: +2.4 points on the first seed (152/120, p = 0.06) and +0.2 on the
second (150/148, p = 0.95), so the accuracy does not confirm the loss
difference on one seed of two. GSM-Plus does, on the one seed scored: 0.1816
against dense-24's 0.1550 (838/593 discordant, p < 0.001) and mid-12's 0.1666
(795/657, p < 0.001), the best of every arm on that set. So does
GSM-Symbolic: 0.1856 against 0.1534 (473/312, p < 0.001) and mid-12's 0.1692
(455/373, p = 0.005), and level with the equal-compute dense model of the next
paragraph, 0.1790 (418/385, p = 0.26), at 1.17 times its passes. So two
passes is not an optimum, it is the
number every earlier run happened to use: the middle block can be run three
times and the model gets better at a linear cost in compute. A fourth and
fifth pass are not measured.

**On perturbed problems the equal-parameter difference is resolved, and mid-12
is level with dense-24.** GSM8K gives +0.010 +- 0.020 for the loop against
dense-12: at 1,319 problems and accuracies near a quarter a paired interval
is about 0.025 either side, where the loss on 3,000 held-out solutions
resolves 0.0015. Every arm loses about ten points on GSM-Plus, dense-24 from
0.268 to 0.155. There the loop is +0.012 +- 0.007 against dense-12 and mid-12
+0.025 +- 0.004, every seed's interval excluding zero for mid-12 and ahead on
all seven kinds of change, from +0.012 on the reversed questions to +0.041
on the reworded ones. Against dense-24 mid-12 is +0.004 +- 0.006, ahead on
four kinds of change and behind on three, and the whole-stack loop -0.008
+- 0.004. So mid-12, with 42.5M parameters to dense-24's 84.9M, gets as many
of these right as dense-24 does. On the three hardest kinds of change, the
added step, the distraction and the reversed question, both are between 0.07
and 0.12, where 1,319 problems a kind do not tell 0.01 apart. SVAMP
and ASDiv were scored too, but orca-math holds most of their questions, 700
of 1,000 and 1,483 of 2,159, and the rest is too few to resolve anything.

**What it costs, and what the same compute buys a dense model.** Twice the
training and decode compute of dense-12 per token, and the same as dense-24.
The dense-12 model trained on the loop's compute, 48,000 steps — the same
576,000 layer passes, over twice the tokens — ends at
**0.3974**, against loop-12x2's 0.4116 and dense-24's 0.4053 on the same
compute. At equal compute the dense model is ahead of both, by 0.014 on the
loop and 0.008 on the deeper model: the tokens are worth more than the
passes. Its answers are ahead too, 0.508 of the held-out problems and 0.273
of GSM8K against the loop's 0.455 and 0.241. mid-12, at 480,000 passes, is level with
dense-12 at 40,000 steps (0.4095 against 0.4104); a third pass through
the middle costs 672,000 passes, and no dense model at that compute was run.
So the loop buys parameters, not compute: at equal parameters it wins, at
equal compute it does not, and which of those matters is the user's
constraint.

**Eight samples and a vote help all three, and do not change the order.** The
loop's case here is compute that is not parameters, so the natural question is
whether its answers gain more from sampling. Each problem of GSM-Plus is
sampled eight times at temperature 0.7 and the modal answer scored
(`scripts/eval_maj.py`, seed 0):

| arm | greedy | majority of 8 | gain | top vote gets |
|---|---|---|---|---|
| dense-24 | 0.1550 | 0.1926 | +0.0376 (733/387, p < 0.001) | 2.51 of 8 |
| mid-12 | 0.1666 | 0.2021 | +0.0354 (740/414, p < 0.001) | 2.54 of 8 |
| dense-12 | 0.1397 | 0.1834 | +0.0437 (774/372, p < 0.001) | 2.35 of 8 |

The gains are alike, 3.5 to 4.4 points, so sampling does not favour the loop:
mid-12 against dense-12 is +0.0269 greedy and +0.0187 under the vote (773/601,
p < 0.001), and dense-12 gains 0.9 points more than it. What sampling changes
is the size of the gap, not its sign or its order. mid-12 is ahead of
dense-24, which has twice its parameters, by +0.0116 greedy (752/645,
p = 0.005) and +0.0095 under the vote (724/637, p = 0.020), and its votes
agree as often as dense-24's, 2.54 against 2.51 of 8 against dense-12's 2.35.

**The rate does not change the sign.** The two arms of the equal-parameter
comparison at half and at double 1e-3, two seeds each (a third is running):

| rate | seeds | dense-12 | loop-12x2 | loop - dense | whose best rate |
|---|---|---|---|---|---|
| 5e-4 | 0, 1, 2 | 0.4265 | 0.4173 | -0.0092 +- 0.0026 | dense-12's, within 0.0004 of its best |
| 1e-3 | 0, 1, 2 | 0.4279 | 0.4131 | -0.0148 +- 0.0017 | both, within 0.0001 |
| 2e-3 | 0, 1 | 0.4318 | 0.4130 | -0.0188 +- 0.0029 | the loop's, within 0.0000 |

The dense model is flat from 5e-4 to 1e-3 (+0.0004) and 0.0039 worse at 2e-3;
the loop is best at 1e-3 and at 2e-3, 0.0042 worse at 5e-4. So each arm is
read at a rate at or next to its own best, and the loop is ahead by 0.009 there
and by 0.019 where the rate is too high for the dense model. The sign does not
reverse: the loop's advantage is largest where the dense model is worst, which
is the direction section 16 found, but here it never goes below zero.

**More sharing buys more, per parameter.** Sharing fewer layers more times,
24 passes each:

| loop | parameters | passes | its dense arm | loop | dense arm |
|---|---|---|---|---|---|
| loop-12x2 | 42.5M | 24 | dense-12 | 0.4131 (3 seeds) | 0.4279 (3) |
| loop-8x3 | 28.3M | 24 | dense-8 | 0.4175, 0.4202 | 0.4511, 0.4460 |
| loop-6x4 | 21.2M | 24 | dense-6 | 0.4298 | 0.4639 |

loop-8x3 is 0.0298 +- 0.0054 nats ahead of dense-8 on two seeds (-0.0336 and
-0.0259), where the 12-layer loop is 0.0154 +- 0.0018 ahead of dense-12 on the
same two: the smaller the shared block, the more the pass is worth, as on the
synthetic task. Six layers four times is 0.0341 [-0.0358, -0.0324] ahead of
dense-6 on its seed, and on that seed it is level with dense-12, +0.0014
[-0.0001, +0.0030], at half its parameters. So the pass buys more, but the
stacks it buys it for start further behind: dense-8 is 0.0409 from dense-24
on seed 1 where dense-12 is 0.0223, and loop-8x3 ends 0.012-0.015 from it.
Among the three loops the order at 24 passes is 12 layers twice, 8 layers
three times, 6 layers four times. A given pass count is spent best on the
twelve-layer block, and the deepest saving is the eight-layer one: 28.3M
parameters with 24 passes is 0.0090 +- 0.0026 ahead of the 42.5M dense model
with 12 on two seeds, and six layers four times matches that model on its
seed.

![loss against parameters](figures/fig11_params.png)

Loss against parameters: the dense models are a curve and every loop sits
below it, the same loss for fewer parameters at two to four times the passes.
Read off the curve on seed 0, where every arm finished, 42.5M parameters with
12 layers twice are worth a 66M dense model, mid-12 68M, and the adjacent
repeat 54M; 28.3M with 8 layers three times is worth 59M, twice its size, and
42.5M with a third pass through the middle is below dense-24, so the curve
would have to go past 85M to reach it. The curve is flat after 20 layers,
0.4074 to 0.4053 for 14M more parameters, so the last step of the loop's
advantage is small in nats and costs 1.7 times the compute.

**Problems it was not trained on.** The held-out problems are written in the
training corpus's genre, and GSM8K's test set is the same kind of problem as
the pool. Three further sets, none of them in the pool
(`scripts/ood_problems.py`, `scripts/eval_more.sh`; seed 0):

- GSM-Symbolic: the 100 templates behind GSM8K's test questions, each with 50
  new numberings, 5,000 problems; and two variants, one with a clause added
  to each question (p1, 5,000) and one with a sentence of irrelevant detail
  (p2, 2,500). Its intervals are bootstrapped over the 100 templates, not the
  5,000 problems, because fifty renumberings of one question fail together.
- GSM1k: 1,205 GSM8K-style problems written independently, 4 of which are in
  the pool.
- MATH: 5,000 competition problems, 1 of which is in the pool.

| arm | parameters | passes | GSM8K | GSM-Plus | GSM-Symbolic | GSM1k |
|---|---|---|---|---|---|---|
| dense-24 | 84.9M | 24 | 0.274 | 0.155 | 0.155 | 0.203 |
| mid-12 | 42.5M | 20 | 0.260 | **0.160** | 0.162 | **0.213** |
| loop-12x2 | 42.5M | 24 | 0.247 | 0.148 | **0.162** | 0.201 |
| adjacent-12x2 | 42.5M | 24 | 0.255 | 0.152 | 0.157 | 0.198 |
| dense-12 | 42.5M | 12 | 0.236 | 0.135 | 0.121 | 0.189 |

Means of two seeds, 0 and 1, except the adjacent repeat's single seed;
GSM8K and GSM-Plus figures for seed 0 are in the tables above. On GSM-Symbolic
the equal-parameter difference is large and holds on both seeds: loop-12x2 is
+0.0338 on dense-12 and +0.0488 on seed 1 (438/269 and 498/254 discordant,
p < 0.001 both), mid-12 +0.0384 and +0.0424 (468/276, 464/252, p < 0.001
both). Against dense-24, which has twice the parameters, the same pairs are
+0.0112 and +0.0028 for the loop (377/321 p = 0.037; 380/366 p = 0.63) and
+0.0158 and -0.0036 for mid-12 (432/353 p = 0.005; 350/368 p = 0.53): level
on the average of the two seeds, +0.007 and +0.006, with the sign depending
on the seed. So this set supports the equal-parameter claim and not a claim
that a 42.5M loop beats dense-24. GSM1k holds the same order at 1,205
problems, with intervals twice as wide: mid-12 +0.009 over dense-24 and
+0.024 over dense-12 on two seeds, the loop +0.003 and +0.012.

The two hard variants are floors for models this size, 4.6-6.6% on p1 and
1.2-1.6% on p2, and MATH is 2.5-2.8%, so none of them says anything beyond
that. Per template the GSM-Symbolic gain is not spread evenly: loop-12x2 is
ahead on 44 of the 100 templates and behind on 30 (26 tie) on seed 0, so the
mean difference comes from a subset of problem types. Two facts about the set
argue for it nonetheless: each template contributes fifty problems, so the
clustered interval already accounts for that correlation (+0.026 [+0.005,
+0.048] for the adjacent repeat against dense-12), and it is the set on which
the equal-parameter difference is largest and most reproducible.

**Where the loss comes from.** The held-out problems are written in the same
genre as the training corpus, so a model could lower its loss there by
matching the corpus's phrasing as much as its reasoning. The check is the
same measurement on solution text from another collection: GSM-Plus's own
worked solutions, terse and annotated with its calculator's intermediate
results, on the same 9,205 problems (`scripts/eval_nll.py`; seed 0):

| arm | held-out solutions | GSM-Plus's own solutions |
|---|---|---|
| dense-24 | 0.4053 | 2.5478 |
| mid-12 | 0.4095 | **2.4571** |
| loop-12x2 | 0.4116 | 2.5591 |
| dense-12 | 0.4284 | 2.5763 |
| adjacent-12x2 | 0.4213 | 2.5180 |
| loop-8x3 | 0.4175 | 2.6811 |
| loop-6x4 | 0.4298 | 2.6702 |

The two arms the section leads with hold up off-distribution: loop-12x2 is
0.0172 [-0.0206, -0.0138] ahead of dense-12 on foreign solutions, the same
gap as on held-out ones, and mid-12 is 0.1193 [-0.1227, -0.1157] ahead,
further than on its own distribution. The two small-block loops do not: 8
layers three times and 6 layers four times are 0.09-0.10 nats *behind*
dense-12 on foreign solutions, though 0.01-0.03 ahead of it on held-out ones.
So their advantage is fit to the genre they trained on, and whether it is
reasoning has to come from the accuracy on GSM-Symbolic and GSM1k, which is
running. Absolute losses here are not comparable with the column beside them:
the genre is far from the training corpus, so every arm reads 2.46-2.68 rather
than 0.41.

**What this does not settle.** A third seed at 2e-3, the one rate still on
two seeds. Five passes through the middle. Whether the lead survives at twice
the parameter count: the 360M-shape arms are running. And whether it survives
a corpus whose solutions are not this formulaic — every set here is GSM8K
word problems or a variant of them. And it is 71M-113M parameters and 393M tokens of
GSM8K-style word problems. The direction is the synthetic task's: a shared
second pass supplies depth that would otherwise cost parameters. How much of
a doubled stack it supplies at a size where the dense model is not this small
is the open question.

## What this does and does not show

**Shown.** Looping supplies serial depth that width cannot (synthetic, 1-4 hops).
Scale gates on the residual are a dead end. Rotation gates and straight-through
halting are learnable and can remove compute. On next-token prediction over two
corpora the loop loses at matched FLOPs on every model tried (135M, 1.7B
SmolLM2, 1.7B Qwen3, two seeds). On GSM8K with a thinking model, all 1319
problems, no placement of the extra pass differs from the dense arm by more
than noise, every loop is behind on held-out traces, the trace does not get
shorter, and a looped checkpoint does not work at depths other than the one it
was trained at. On code the loop arms are below the dense arm in every
placement. The middle layers are redundant and
specialised by depth: a layer can trade places with its neighbour for free but
not with one eight layers away. A 4-layer block run twice loses to the dense
model at equal FLOPs in all four placements, and at equal tokens once the
dense model is trained on the loop's schedule: by 0.002 at the front and
0.005-0.020 elsewhere. In continued pretraining on broad data a zero-initialised gate on
the second pass opens to a stable 0.012-0.017 in every run, five seeds and two
optimizers; the loop's contrast with the control is -0.0033 +- 0.0005 under
AdamW on three seeds and +0.0030 +- 0.0005 under Adafactor on two; and a gate
computed from the input does no better than a constant one. The loop's
contrast there follows the learning rate: level with the dense model at its
best rate and behind below it under AdamW, behind at every rate under
Adafactor, and a dense model trained on the loop's schedule matches it; a
loop at full strength on the dense model's own schedule is 0.023 behind it.
Trained from scratch at equal parameters on maths word problems, a looped
model of 70.8M parameters is 0.0148 +- 0.0017 nats ahead of the dense model
of the same size and 0.0071 +- 0.0010 behind the one with twice the layers,
on three seeds. Continued
pretraining on 80% web text costs a fifth of HumanEval and the chat format,
the same in the loop arms as in the control.

**Not shown.** That the from-scratch result of section 17 survives another
learning rate, a larger model, a corpus that is not GSM8K-style word problems,
or more than two passes; and that the loop cannot pay at a scale where there
is real reasoning to compress. The math result is two seeds at a resolution of about one point of
accuracy, on a benchmark the base model already solves 86.7% of. The code
result compares arms that the fine-tuning had already cost 12 points on
HumanEval. Why
two front windows that cost about the same to duplicate end 0.018 apart is not
explained. Nor
has any gate learned to allocate depth by difficulty: findings 3-6 are
single-seed synthetic results and were not re-run. Which way the loop compares
in continued pretraining is settled for the wrong kind of model: both arms
grow out of a dense checkpoint, and across a tenfold range of rates the loop's
contrast with the control (-0.013 to +0.002) is what a 12% shorter schedule
does to the dense model. All of it is at 135M-1.7B;
GLM-5.4 reports its gain from a 30B ablation with a middle-block loop, and
nothing here contradicts that.

**What a decisive test would need.** A model large enough that a reasoning task
sits well above its floor, a loop placed by measurement rather than by proportion,
and several seeds with per-item scores.

## Retractions

Three claims in earlier versions of this repository were wrong, and all three
were wrong for the same reason — runs stopped before the phase change:

| earlier claim | what happened |
|---|---|
| 3-hop is not learnable | learnable; needs 12k+ steps |
| a compute price locks the depth out | no; a priced run learned 3-hop at 15k steps |
| extra loops never teach a new hop | they do; 4-hop was learned at 24k steps |
| GSM8K sits near the floor for this model (0.145) | truncation: 0.778 with a 3072-token budget, and 0.867 with 8192 |
| 3072 tokens is a generous budget for GSM8K thinking traces | it cut off 21% of the base model's traces and cost 9 points; every GSM8K accuracy before the second run of section 14 was measured under it |
| a tie at 0.81 on GSM8K (section 14, first version) | the cap again: 0.881 for the dense arm and 0.870-0.883 for the loops at 8192; still no difference |
| on code the loop reaches parity (section 12, first version) | void: the corpus took HumanEval to 0.000, and the MBPP harness counted any program that ran as a pass |
| in thinking mode the model rambles on code | partly: with an 8192-token budget it reaches 0.457 on HumanEval against 0.372 at 3072, and is still below code-only mode at 0.634 |
| fine-tuning mostly teaches the model to stop, accuracy held | it took accuracy from 0.76 to 0.16 |
| lr 1e-5 is safe on the synthetic code corpus | 1500 steps gave HumanEval 0.006 |
| width cannot replace depth | unlooped 16- and 24-layer stacks solve 4 hops as well as the loop; the loop saves parameters |
| weight sharing costs 0.018 | three seeds: -0.0025 +- 0.0027, sign not consistent |
| validation loss tables mixing best and final checkpoints | with cosine, final is best in all 6 runs |
| which layers are repeated is not the main factor | at matched width front against middle is 0.003, not 0.027 |
| a loop at the front beats the dense model by 0.007 at equal tokens (section 13, second version) | the loop arms were on a 3086-step cosine and the dense arm on a 3600-step one, read at step 2000, where the two stood at different fractions of their peak rate. With the dense arm trained on the loop's schedule every window is behind at equal tokens: the front one by +0.0019 +- 0.0012 at the last step, the others by +0.005 to +0.020 |
| the untrained duplication cost is a good prior for where to put a loop | 2:6, 5:9 and 9:13 cost +0.07 to +0.08 to duplicate and finish 0.018 apart at equal FLOPs; 17:21 costs 3.5 times as much and trains within 0.007 of 2:6 |
| after the answer is settled the extra passes become near-identity | they still move the state 10-16% per pass; what is true is that on this task each pass is one step of the chase |
| a zero-gated loop is 0.003 nats ahead at equal FLOPs in continued pretraining (run37, reported from one seed) | under Adafactor it is +0.0030 behind on both seeds, and Adafactor's control is 0.045 better than AdamW's. The seeds agreed to 0.0005; what the one-seed interval could not see was the optimizer |


## Pitfalls found the hard way

Each of these cost at least an hour, and every one would have been caught by a
six-step smoke test before the long run.

| symptom | cause |
|---|---|
| loss 0.0000, model useless | lr 1e-4 for 1000 steps is enough to destroy a 1.7B model on a narrow corpus (HumanEval 0.62 -> 0.00). Use 1e-5-scale lr and re-check general ability during training, not only at the end. |
| `IndexError: list index out of range` at layer 28 | Qwen3 indexes `config.layer_types[i]` per layer; a repeated layer list needs `layer_types` repeated too. |
| generation crashes with shape 238 vs 119 | weight-shared layers carry a fixed `layer_idx`, so two passes collide in the KV cache. Pass `use_cache=False` when the stack is repeated. |
| launch "succeeds" but nothing runs | zsh does not word-split `set -- $spec`; use `IFS= read` or a script file. |
| `unrecognized arguments: --seed 1` | the updated script had not been synced to that machine. |
| `Repo id must be in the form ...` for a local path | the model directory was incomplete (no `config.json` yet) when the run started. |
| `--eval_depths 1,2` rejected | that flag takes one int in `retrofit2.py` and a comma list in `gsm8k.py`. |
| a looped checkpoint loads silently into the wrong layers | a checkpoint saved at depth L lists the coda at shifted indices. Load into the base layout first (`scripts/canonicalize.py`), then repeat the stack. |
| looped stack with KV cache gives wrong or crashing output | every position needs its own `layer_idx`, the coda included. Deep-copy the block per pass and renumber all positions. |
| results and model directories vanished mid-project | another job on the shared host cleared `/data/wangyue/runs`. Keep logs in git; the 135M shared/unshared logs and the HumanEval stability data were not recoverable. |
| every validation loss is a little optimistic | the TinyStories train and valid files were cut from one stream: 6631 of 21,989 validation stories are in the training file verbatim, and 8.8% of the scored text lies in a 32-token stretch that is also in the training pool. A run samples with replacement from 200,000 blocks and draws 8-13% of them, so it had seen 1.8-2.3% of the scored tokens by the time it was scored. Arms with the same seed draw the same blocks, so a paired contrast is exposed on both sides up to the equal-token point and differs by 0.05-0.10% of scored tokens at equal FLOPs. `scripts/contamination.py` replays a run's sampler. New runs clean the training pool instead of the validation text: `scripts/decontaminate_pool.py` replaces the 3,030 blocks (1.5%) that share a 32-token window with the scored text by their nearest clean neighbour, which keeps the pool size and so the sampler's index sequence; `scripts/scored_overlap.py` checks the result. Taking the overlapping stories out of the validation file instead (`scripts/make_clean_valid.py`) leaves the atypical stories, which are the harder ones: a scored block with a near-duplicate in the pool reads 1.27 at step 250, one without 1.42. |
| every absolute validation loss is flattering | the runs scored 128 validation blocks, the first 65k tokens of a 4.7M-token file. At step 250 the same model reads 1.11 on them and 1.46 on the next 384 blocks; at the end of training 0.88 against 1.29. Absolute losses in retrofit8/9 describe an unusually easy slice; contrasts between arms on it are within 0.002 of those on the rest of the file at equal tokens. Score at least 512 blocks (`--eval_blocks`). |
| 9 points of GSM8K accuracy missing | the 3072-token cap cut off 21% of the base model's traces, and a cut-off trace counts as wrong: 0.778 at 3072, 0.861 at 6144, 0.867 at 8192. Decode once to a generous cap and score at several; with greedy decoding the first k tokens do not depend on the cap. |
| a GSM8K evaluation that takes five hours per checkpoint | the in-process sampler moves the whole KV cache every step, about 155 tokens a second whatever the batch size. Export the model as a plain file, the block copied once per pass, and decode with vLLM: 1319 problems in 11 minutes. |
| 49 GB requested at the first decode step | the model applied the output projection to every prompt position; pass `logits_to_keep=1`. |
| MBPP pass rates that are really "ran without an error" | `eval_code.py` reads `test_list` with `literal_eval`, but the column already holds a list, so no tests were appended. Check a harness against the reference solutions before a model goes through it: 164/164, 247/257, 427/464. |
| the fine-tuned model answers in half the tokens and loses 12 points on HumanEval | 400 steps over 680 short traces from one benchmark's format. Scale the steps to the data, and keep a benchmark from outside the training format in the evaluation. |
| a GSM8K score missing for the control's last checkpoint | the evaluation queue started a minute after the export did and read before the file existed. Export inside the training run and evaluate after it exits. |
| `UnboundLocalError: local variable 'torch' referenced before assignment` | `import torch._dynamo` inside a function makes `torch` a local of that function. Import it under another name. |
| a compiled model that quietly falls back to eager | `set_depth` rebuilt the layer list at every evaluation, and the compiled graphs are keyed on it. Rebuild only when the depth changes, and print `torch._dynamo.utils.counters` at the end of the run. |
| step-0 losses differ by 0.0004 between the compiled and the eager path | the order of bfloat16 arithmetic. Compare arms compiled the same way, never an arm against a log from the other path. |
| three checkpoints with commonsense scores and no code scores | the audit was requeued onto a card whose training run had not finished, and vLLM could not start there; the run marked them done all the same. Mark a checkpoint done when its score file exists. |
| an effect of 0.003 whose interval excludes zero, and reverses | the paired bootstrap over 256 validation blocks measures which blocks were scored, not the seed or the optimizer. Here the seeds agreed to 0.0005 and the optimizer flipped the sign, and moved the control fifteen times further than the effect. Give every arm its own best settings before reading a loop effect. |
| the next queued job lands on a card whose evaluation is about to start | the queue took a card as free the moment its training run exited; the evaluation that follows the run claims its memory about 40 seconds later, and two queues polling the same cards both saw it free. One evaluation started on 0.15 of the card and could not fit its cache; one training run started under an evaluation that wanted 60% of the card. A card now counts as free only after 90 seconds below the threshold, and an evaluation gets at least 0.45 of a card. |
| a loop arm 0.007 ahead of the dense arm at equal tokens, in all three seeds | every arm had a cosine of its own length, 3086 steps for the loop and 3600 for the dense model, so at the equal-token step the loop arm was further down its schedule, 0.36 of peak against 0.49, and at lr 1e-4 that was worth more than the pass. The seeds agreed because they shared the schedule. Train the control on the other arm's schedule, or compare at the same fraction of it, before reading equal tokens. |

## What to try next

The gate experiments failed because supervised loss carries no signal for "how
many loops should this example get", and because fixed-depth training makes the
loop count unusable at any other depth. Both have known fixes:

1. **Train with a random loop count** so the model is depth-robust. This was
   verified on the synthetic task (L sampled 1..6, model usable at every depth)
   but never applied to a pretrained-LM retrofit.
2. **Choose the loop count with a bandit or GRPO**, rewarding `correct - lambda
   * loops`. With only a handful of actions this needs REINFORCE with a
   baseline, not token-level policy gradients. The pieces now exist:
   `code_bench.py` generates and runs tests, `eval_gsm_vllm.py` scores math in
   minutes, `retrofit2.py` builds the loop.

Three things sections 12-16 showed have to be fixed before a retrofit loop
could show anything on math or code:

3. **Math needs a benchmark with headroom.** The base model solves 86.7% of
   GSM8K at an 8192-token cap, so a gain of a point or two is invisible. A set
   the model fails half of would let a difference of a few points show.
4. **Code needs a fine-tuning that does not cost HumanEval.** 400 steps over
   849 traces from one format took 12 points off the dense arm. Fewer steps,
   traces from more than one source, or a benchmark-matched evaluation would
   each be worth trying before the loop is asked to improve on the result.
5. **Continued pretraining needs a corpus that keeps the answer format.**
   50M tokens of 80% web text took 0.073 off GSM8K in the corpus's own format
   and the chat format away entirely, the same in every arm (section 16). A
   maths share near a half, or a short format-recovery phase at the end, each
   cost one 500-step pre-check scored in both formats before a four-hour run.

6. **The from-scratch comparison needs to be repeated where it could matter.**
   Section 17 is 71M-113M parameters and 393M tokens of GSM8K-style word
   problems. A stack with a real depth requirement (OpenMathInstruct-2's MATH
   half, or code), a few hundred million parameters and more tokens, each arm
   at its own rate, would say whether the two thirds of a doubled stack that
   the second pass recovers here holds where the dense models are not this
   small.

Open question this repository narrows and cannot answer: whether looping pays
when the parameter budget, not the FLOP budget, is the binding constraint. At
71M-113M parameters on word problems it does (section 17): 12 layers run twice
recover two thirds of what 24 layers add. Whether that survives a model large
enough, on a task hard enough, that the extra pass has more to find is not
shown.

## Measured throughput (2026-12-02, node5)

One L40, the 32-pass loop stack of section 13, 512-token blocks, tokens a second:

| configuration | tok/s | note |
|---|---|---|
| fp32 weights, AdamW, grad ckpt, bs 8 (what the runs used) | 4,004-4,776 | the baseline |
| the same with torch.compile | 4,679 | +17% |
| no grad ckpt, bs 4, compile | 4,896 | +22% |
| bf16 weights, Adafactor, no ckpt, bs 8 | 5,227 | +12% |
| bf16 + Adafactor, grad ckpt, bs 32 | 4,538 | larger batch is slower per token |
| blocks 1024 x 4, or 2048 x 2 | 4,586, 4,462 | longer sequences do not help |
| two cards, DDP, bs 8 each | 3,916 | 0.94x: 6.8GB of gradients cost 1.1s a step |
| two cards, DDP, bs 16 each, bf16 | 7,275 | 1.61x: sync overlaps once each step is long enough |
| RTX 4090D, one card, bf16, bs 8 | 5,404 | as fast as an L40: the limit is memory bandwidth |
| two RTX 4090D, DDP | 550 | 0.10x: those cards have no peer-to-peer access |

So a single card is within about 20% of its ceiling, the loop's 32 weight
streams per token are the cost, and the only real lever is more cards, one arm
each.

The first and third rows are now in `retrofit2.py` (`--compile`, `--micro_bs 4`
with no `--grad_ckpt`), measured in the script itself on the same twelve steps
(`scripts/smoke_compile.sh`): 1.10 s a step for the old configuration, 0.80 s
compiled, with training losses within 0.0003 of each other and two graphs
compiled in all. It costs memory, 39.9 GB against 27 GB, which rules it out on
the 24 GB 4090Ds. Compilation changes the order of the floating-point
operations, so an arm is only compared with another compiled the same way;
run41 re-measures seed 0 under it.

## Files

```
loopgate.py      synthetic task, looped model, gates, curriculum, eval
retrofit2.py     middle-block loop retrofit of a pretrained LM
gsm8k.py         thinking-model fine-tune + generation eval
measure.py       pretrained baselines: BPB, MC accuracy, decode throughput
eval_mc.py       multiple-choice scoring by log-likelihood
figures.py       builds figures/ from results/
fig_identity.py  builds fig8 from the layer_identity logs
fig_windows.py   builds fig9 from the matched-window retrofit runs, against the dense arm on the loop's schedule or on its own
serve_status.py  read-only live status page over the jsonl logs
verify_stats.py  paired bootstrap over per-block validation losses
oracle_check.py  HumanEval harness check against the canonical solutions
decode_bench.py  decode throughput, cache handling for a repeated stack
gen_traces_fast.py  sample the model's own thinking traces (KV-cached loop)
sft_think.py     fine-tune on own traces, math or code; logs per-trace held-out loss, exports plain checkpoints
eval_gsm_vllm.py GSM8K on all 1319 problems with vLLM, one decode scored at several token caps
code_bench.py   HumanEval and MBPP: the model's own passing solutions, and pass@1, checked against reference solutions
eval_code.py    earlier pass@1 harness; its HumanEval half is sound, its MBPP half appends no tests
scripts/canonicalize.py  rewrite a checkpoint saved at any loop depth into base form
probe_loop.py     pass-by-pass readout of a looped synthetic model
probe_lm.py       loss and per-pass update size for 1-4 passes of a fine-tuned LM block
layer_identity.py is a layer's own weight / order / duplication needed? (ablate, twin, swap, move, dup)
scripts/identity_summary.py  condense those logs into the README numbers
scripts/window_compare.py  matched-width window comparison: 2:6, 5:9, 9:13 and 17:21 against dense
scripts/relay_runs.sh  copy a run directory from the training host to the status-page host via this Mac
scripts/contamination.py  replay a run's sampler and measure how much of the scored text it drew
scripts/decontaminate_pool.py  replace the training blocks that share a window with the scored text
scripts/scored_overlap.py  which scored blocks have a near-duplicate in a training pool
scripts/make_clean_valid.py  build a validation file with no text shared with the training file
scripts/math_compare.py  the five arms on GSM8K: held-out loss by trace, accuracy by problem, at each cap
scripts/code_compare.py  the five arms on HumanEval and MBPP: held-out loss by trace, pass@1 by problem
eval_gsm_pt.py   GSM8K in the pretraining corpus's own format, for checkpoints that have lost the chat format
scripts/mix_corpus.py  FineWeb with a share of orca-math, for continued pretraining
scripts/pretrain_compare.py  loop against control at equal steps and equal FLOPs, per seed, across seeds, by rate
scripts/probe_pass.py  what the second pass is worth to a trained looped checkpoint: score it with and without
scripts/diag_clip.py  the gates' share of the clipped gradient norm
scripts/smoke_compile.sh  the fast configuration against the old one on the same twelve steps
scripts/bench_decode.py  how long one decode step takes, by dtype and batch size
scratch_lm.py    from-scratch trainer: dense, looped, adjacent and block stacks at one parameter count (section 17)
scratch_eval.py  generated answers to held-out problems and to the GSM8K test set, with vLLM
scripts/math_pool.py  the training pool and the held-out problems for the from-scratch runs, split by problem
scripts/math_overlap.py  do the scored test problems appear in that pool
scripts/ood_problems.py  GSM-Plus, SVAMP and ASDiv in the same format, with a note of which of them are in the pool
scripts/eval_ood.sh  score every exported from-scratch checkpoint on those three sets
scripts/scratch_pool.py  the TinyStories version of the pool; built, and not trained on
scripts/scratch_compare.py  the from-scratch arms against each other: loss and accuracy, paired within a seed
scripts/gpu_queue.sh  run the jobs of a file as cards come free, and score each checkpoint on its card
fig_scratch.py   builds fig10 from the from-scratch logs
fig_params.py    builds fig11: loss against parameters, the dense models as a curve and the loops below it
scripts/         run launchers and log analysers
results/         raw jsonl and per-item scores (loopgate/, retrofit*/, qwen3/, gsm8k/, gsm8k3/, code2/, measure.jsonl,
                 pretrain1/, gatein1/, rep4090/, rep_l40/, lr_l40/ and mech_l40/ for section 16, pretrain_damage/ for its cost table,
                 retrofit11/ for section 13's dense arm on the loop's schedule, math_scratch/, math_scratch/eval/ and
                 math_scratch/problems/ for section 17);
                 results/identity/ has the layer scans, results/gsm8k3/eval, results/code2/exp/eval and
                 results/pretrain1/eval/pt the per-problem results
```

Reproduce a figure:

```bash
python3 figures.py results figures
```

Run a synthetic experiment (one GPU, about 10 minutes):

```bash
python3 loopgate.py --variant loop_fixed --rope --hops_schedule --L_ge_hops \
  --hops_max_train 4 --fixed_L 6 --aux_mode last --d 256 --ffn 1024 --heads 8 \
  --steps 24000 --tag my_run
```

## References

- Saunshi et al., *Reasoning with Latent Thoughts: On the Power of Looped Transformers*, ICLR 2025, arXiv:2502.17416
- Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent-Depth Approach*, arXiv:2502.05171
- Zhu et al., *Scaling Latent Reasoning via Looped Language Models* (Ouro), arXiv:2510.25741
- Bae et al., *Relaxed Recursive Transformers*, ICLR 2025, arXiv:2410.20672
- Li et al., *InfiLoop*, arXiv:2610.11570
- *Matched or Not? A Compute-Accounted Review of Looped Language Models*, zenodo.org/records/23245561
