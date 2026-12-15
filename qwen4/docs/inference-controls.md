# Experimental Qwen4 inference controls

These switches target the single-GPU text server in `MODE=conc` with `HOST_KV=0`.
Use a fresh installation of the patched wheel. All three features are off by default.

## Separate reasoning and answer temperatures

```bash
HQ_THINK_TEMP=1.0 HQ_ANSWER_TEMP=0.4 bash qwen4/serve.sh
```

Set both temperatures in [0, 2]. They replace the request temperature for requests
that enable sampling. An explicit greedy request stays greedy. The last Qwen4
thinking delimiter in the prompt initializes the phase for each request. After
the closing delimiter the next token uses the answer temperature. Plain prompts
start in answer mode. This does not enable thinking or change the token budget.
The sampler tracks phase changes on the GPU. A zero phase temperature uses
greedy selection for that phase.

## Routed expert count and adaptive α

```bash
HQ_EXPERTS=6 HQ_ADAPTIVE_ALPHA=1 bash qwen4/serve.sh
```

The model normally selects eight routed experts. Set `HQ_EXPERTS` to change the
count and leave expert sharing disabled. To compare against uncalibrated routing,
keep the same count and set `HQ_ADAPTIVE_ALPHA=0`.

[Token-wise calibration](https://github.com/sgl-project/sglang/issues/57122)
multiplies normalized top-r weights by the softmax mass of the top r divided by
the mass of the top eight. This leaves the shared expert alone. At eight the
calibration is an identity and skips the extra reduction.

## Learned middle-layer loop

Download the [gated workspace](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B)
once. Use the full sidecar with per-pass gates.

```bash
hf download rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B loop_sidecar.safetensors \
  --revision ca472ca03b3ce3028adb041d2e768bde036cde47 --local-dir adapters
HQ_LOOP=auto HQ_LOOP_SIDECAR="$PWD/adapters/loop_sidecar.safetensors" bash qwen4/serve.sh
```

`HQ_LOOP=1` is the original model. Values 2 and 3 set a fixed pass count.
The adaptive mode selects each row's output after one to three passes through
layers 12–27. It measures disagreement among four normalized hidden streams at
layer 27, with exit thresholds 2.536153 and 2.607781. The learned entry mixes
the core input and previous exit. Additional mixers run before layers 15, 19,
23 and 27. During graph replay the whole batch runs all three passes.
A GPU mask selects each row’s exit independently. Outside capture and replay,
the loop can stop when every row has exited.

The loop saves the incoming and first-pass core caches,
including convolution, recurrent state, quantization scales and attention
indices. Extra passes start from the incoming state. Only the first pass
persists. Snapshot memory and copy time grow with the allocated cache pool.
Start with the loop defaults of four sequences and 320 MB of GPU cache.
Do not assume a long-context allocation from the base server will fit.

## RTX 3090 benchmark

The [published checkpoint](https://huggingface.co/syvai/Qwen4-35B-A3B-HyperQwen)
ran on one 24 GB RTX 3090 with NVFP4 KV. Each row summarizes three warm
rounds with four concurrent requests. All rates are aggregate tokens per second.

![Median decode throughput and three-run ranges](controls-3090.svg)

| Configuration | Median decode tok/s | Decode range | Median overall tok/s |
|---|---:|---:|---:|
| Default · 8 experts | 485.7 | 484.0–486.3 | 470.7 |
| 8 experts + adaptive α | 482.0 | 481.7–484.4 | 467.9 |
| Phase temperatures | 482.3 | 482.3–486.4 | 467.7 |
| 6 experts | 523.4 | 518.3–525.0 | 505.1 |
| 6 experts + adaptive α | 468.7 | 468.4–469.6 | 454.7 |
| 16 experts | 375.8 | 375.7–377.0 | 368.5 |
| 16 experts + adaptive α | 345.8 | 344.0–346.0 | 340.0 |
| Eager · 8 experts | 37.9 | 35.9–41.1 | 37.6 |
| Adaptive loop | 212.8 | 212.4–213.3 | 208.5 |
| Three passes | 213.0 | 212.8–213.0 | 209.0 |
| All three controls | 205.9 | 205.7–206.2 | 202.3 |

At eight experts adaptive α is an identity. Its 482.0 tok/s and the default
485.7 tok/s have overlapping three-run ranges. With six experts calibration
changes the routed weights and adds a reduction (468.7 versus 523.4 tok/s).

With 16 experts the median was 375.8 tok/s without calibration and 345.8 tok/s with adaptive α. Both runs use all 16 selected experts per token. Visible answers appeared in 4 of 12 requests without calibration and 0 of 12 with it. Adaptive α changes their weights while keeping the count fixed.

The sampler tracks temperatures on the GPU (482.3 tok/s). Graph replay runs
all three passes even when some rows exit early, so adaptive and fixed loops
have similar costs (212.8 and 213.0 tok/s). Only the eager baseline disables
CUDA graphs. Both the six-expert run without calibration and the combined
run spent the entire budget on reasoning in all twelve requests per setting.
This short test establishes neither answer quality nor long-context capacity.
Outputs can vary across runs even with fixed seeds.

The benchmark measures throughput, including reasoning tokens. It does not
score answers. Only two of the twelve baseline requests returned visible
answer text before the 256-token limit.

Run the server once per configuration. Start with the following environment
and add the switches above before launching the server.

```bash
export MODE=conc SEQS=4 MML=4096 KV=nvfp4 KVM=320000000 HOST_KV=0
export HQ_LM_SCREEN=0 HQ_MOE_SHARE=0 WARMUP=0
bash qwen4/serve.sh --max-num-batched-tokens 512
```

From a second terminal, run `python qwen4/bench/controls.py`. The client sends
four fixed prompts concurrently with low reasoning, temperature 0.7, top-k 20,
top-p 0.8 and a fixed seed per prompt. A 32-token warmup precedes three
256-token rounds. Decode throughput divides 1,020 tokens by elapsed time from
the earliest nonempty reasoning or answer delta to the last stream closing.
Overall throughput counts all 1,024 tokens from the earliest request start.
Loop rows include the cost of cache snapshots and repeated layers.

Run `python qwen4/bench/test_controls.py` in the patched environment for the
numerical, request-state and cache tests.

The chart uses these overrides on top of the common environment. Every
loop run also sets `HQ_LOOP_SIDECAR` to the pinned file above.

| Configuration | Overrides |
|---|---|
| Default | None |
| Eight experts with adaptive α | `HQ_ADAPTIVE_ALPHA=1` |
| Phase temperatures | `HQ_THINK_TEMP=1 HQ_ANSWER_TEMP=0.4` |
| Six experts | `HQ_EXPERTS=6` |
| Six experts with adaptive α | `HQ_EXPERTS=6 HQ_ADAPTIVE_ALPHA=1` |
| 16 experts | `HQ_EXPERTS=16` |
| 16 experts with adaptive α | `HQ_EXPERTS=16 HQ_ADAPTIVE_ALPHA=1` |
| Eager baseline | Append `--enforce-eager` to the default launch command |
| Adaptive loop | `HQ_LOOP=auto` |
| Three passes | `HQ_LOOP=3` |
| All three controls | `HQ_THINK_TEMP=1 HQ_ANSWER_TEMP=0.4 HQ_EXPERTS=6 HQ_ADAPTIVE_ALPHA=1 HQ_LOOP=auto` |
