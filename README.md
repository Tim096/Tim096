I'm a compiler and LLM inference engineer. I have commit access in LLVM/MLIR and work mostly on `arith`, `vector`, `APFloat`, and GPU decoding kernels in Triton. Before this I wrote the TVM BYOC compiler for an NPU startup (Tranxform); before that I was at TSMC.

`triton-decode` ([repo](https://github.com/Tim096/triton-decode)): Triton + CUDA Graph LLM decoding engine for Hugging Face models (no model code edits, 911 tests). Split-KV FP16/INT8/INT4-g32 caches (1.54x faster than `llama.cpp` at 12K ctx on RTX 3070; 24K in 3.85 GB), paged INT8 batching (1,511 tok/s), continuous batching with chunked prefill & preemption, and lossless speculative decoding (2.24x).

LLVM: 18 PRs merged, 5 open, 53 reviews. [PRs](https://github.com/llvm/llvm-project/pulls?q=is%3Apr+author%3ATim096) / [reviews](https://github.com/llvm/llvm-project/pulls?q=is%3Apr+reviewed-by%3ATim096+-author%3ATim096)

Some of the things I fixed:

- [#214919](https://github.com/llvm/llvm-project/pull/214919) APFloat: a `Float8E8M0FNU` NaN came out of `convert` as Inf.
- [#216056](https://github.com/llvm/llvm-project/pull/216056) APFloat: `convert` didn't report a sign or a zero the target format can't hold. MLIR folded `truncf -2.0 to f8E8M0FNU` and crashed printing it.
- [#215123](https://github.com/llvm/llvm-project/pull/215123) arith: constant folders for `scaling_extf` / `scaling_truncf`, tested on every input pair.
- [#214637](https://github.com/llvm/llvm-project/pull/214637) arith: `ceildivsi` didn't fold with an `INT_MIN` operand.
- [#221293](https://github.com/llvm/llvm-project/pull/221293) linalg: `insert_slice` vectorization ignored strides. Stride 3 landed in rows 0 and 1.
- [#221307](https://github.com/llvm/llvm-project/pull/221307) VectorToSCF: transfer ops inside `vector.mask` broke the pass.
- [#221248](https://github.com/llvm/llvm-project/pull/221248) vector-to-gpu: transposed `transfer_write` to a transposed MMA store.
- [#221308](https://github.com/llvm/llvm-project/pull/221308) AMDGPU: the masked load lowering dropped `alignment`, so an `align 16` load became `align 2`.
- [#221385](https://github.com/llvm/llvm-project/pull/221385) vector: unrolling or narrowing a `vector.load` dropped `alignment` and `nontemporal`. The alignment is now recomputed from the offset.
- [#221384](https://github.com/llvm/llvm-project/pull/221384) complex: `(a - b) + b -> a` and `exp(log(a)) -> a` folded without fast-math.

tseng.tim096@gmail.com / [LinkedIn](https://www.linkedin.com/in/tim-tseng-a28246264/) / Hsinchu, Taiwan
