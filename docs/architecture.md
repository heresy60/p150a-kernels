# Design

English | [한국어](architecture.ko.md)

## Layout

| Path | Purpose |
|---|---|
| `python/p150a_kernels/ops/` | Kernel calls: `gemm` (matrix multiplications), `lokr`, `lora`, `elementwise`, `norm` (RMSNorm on bf16, RMSNorm with rotary embedding), `attention` (accurate backward), `attention_ring` (attention backward on rings of cores), `retile` (tiles into another shape and format), `addcast` (bf16 + fp32), `rotate` (rotary embedding) |
| `python/p150a_kernels/autograd/` | Gradients: what is saved and in which order it is differentiated. `kept` holds layers that keep forward outputs to skip recomputation, `cut` the slice that drops leading tokens |
| `python/p150a_kernels/backends/` | `registry.py` selects a backend. `kohakutt/` holds all Python that touches Kohaku-TT, and the build output |
| `python/p150a_kernels/reference/` | Reference formulas, test cases and pass criteria, written with torch only |
| `python/p150a_kernels/runtime/` | The way into the C++ library (`launch`), automatic selection (`auto`), measuring of layouts (`tune`) and records (`stats`) |
| `python/p150a_kernels/precision/`, `benchmarking/` | Bitwise comparison of run records, measurement schedules |
| `python/p150a_kernels/config.py`, `configs/hardware/` | Tile sizes and fidelity names, and the measured layouts per chip and core grid, which the build puts into the C++ library |
| `cpp/include/p150a/`, `cpp/core/`, `cpp/primitives/` | Host code and device headers shared by the kernels |
| `cpp/ops/{attention,gemm,lokr,lora,elementwise,tiles}/` | Host code per family, device code in `kernels/` |
| `cpp/bindings/kohakutt/` | All C++ that touches Kohaku-TT or torch: registration of torch operations and programs, pass-through of bfp8 inputs |
| `tests/`, `benchmarks/`, `examples/`, `tools/` | Tests, kernel benchmarks and plan search, examples, build and run scripts |

## What happens in a call
1. `ops/` hands the tensors and options to the C++ library. It only decides what belongs to PyTorch or to the backend, for example how a weight is stored and what `mode` means.
2. The C++ library makes a request from them (`requests.hpp`) and checks shapes, formats and fidelity. Then it lays out the work: cores, blocks and buffers. Matrix multiplications use a measured layout if there is one for the size. The fused LoKr backward takes the layout with the lowest estimated cost, which includes data that must be read from DRAM again when L1 is too small to keep it. The attention backward looks for rings of cores. If nothing fits the core grid or L1, the call ends with `Unsupported` and nothing is queued. The answer for a request is remembered, so all this happens once per size.
3. The plan builds the program. The same program is reused from the program cache.
4. The device kernels read tiles from DRAM, calculate and write the result. One core per row or column reads an input and multicasts it to the others. The attention rings use no multicast: every core passes packets on to the next one.

## Multicasts
A documented hardware bug of Blackhole can stop the NoC: a multicast that reserves its path can lose a piece if a router more than two places away refuses the reservation because of another multicast (tt-isa-documentation, `NOC_CMD_PATH_RESERVE`). Up to version 0.3.2 `lokr_fused` could run into this in two ways. The paths of two groups of cores could cross, and a core started its next multicast before the last one was acknowledged. Version 0.4.0 changes both:

- Before every multicast a core waits until its earlier writes are acknowledged. This holds for `lokr_fused`, the matrix multiplications and the W1 gradient of LoKr.
- The pieces of a block and the signal that announces them are sent as one linked transfer, so the signal cannot arrive before the data.
- In `lokr_fused` only the core in the bottom row of a group sends, so that no path leaves its group. The paths of the other kernels never crossed.

The code of the first two is in one place, `cpp/primitives/noc.hpp`. `tests/run.sh cpu` fails if a kernel writes a multicast of its own.

We could not tell which of the two caused the stops: each change on its own also ran 441,000 calls without one.

**The stops.** Up to version 0.3.2 the card could stop responding during LoKr training (`device timeout in fetch queue wait`), and then needed a reset. We saw this three times in Krea 2 LoKr training at 512x512, in steps 19, 20 and 747. The third time we read the state of the cores: all of them were in `lokr_fused`, and three of its multicasts were stuck. So the bug above is the likely cause, but this is not proven. In a test that only repeats this backward, the old kernel stopped once in about 197,000 calls, and the fixed one ran 1,401,000 calls without a stop. As the old kernel stopped only once, there is still a chance of about 12% that this was luck (calculated).

## Precision rules
- The matrix products and the LoRA and LoKr kernels run in the math fidelity in which a stock operation would run at that moment (`KTT_FIDELITY`, `kohakutt.numerics`, HiFi2 by default, fp32 accumulation). They read it when a program is queued, so a backward, and the recomputation of a checkpoint inside it, take the setting that holds where `backward()` is called. A `fidelity=` argument goes before the setting. A fidelity that the tests do not cover raises `Unsupported` (the table is in `cpp/core/checks.cpp`).
- The ordinary attention ring (`attention_ring.ordinary`) runs in the fidelity of its forward, which `attention_ring.rows(lse)` stores. Asking for another one is a `ValueError`. The precise ring and dB of `lora_up_bwd_separate` are always in HiFi4.
- Values are rounded at the same places as in the stock operations. `gated_add` with `way=1` rounds the sum once instead of twice, like a CPU.
- A different K block (`kb`) changes the order of summation and therefore the last digits. `auto` compares the bits with the stock operation once per shape, keeps the `kb` that matches, and uses the stock operation if none does.
- Kernels that cannot be bit-identical (dW1 and dW2 of `LoKrTile`, `lora_up_bwd`, `attention_backward`) are tested against fp64: their error must not exceed that of the stock operations.

## Check of LoKr sizes
The best K blocks and LoKr kernels depend on the size. The Python package finds them by itself (`autograd/lokr_sizes.py`).

- The first time a size is met (w1, w2, token count and fidelity), it is compared once with the stock operations on random values. This takes 1 to 10 seconds. The result is stored in `~/.cache/p150a_kernels/` and used again only with the same backend, TT-Metal version, chip and kernels.
- y and dX must have the same bits even before rounding to bf16. The errors of dW1 and dW2 against fp64 may be at most 2% above those of the stock operations. If the stock block does not fit in L1, or in HiFi4, where the bits differ, the error decides instead.
- `mcast=True` and `base=` only take effect where they are faster.
- `Unsupported` is raised if a side of w1 is over 16, if a side of w2 is not a multiple of 32, or if a size does not pass. The caller should then run the stock operation. Some token counts do not fit in L1 with the stock operation: `autograd.lokr_sizes.stock_piece` returns how many tokens it can take at once.
- Sizes for models of width 3072, 3840, 4096, 4608 and 6144 with factor 4, 8 and 16 are already in `configs/lokr/`.
- `P150A_LOKR_SIZES=known` turns the check off.

## Backend boundary
- The kernels do not depend on one backend. Code that depends on Kohaku-TT is only in `cpp/bindings/kohakutt/` and `python/p150a_kernels/backends/kohakutt/`.
- `tools/build.sh` makes two libraries. `libp150a_kernels.so` holds the shared C++ code (`cpp/core/`, `cpp/ops/`) and links to TT-Metal and TT-NN, but not to `_ktt_native.so` or torch. `_p150a.so` is the Kohaku-TT binding and loads the first one. Another backend needs its own binding. It takes the plan of a request from `plan()`, makes the outputs and queues the program that `Plan::build` returns.
- `tests/run.sh cpu` fails if the code in `cpp/core/`, `cpp/ops/`, `cpp/include/` or `cpp/primitives/` names kohaku, ktt or torch. Comments may name them.
- Shared Python code only uses a fixed set of names of the module that `registry.backend()` returns. They are listed at the top of `backends/kohakutt/__init__.py`, and `tests/run.sh cpu` checks that the list is complete. Whether a tensor is on the card is asked with `launch.on_card`, because the device type is called `tt` only in Kohaku-TT.
- Whether a kernel gives the same bits as a stock operation is a question for the backend. The answers for Kohaku-TT are in `backends/kohakutt/stock.py`: the sizes at which `modulate` and `scale_bwd` are refused because the stock operations add in another order, the way of each element-wise formula, and the LoKr sizes of Krea 2 that were checked by hand. The common library takes every size it can calculate. At the refused sizes the errors against fp64 are the same as those of the stock operations (`tests/card/card_small.py`).
- The backend is chosen once, on first use (`P150A_KERNELS_BACKEND`, default `kohakutt`). An unknown name is an error. There is no silent fallback to another backend or to the CPU.
- The shared C++ code uses TT-Metal and TT-NN types. The same binary only runs with the TT-NN it was built against.
- To read bfp8 weights without unpacking them, one kohakutt function is redirected inside the current process. This is only enabled for the verified build.

## Without Kohaku-TT
The common library also runs on its own, from C++ with TT-NN and TT-Metal v0.81.1, without Kohaku-TT, torch or Python.

- `tools/install.sh wheel FOLDER` makes a folder with the headers `include/p150a/` and `lib/libp150a_kernels.so`, with the device kernels next to it. The folder can be moved. `tests/cpp/consumer/` is a project that uses nothing else of this repository.
- `wheel` links to the TT-NN inside the wheel of Kohaku-TT. Give the folder that `tools/fetch_tt_metal.sh` prints instead to build against the official packages of TT-Metal. The library has to be built against the TT-NN it runs with. The official packages need Open MPI and hwloc (`libopenmpi3t64` and `libhwloc15` in Ubuntu). TT-Metal starts MPI even for a single process, which then looks for the program `orted`. Set `OMPI_MCA_ess_singleton_isolated=1`, or install `openmpi-bin`. We tested the setting.
- Such a project compiles with `-std=c++20 -DFMT_HEADER_ONLY=1 -DSPDLOG_FMT_EXTERNAL` and three include folders: `include/` of the installed folder, `usr/include` of the official packages, and nlohmann/json, which those packages do not contain (`nlohmann-json3-dev` in Ubuntu). It links `libp150a_kernels.so`, `_ttnncpp.so`, `libtt_metal.so` and `libtt_stl.so`. `tests/cpp/consumer/run.sh` has the whole command. The wheel contains no headers: with it, take those of the same TT-Metal version from elsewhere, here `tools/fetch_headers.sh`.
- A call has three steps. A request (`requests.hpp`) says what is wanted. `plan()` checks it and lays out the work, and needs no device. `run()` (`run.hpp`) makes the outputs and starts the program with `ttnn::generic_op`.
- A request that a kernel cannot do throws `p150a::Unsupported`, so that the caller can take another way. A call that is wrong in itself throws `p150a::BadCall`.
- All 14 kernels work like this. `run.hpp` has one function for each that does the three steps in one call. [Forward and backward](forward-backward.md) says which call computes which gradient.
- The Python package goes through the same requests, so both get the same checks, layouts and values. `tests/cpp/record_calls.py` records calls of all 14 kernels through Kohaku-TT, and `tests/cpp/replay.cpp` gets the same bits with the functions of `run.hpp` on the card.
- `P150A_TUNED=0` turns the measured layouts off, here as in Python. The library looks at it once, when it is loaded.
- `run()` does not wait, like every TT-NN operation. Tested with one card, one command queue, tensors in DRAM (interleaved, 32x32 tiles), the program cache on and off, 50 calls waiting in the queue, inputs released before the card had read them, and the card closed and opened again.
- `tests/run.sh cpp` runs these tests without a card, on Tenstorrent's simulator ttsim. The simulator cannot run the attention rings, so they are only tested on the card (`tests/run.sh card`).

## Language of the kernels
New kernels are written in C++ only: host code in `cpp/ops/<family>/`, device code in its `kernels/` folder. The kernel DSL of Kohaku-TT is not used, because a DSL kernel runs only on that backend. The DSL version of `norm_rotate`, from before its port, stays in `tests/card/norm_rotate_dsl.py` for the comparison in `card_norm_rotate_dsl.py`.

## Porting to another card
1. Measure how much L1 a program may use on the new chip and add it to `budget_for` in `cpp/include/p150a/types.hpp`. Until then the kernels refuse the chip. The name of the chip, the grid and the core coordinates are read from the device. The budget is a fixed number: every plan is made with it, so the same shape always gets the same plan and the same values.
2. Measure plans with `benchmarks/tune_gemm.py` and `tune_lokr.py` and store them in `configs/hardware/<chip>/`. The next build puts them into the library. Without a record the automatic layout is used: same values, possibly slower.
3. LoKr sizes are checked again by themselves on a new card (`autograd/lokr_sizes.py`). The rule made by hand for Krea 2 with factor 8 (`backends/kohakutt/stock.py`) is only used with the chip, the Kohaku-TT and the TT-Metal it was checked with. Anywhere else these sizes are checked like the others.
   After a change of the LoKr kernels on the same card, the sizes in `configs/lokr/` have to be confirmed again: build, then run `tests/card/card_lokr_sizes.py shipped --stamp`. `tests/run.sh cpu` fails until this is done.
4. The constants that rank the layouts of the fused LoKr backward (`cpp/ops/lokr/lokr_fused.cpp`) were fitted on this card. They only affect the speed. `benchmarks/sweep_fused.py` shows whether the automatic layout is still the fastest.
5. Run `tests/card/card_elementwise.py` first. The element-wise kernels reproduce the rounding of this card.
