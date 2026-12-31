# TT-Crank backend: not supported yet

English | [한국어](README.ko.md)

There is no implementation in this folder. `P150A_KERNELS_BACKEND=tt_crank` ends with an error. TT-Crank is not needed for installing or testing.

Before starting, these points have to be decided or shown:

1. **Pin the versions.** The tt-mlir commit and the PyTorch version, runtime and card generation it supports. Start in a separate virtual environment and a separate process (the backend is never switched inside a process). First check whether the official operations already do the job. Add `cpp/bindings/tt_crank/` only if there is a real API for inserting custom device programs.
2. **Start with one small operation** that has a reference in `reference/`. Check tensor ownership and addresses, storage formats and padding, queue order, buffer lifetime, synchronization and error reporting. Do not list a combination as supported before bfp8 storage and fp32 gradients are checked.
3. **Report four paths separately:** eager forward, eager backward, compiled forward, compiled backward. A registered operation does not mean that the compiled path uses it. Check for graph breaks, CPU fallbacks and decompositions, and which device program really ran.
4. **The goal is the same calls and the same test data.** If TT-Crank gives the same values with its own operations, that counts as an implementation to compare with. Whether the present kernels can be reused is decided after a check on the card.

What a backend module must provide is listed at the top of `backends/kohakutt/__init__.py`: `DEVICE_TYPE` (the `torch.device` type of its tensors), `library`, `device`, `card`, `grid`, `fidelity`, `numerics`, `synchronize`, `may_fail`, `no_room`, `settings`, `storage_format`, `version`, `metal_version`, `build`, `build_id`, `linear_backward`, `ELEMENTWISE_WAY`, `other_bits` and `lokr_by_hand`. The last three describe the stock operations of the backend (`backends/kohakutt/stock.py` is the example). When it exists, add its name to `KNOWN` in `backends/registry.py`.

References: [TT-Crank README](https://github.com/tenstorrent/tt-mlir/blob/main/tt-crank/README.md), [tt-mlir PR 9349](https://github.com/tenstorrent/tt-mlir/pull/9349) (connects the eager and the compiled path separately).
