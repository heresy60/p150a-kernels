"""Basic test cases. Only shapes and formats; the tensors are made from a seed."""
import torch

DT = {"bf16": torch.bfloat16, "fp32": torch.float32}
DEFAULT = {"schema": 1, "seed": 150, "cases": [
    {"op": "tile_map_gemm", "leading": [2, 48], "ks": [64, 96, 32], "n": 128, "map": "concat", "dtype": "bf16"},
    {"op": "tile_map_gemm", "b": 2, "h": 3, "t": 33, "d": 64, "n": 96, "map": "head_merge", "dtype": "bf16"},
    {"op": "sum_gemm", "leading": [2, 48], "ks": [384, 256], "n": 160, "dtype": "bf16"},
    {"op": "multi_gemm", "leading": [2, 48], "k": 128, "ns": [96, 32, 64], "dtype": "bf16"},
    {"op": "lokr", "name": "direct8", "leading": [65], "a": [8, 8], "b": [96, 128], "order": "b_first", "scale": -0.5, "train": True, "dtype": "fp32"},
    {"op": "lokr_fused", "base": "direct8", "transport": "mcast", "direction": "backward", "consumers": 2},
    {"op": "lora_up_bwd", "leading": [2, 48], "n": 192, "rank": 16, "scale": 0.5, "dtype": "fp32"}]}
