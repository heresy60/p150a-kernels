"""Basic test cases. Only shapes and formats; the tensors are made from a seed."""
import torch

DT = {"bf16": torch.bfloat16, "fp32": torch.float32}
DEFAULT = {"schema": 1, "seed": 150, "cases": [
    {"id": 16, "leading": [2, 48], "ks": [64, 96, 32], "n": 128, "map": "concat", "dtype": "bf16"},
    {"id": 16, "b": 2, "h": 3, "t": 33, "d": 64, "n": 96, "map": "head_merge", "dtype": "bf16"},
    {"id": 1, "leading": [2, 48], "ks": [384, 256], "n": 160, "dtype": "bf16"},
    {"id": 19, "leading": [2, 48], "k": 128, "ns": [96, 32, 64], "dtype": "bf16"},
    {"id": 3, "name": "direct8", "leading": [65], "a": [8, 8], "b": [96, 128], "order": "b_first", "scale": -0.5, "train": True, "dtype": "fp32"},
    {"id": 13, "base": "direct8", "transport": "mcast", "direction": "backward", "consumers": 2},
    {"id": 5, "leading": [2, 48], "n": 192, "rank": 16, "scale": 0.5, "dtype": "fp32"}]}
