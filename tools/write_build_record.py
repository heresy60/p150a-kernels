"""Called last by tools/build.sh. Records in _build.json what the two libraries were built from: write_build_record.py <folder> <wheel names...>"""
import hashlib
import json
import os
import subprocess
import sys

folder, wheels = sys.argv[1], [w.replace(".dist-info", "") for w in sys.argv[2:]]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


commit = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=12"], capture_output=True, text=True).stdout.strip()
kernels = {f: sha(f"{folder}/kernels/{f}") for f in sorted(os.listdir(folder + "/kernels"))}
record = {"commit": commit or None, "built_with": wheels, "common": sha(folder + "/libp150a_kernels.so"), "library": sha(folder + "/_p150a.so"), "kernels": kernels}
with open(folder + "/_build.json", "w") as f:
    json.dump(record, f, indent=1)
print("BUILD ok, common", record["common"][:12], "binding", record["library"][:12], "source", commit, "device kernels", len(kernels))
