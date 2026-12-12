#!/usr/bin/env python3
import re, subprocess, os, sys
os.chdir("/tmp/regen027")
OUT = "/tmp/newpatches"
os.makedirs(OUT, exist_ok=True)
trees = {}
order = []
for line in open("/tmp/regen_states/trees.txt"):
    line = line.strip()
    if not line:
        continue
    if line.startswith("BASE "):
        trees["BASE"] = line.split()[1]
        order.append("BASE")
    else:
        name = line.split()[0]
        m = re.search(r"tree=([0-9a-f]{40})", line)
        trees[name] = m.group(1)
        order.append(name)

def diff(a, b, *paths):
    cmd = ["git", "diff", "--no-color", a, b]
    if paths:
        cmd += ["--"] + list(paths)
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout

prev = trees["BASE"]
patches = [n for n in order if n != "BASE"]
for name in patches:
    open(f"{OUT}/{name}", "w").write(diff(prev, trees[name]))
    prev = trees[name]
tree13 = prev
treeC = subprocess.run(["git", "write-tree"], capture_output=True, text=True, check=True).stdout.strip()
open(f"{OUT}/0014-ggml-0270-cuda-repoint.patch", "w").write(diff(tree13, treeC, "src/ggml-cuda"))
open(f"{OUT}/0015-ggml-0270-vulkan-repoint.patch", "w").write(diff(tree13, treeC, "src/ggml-vulkan"))
full = diff(tree13, treeC)
joined = open(f"{OUT}/0014-ggml-0270-cuda-repoint.patch").read() + open(f"{OUT}/0015-ggml-0270-vulkan-repoint.patch").read()
print("full_delta_lines", len(full.splitlines()), "joined_lines", len(joined.splitlines()))
print("identical:", full == joined)
for n in sorted(os.listdir(OUT)):
    p = os.path.join(OUT, n)
    print(f"{os.path.getsize(p):8d}  {n}")
