#!/usr/bin/env python3
import os, subprocess, time, json, statistics
ROOT = "/home/asher/develop/code/dl/MultiViewRecon"
RAW = os.path.join(ROOT, "benchmarks/results/cpu_moge_direct_2026-12-15/raw")
os.makedirs(RAW, exist_ok=True)
CLI = os.path.join(ROOT, "build-cpu/bin/vggt-cli")

def quiet():
    for _ in range(120):
        l = float(open('/proc/loadavg').read().split()[0])
        if l <= 4.0:
            return l
        time.sleep(2)
    return float(open('/proc/loadavg').read().split()[0])

def run_cpp(model, tag, extra_env=None, warmup=1, repeats=5):
    env = dict(os.environ)
    env.pop("MAPGGML_NO_CPU_CONV_DIRECT", None)
    env.pop("MAPGGML_CPU_PERF_LOGGER", None)
    if extra_env:
        env.update(extra_env)
    l = quiet()
    pref = os.path.join(RAW, tag)
    cmd = [CLI, "--model", os.path.join(ROOT, "models/gguf", model),
           "--bin", "/tmp/frames518_s1.bin", "--H", "518", "--W", "518",
           "--S", "1", "--out-prefix", pref, "--timing",
           "--warmup", str(warmup), "--repeats", str(repeats)]
    with open(pref + ".log", "w") as f:
        subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    m = json.load(open(pref + ".meta.json"))["timing_ms"]
    it = m["iterations_ms"]
    return dict(load=l, p50=m["inference_p50"], min=min(it), mean=m["inference_mean"])

def run_torch(arch, tag, warmup=1, repeats=5):
    l = quiet()
    out = os.path.join(RAW, tag + ".json")
    if arch == "moge2":
        cmd = ["python3", os.path.join(ROOT, "scripts/bench_torch_moge2.py"),
               "--device", "cpu", "--warmup", str(warmup),
               "--repeats", str(repeats), "--out", out]
    else:
        cmd = ["python3", os.path.join(ROOT, "scripts/bench_torch_moge3.py"), out,
               "--device", "cpu", "--warmup", str(warmup),
               "--repeats", str(repeats)]
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    r = json.load(open(out))
    return dict(load=l, p50=r["infer_ms_p50"], min=r["infer_ms_min"],
                mean=r["infer_ms_mean"])

res = {}
for arch in ["moge2", "moge3"]:
    gguf = f"{arch}-f16.gguf"
    for rnd in range(1, 3):
        arms = [("torch", None), ("cpp", {}), ("cpp_old", {"MAPGGML_NO_CPU_CONV_DIRECT": "1"})]
        if rnd == 2:
            arms = arms[::-1]
        for name, env in arms:
            tag = f"{arch}_{name}_r{rnd}"
            if name == "torch":
                d = run_torch(arch, tag)
            else:
                d = run_cpp(gguf, tag, env)
            res[tag] = d
            print(tag, {k: round(v, 2) for k, v in d.items()}, flush=True)
    # one q8_0 reference arm
    d = run_cpp(f"{arch}-q8_0.gguf", f"{arch}_q8_0_r1", None)
    res[f"{arch}_q8_0_r1"] = d
    print(f"{arch}_q8_0_r1", {k: round(v, 2) for k, v in d.items()}, flush=True)
json.dump(res, open(os.path.join(RAW, "matched_results.json"), "w"), indent=1)

for arch in ["moge2", "moge3"]:
    print("=== summary", arch)
    for name in ["torch", "cpp", "cpp_old"]:
        rows = [res[f"{arch}_{name}_r{r}"] for r in (1, 2)]
        print(name, "p50", [round(x["p50"], 2) for x in rows],
              "min", [round(x["min"], 2) for x in rows],
              "mean_p50", round(statistics.mean(x["p50"] for x in rows), 2))
    t = statistics.mean(res[f"{arch}_torch_r{r}"]["p50"] for r in (1, 2))
    c = statistics.mean(res[f"{arch}_cpp_r{r}"]["p50"] for r in (1, 2))
    print("cpp/torch p50 ratio", round(c / t, 4), "speedup", round(t / c, 4))
    print("q8_0 cpp", {k: round(v, 2) for k, v in res[f"{arch}_q8_0_r1"].items()})
