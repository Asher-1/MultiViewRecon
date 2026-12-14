#!/usr/bin/env bash
# Precision evidence for lever 2: md5 of every VALID arm/round output of the
# quiet acceptance session (raw/). Writes logs/md5_outputs.txt.
#
# Only arms that raw/arms.tsv marks valid=1 are hashed; the `.attemptN.invalid`
# outputs of gate-rejected attempts are listed separately and used for nothing.
set -uo pipefail
cd "$(dirname "$0")"
OUT=logs/md5_outputs.txt
mkdir -p logs

python3 - <<'PY' > "$OUT"
import collections
import hashlib
import pathlib
import sys

raw = pathlib.Path("raw")
lines = (raw / "arms.tsv").read_text().splitlines()
head = lines[0].split("\t")
valid = set()
for line in lines[1:]:
    d = dict(zip(head, line.split("\t")))
    if d.get("valid") == "1":
        valid.add((d["arm"], d["round"]))

FAM = ("depth", "local_points", "mask", "scale", "intrinsics")


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


print("# md5 of the moge2 outputs of the QUIET lever-2 session")
print(f"# valid arm-rounds from raw/arms.tsv: {sorted(valid)}")
print()

cells = collections.defaultdict(dict)
for arm, rnd in sorted(valid):
    for fam in FAM:
        p = raw / f"moge2_{arm}_r{rnd}_out.{fam}.bin"
        if p.exists():
            cells[(arm, rnd)][fam] = md5(p)

print("## per arm-round")
w = max(len(f"{a}_r{r}") for a, r in cells)
print(f"{'arm_round':<{w}}  " + "  ".join(f"{f:<12}" for f in FAM))
for (arm, rnd), d in sorted(cells.items()):
    row = f"{arm}_r{rnd}".ljust(w) + "  "
    row += "  ".join(f"{d.get(f, '-'):<12}" for f in FAM)
    print(row)
print()

print("## cross-arm agreement (only arms with the SAME hash on every family)")
groups = collections.defaultdict(list)
for (arm, rnd), d in sorted(cells.items()):
    groups[tuple(d.get(f, "") for f in FAM)].append(f"{arm}_r{rnd}")
for sig, members in groups.items():
    print(f"  {len(members):>2} arm-round(s): {', '.join(members)}")
    for f, h in zip(FAM, sig):
        print(f"      {f:<14}{h}")
print()

inv = sorted(raw.glob("moge2_*.attempt*.invalid*"))
print(f"## gate-rejected attempts present in raw/ (NOT used): {len(inv)} files")
for p in inv:
    print(f"  {p.name}")
PY

echo "wrote $OUT"
