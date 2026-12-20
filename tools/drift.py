import json, os
from statistics import mean, median
root = os.environ.get("IL_DATASET",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "il_dataset"))
NAMES={(0.2,0.0):"F",(0.2,0.2):"FL",(0.2,-0.2):"FR",(0.0,0.2):"L",(0.0,-0.2):"R",(0.0,0.0):"H"}
def nm(a): return NAMES.get((round(a[0],2),round(a[1],2)),"?")
def load(n):
    p=f"{root}/trial_{n:02d}/data_log.json"
    if not os.path.exists(p): p=f"{root}/trial_{n}/data_log.json"
    rows=json.load(open(p)); acts=[nm(r["action"]) for r in rows]
    i=0
    while i<len(acts) and acts[i]=="H": i+=1
    j=len(acts)
    while j>i and acts[j-1]=="H": j-=1
    return rows[i:j], acts[i:j]

def runs(acts, keys):
    out=[]; r=0
    for a in acts:
        if a in keys: r+=1
        else:
            if r: out.append(r)
            r=0
    if r: out.append(r)
    return out

for label, rng in (("ORIGINAL 1-38", range(1,39)), ("OURS 39-65", range(39,66))):
    vy_by_cmd={k:[] for k in NAMES.values()}
    Lruns=[]; Rruns=[]; perflight=[]
    for n in rng:
        try: rows,acts=load(n)
        except Exception: continue
        for r,a in zip(rows,acts):
            vy_by_cmd[a].append(r["state"]["vy"])
        Lruns += runs(acts, ("L","FL")); Rruns += runs(acts, ("R","FR"))
        f=[r["state"]["vy"] for r,a in zip(rows,acts) if a=="F"]
        if f: perflight.append(mean(f))
    print(f"\n### {label}")
    print("  actual sideways velocity (vy, +=left) while each command was held:")
    for k in ("F","FL","FR","L","R"):
        v=vy_by_cmd[k]
        if v: print(f"     {k:3} (commanded vy {'+0.2' if k in ('FL','L') else '-0.2' if k in ('FR','R') else ' 0.0'}): actual mean {mean(v):+.3f} m/s   n={len(v)}")
    print(f"  per-flight mean vy during pure FORWARD: median {median(perflight):+.3f} m/s"
          f"   flights drifting left (>0): {sum(1 for v in perflight if v>0)}/{len(perflight)}")
    print(f"  left-ish runs:  {len(Lruns)}  median {median(Lruns):.0f} frames, short(<=3) {sum(1 for r in Lruns if r<=3)}")
    print(f"  right-ish runs: {len(Rruns)}  median {median(Rruns):.0f} frames, short(<=3) {sum(1 for r in Rruns if r<=3)}")
