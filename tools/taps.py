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

for label, rng in (("ORIGINAL 1-38", range(1,39)), ("OURS 39-65", range(39,66))):
    frames_short={"L":0,"R":0}; total=0
    trend={"L":[],"R":[]}           # vy in the 5 frames BEFORE a short tap
    for n in rng:
        try: rows,acts=load(n)
        except Exception: continue
        total+=len(acts)
        i=0
        while i < len(acts):
            side = "L" if acts[i] in ("L","FL") else ("R" if acts[i] in ("R","FR") else None)
            if side is None:
                i+=1; continue
            j=i
            while j<len(acts) and (acts[j] in ("L","FL") if side=="L" else acts[j] in ("R","FR")): j+=1
            run=j-i
            if run<=3:
                frames_short[side]+=run
                before=[rows[k]["state"]["vy"] for k in range(max(0,i-5), i)]
                if before: trend[side].append(mean(before))
            i=j
    print(f"\n### {label}   ({total} frames)")
    for s in ("L","R"):
        n_=len(trend[s])
        print(f"  short {s}-taps (<=3 frames): {n_} taps, {frames_short[s]} frames "
              f"({100*frames_short[s]/total:.2f}% of data)")
        if n_:
            drift_other = sum(1 for v in trend[s] if (v>0.02 if s=="R" else v<-0.02))
            print(f"     mean vy just before the tap: {mean(trend[s]):+.3f} m/s  "
                  f"({drift_other}/{n_} taps follow drift the other way)")
