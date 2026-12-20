import json, glob, os
from collections import Counter
root = os.environ.get("IL_DATASET",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "il_dataset"))
NAMES={(0.2,0.0):"F",(0.2,0.2):"FL",(0.2,-0.2):"FR",(0.0,0.2):"L",(0.0,-0.2):"R",(0.0,0.0):"H"}
def nm(a): return NAMES.get((round(a[0],2),round(a[1],2)),"?")

def load(n):
    rows=json.load(open(f"{root}/trial_{n:02d}/data_log.json")) if os.path.exists(f"{root}/trial_{n:02d}/data_log.json") else json.load(open(f"{root}/trial_{n}/data_log.json"))
    acts=[nm(r["action"]) for r in rows]
    i=0
    while i<len(acts) and acts[i]=="H": i+=1
    j=len(acts)
    while j>i and acts[j-1]=="H": j-=1
    return rows[i:j], acts[i:j]

groups={"ORIGINAL (1-38, blue)":range(1,39), "OURS (39-65, pink)":range(39,66),
        "OURS (66-87, mixed)":range(66,88), "ALL (1-87)":range(1,88)}
for label, rng in groups.items():
    ys=[]; starts=[]; flips=[]; xmax=[]; edge=0; tot=0; firstfwd=[]; sideways=0
    for n in rng:
        try: rows,acts=load(n)
        except Exception: continue
        y=[r["state"]["y"] for r in rows]; x=[r["state"]["x"] for r in rows]
        ys+=y; tot+=len(y); edge+=sum(1 for v in y if abs(v)>0.6)
        sideways+=sum(1 for a in acts if a in ("L","R"))
        xmax.append(max(x)-min(x))
        # y at the first forward command = where the run actually begins
        k=next((i for i,a in enumerate(acts) if a in ("F","FL","FR")), 0)
        starts.append(y[k]); firstfwd.append(k)
        f=0; s=0
        for v in y:
            t=1 if v>0.08 else (-1 if v<-0.08 else 0)
            if t and s and t!=s: f+=1
            if t: s=t
        flips.append(f)
    ys_s=sorted(ys); n_=len(ys_s)
    print(f"\n### {label}   {len(flips)} flights, {tot} frames")
    print(f"  lateral y:  p05 {ys_s[n_//20]:+.2f}  median {ys_s[n_//2]:+.2f}  p95 {ys_s[19*n_//20]:+.2f}")
    print(f"  frames beyond |y|>0.6 m (edge-of-course views): {edge} ({100*edge/tot:.1f}%)")
    st=sorted(abs(v) for v in starts)
    print(f"  |start offset| at first forward: median {st[len(st)//2]:.2f} m, max {st[-1]:.2f} m")
    print(f"  flights starting off-centre (>0.3 m): {sum(1 for v in st if v>0.3)}/{len(st)}")
    print(f"  centreline crossings: median {sorted(flips)[len(flips)//2]}, zero-crossing flights {sum(1 for f in flips if f==0)}/{len(flips)}")
    print(f"  forward extent: median {sorted(xmax)[len(xmax)//2]:.2f} m, min {min(xmax):.2f} m")
    print(f"  pure-sideways frames (no forward component): {sideways} ({100*sideways/tot:.1f}%)"
          f" ~ {sideways*0.05*0.2:.1f} m of course never travelled")
