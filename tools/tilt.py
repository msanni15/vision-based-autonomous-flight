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
    rolls=[]; pitches=[]; yaws=[]; ymeans=[]; L=R=FL=FR=0; tneg=tpos=0
    for n in rng:
        try: rows,acts=load(n)
        except Exception: continue
        fwd=[r for r,a in zip(rows,acts) if a=="F"]          # steady forward only
        if fwd:
            rolls += [r["state"]["roll"] for r in fwd]
            pitches += [r["state"]["pitch"] for r in fwd]
            yaws += [r["state"]["yaw"] for r in fwd]
        ys=[r["state"]["y"] for r in rows]
        ymeans.append(mean(ys)); tneg+=sum(1 for v in ys if v<0); tpos+=sum(1 for v in ys if v>0)
        L+=acts.count("L"); R+=acts.count("R"); FL+=acts.count("FL"); FR+=acts.count("FR")
    print(f"\n### {label}")
    print(f"  roll  during steady forward: mean {mean(rolls):+.2f}deg  median {median(rolls):+.2f}")
    print(f"  pitch during steady forward: mean {mean(pitches):+.2f}deg  median {median(pitches):+.2f}")
    print(f"  yaw   during steady forward: mean {mean(yaws):+.2f}deg  median {median(yaws):+.2f}")
    print(f"  per-flight mean y: median {median(ymeans):+.3f} m   flights with mean y<0: "
          f"{sum(1 for v in ymeans if v<0)}/{len(ymeans)}")
    print(f"  time spent y<0 (right of centre): {100*tneg/(tneg+tpos):.1f}%   y>0 (left): {100*tpos/(tneg+tpos):.1f}%")
    print(f"  steer left (FL+L) {FL+L}   steer right (FR+R) {FR+R}   ratio {(FL+L)/(FR+R):.2f}")
