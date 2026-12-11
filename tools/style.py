import json, glob, os
from collections import Counter
root = os.environ.get("IL_DATASET",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "il_dataset"))
NAMES={(0.2,0.0):"F",(0.2,0.2):"FL",(0.2,-0.2):"FR",(0.0,0.2):"L",(0.0,-0.2):"R",(0.0,0.0):"H"}
def nm(a): return NAMES.get((round(a[0],2),round(a[1],2)),"?")
print(f"{'trial':8} {'y range(m)':>11} {'max|y|':>7} {'y sign flips':>12} {'steer segs':>10} {'med seg(f)':>10} {'z std':>6} {'gaps>100ms':>10}")
tot_segs=[]; allflips=[]; ymax=[]
for d in sorted(glob.glob(os.path.join(root,"trial_*"))):
    rows=json.load(open(os.path.join(d,"data_log.json")))
    acts=[nm(r["action"]) for r in rows]
    i=0
    while i<len(acts) and acts[i]=="H": i+=1
    j=len(acts)
    while j>i and acts[j-1]=="H": j-=1
    rows=rows[i:j]; acts=acts[i:j]
    ys=[r["state"]["y"] for r in rows]; zs=[r["state"]["z"] for r in rows]
    ts=[r["timestamp"] for r in rows]
    gaps=sum(1 for a,b in zip(ts,ts[1:]) if b-a>0.1)
    # y sign flips with deadband 8cm
    flips=0; sign=0
    for y in ys:
        s = 1 if y>0.08 else (-1 if y<-0.08 else 0)
        if s and sign and s!=sign: flips+=1
        if s: sign=s
    # steering segments: runs of lateral commands
    segs=[]; run=0
    for a in acts:
        if a in ("FL","FR","L","R"): run+=1
        else:
            if run: segs.append(run)
            run=0
    if run: segs.append(run)
    med=sorted(segs)[len(segs)//2] if segs else 0
    zstd=(sum((z-sum(zs)/len(zs))**2 for z in zs)/len(zs))**.5
    print(f"{os.path.basename(d):8} {max(ys)-min(ys):11.2f} {max(abs(min(ys)),abs(max(ys))):7.2f} {flips:12d} {len(segs):10d} {med:10d} {zstd:6.3f} {gaps:10d}")
    tot_segs.append(len(segs)); allflips.append(flips); ymax.append(max(abs(min(ys)),abs(max(ys))))
n=len(tot_segs)
print(f"\nmedian steering segments per flight: {sorted(tot_segs)[n//2]}")
print(f"median y sign flips per flight: {sorted(allflips)[n//2]}  (flights with 0 flips: {sum(1 for f in allflips if f==0)}/{n})")
print(f"median max|y|: {sorted(ymax)[n//2]:.2f} m   max across flights: {max(ymax):.2f} m")
