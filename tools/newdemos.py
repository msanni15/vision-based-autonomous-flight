import json, os, glob
from statistics import mean, median
from collections import Counter
root = os.environ.get("IL_DATASET",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "il_dataset"))
NAMES={(0.2,0.0):"F",(0.2,0.2):"FL",(0.2,-0.2):"FR",(0.0,0.2):"L",(0.0,-0.2):"R",(0.0,0.0):"H"}
def nm(a): return NAMES.get((round(a[0],2),round(a[1],2)),"?")
def audit(nums, label):
    tot=Counter(); frames=0; flips=[]; pre=0; gaps=0; xext=[]; crops=set(); starts=[]; miss=0
    for n in nums:
        d=f"{root}/trial_{n:02d}"
        if not os.path.isdir(d): continue
        meta=json.load(open(f"{d}/metadata.json")); crops.add(meta["crop_top"])
        rows=json.load(open(f"{d}/data_log.json")); acts=[nm(r["action"]) for r in rows]
        i=0
        while i<len(acts) and acts[i]=="H": i+=1
        j=len(acts)
        while j>i and acts[j-1]=="H": j-=1
        rows,acts=rows[i:j],acts[i:j]
        if len(glob.glob(f"{d}/images/*.jpg")) < len(json.load(open(f"{d}/data_log.json"))): miss+=1
        k=0
        while k<len(acts) and acts[k] in ("L","R"): k+=1
        pre+=k
        tot+=Counter(acts); frames+=len(acts)
        ys=[r["state"]["y"] for r in rows]; xs=[r["state"]["x"] for r in rows]
        ts=[r["timestamp"] for r in rows]
        gaps+=sum(1 for a,b in zip(ts,ts[1:]) if b-a>0.1)
        xext.append(max(xs)-min(xs)); starts.append(abs(ys[0]))
        f=0;s=0
        for v in ys:
            t=1 if v>0.08 else (-1 if v<-0.08 else 0)
            if t and s and t!=s: f+=1
            if t: s=t
        flips.append(f)
    print(f"\n### {label}: {len(flips)} flights, {frames} frames, crops {sorted(crops)}")
    print(f"  CENTRELINE CROSSINGS  median {median(flips)}  zero-crossing {sum(1 for f in flips if f==0)}/{len(flips)}  (target: >=2 each)")
    print(f"  distribution: {dict(sorted(Counter(flips).items()))}")
    print(f"  start offset |y| median {median(starts):.2f} m, flights starting >0.3 m off-centre: {sum(1 for s in starts if s>0.3)}/{len(starts)}")
    print(f"  sideways pre-roll frames: {pre} ({100*pre/frames:.2f}%)")
    print(f"  timing gaps >100 ms: {gaps}   trials with missing images: {miss}")
    print(f"  forward extent median {median(xext):.2f} m, min {min(xext):.2f}")
    print("  commands: " + "  ".join(f"{k} {100*v/frames:.1f}%" for k,v in tot.most_common()))
audit(range(1,28), "OLD pink demos (trials 1-27)")
audit(range(28,51), "NEW demos (trials 28-50)")
