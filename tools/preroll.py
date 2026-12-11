import json, glob, os
root = os.environ.get("IL_DATASET",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "il_dataset"))
NAMES={(0.2,0.0):"F",(0.2,0.2):"FL",(0.2,-0.2):"FR",(0.0,0.2):"L",(0.0,-0.2):"R",(0.0,0.0):"H"}
def nm(a): return NAMES.get((round(a[0],2),round(a[1],2)),"?")
pre=[]
for d in sorted(glob.glob(os.path.join(root,"trial_*"))):
    rows=json.load(open(os.path.join(d,"data_log.json")))
    acts=[nm(r["action"]) for r in rows]
    i=0
    while i<len(acts) and acts[i]=="H": i+=1
    j=len(acts)
    while j>i and acts[j-1]=="H": j-=1
    acts=acts[i:j]
    k=0
    while k<len(acts) and acts[k] in ("L","R"): k+=1   # pure-sideways pre-roll after trim
    pre.append((os.path.basename(d), k, round(k/20,1), len(acts)))
bad=[p for p in pre if p[1]>=20]
print(f"flights with >=1s of pure-sideways BEFORE any forward motion: {len(bad)}/27")
for p in bad: print(f"  {p[0]}: {p[1]} frames ({p[2]}s) of sideways before first forward, of {p[3]} kept")
tot=sum(p[1] for p in pre)
print(f"\ntotal pre-roll frames across all flights: {tot} ({100*tot/sum(p[3] for p in pre):.1f}% of kept data)")
