import json, os
root = os.environ.get("IL_DATASET",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "il_dataset"))
NAMES={(0.2,0.0):"F",(0.2,0.2):"FL",(0.2,-0.2):"FR",(0.0,0.2):"L",(0.0,-0.2):"R",(0.0,0.0):"H"}
def nm(a): return NAMES.get((round(a[0],2),round(a[1],2)),"?")
def side(a): return "L" if a in ("L","FL") else ("R" if a in ("R","FR") else None)
def load(n):
    p=f"{root}/trial_{n:02d}/data_log.json"
    if not os.path.exists(p): p=f"{root}/trial_{n}/data_log.json"
    rows=json.load(open(p)); acts=[nm(r["action"]) for r in rows]
    i=0
    while i<len(acts) and acts[i]=="H": i+=1
    j=len(acts)
    while j>i and acts[j-1]=="H": j-=1
    return acts[i:j]
for label, rng in (("ORIGINAL 1-38", range(1,39)), ("OURS 39-65", range(39,66))):
    for max_gap in (1,2,3):
        filled=0; total=0; events=0
        for n in rng:
            try: acts=load(n)
            except Exception: continue
            total+=len(acts)
            i=0
            while i < len(acts):
                s=side(acts[i])
                if s is None: i+=1; continue
                j=i
                while j<len(acts) and side(acts[j])==s: j+=1
                # gap of pure forward, then same side again?
                k=j
                while k<len(acts) and acts[k]=="F" and k-j<=max_gap: k+=1
                if k>j and k<len(acts) and side(acts[k])==s:
                    filled += k-j; events += 1
                i=j
        if max_gap==1: print(f"\n### {label} ({total} frames)")
        print(f"  gap<= {max_gap}: {events} pumped maneuvers rejoined, {filled} frames relabelled ({100*filled/total:.2f}%)")
