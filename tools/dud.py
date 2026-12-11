import json, os
root = os.environ.get("IL_DATASET",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "il_dataset"))
NAMES={(0.2,0.0):"F",(0.2,0.2):"FL",(0.2,-0.2):"FR",(0.0,0.2):"L",(0.0,-0.2):"R",(0.0,0.0):"H"}
def nm(a): return NAMES.get((round(a[0],2),round(a[1],2)),"?")
print(f"{'trial':8} {'frames':>7} {'sec':>6} {'dX(m)':>7} {'flips':>6}  flag")
bad=[]
for n in range(28,51):
    d=f"{root}/trial_{n:02d}"
    if not os.path.isdir(d): continue
    rows=json.load(open(f"{d}/data_log.json")); acts=[nm(r["action"]) for r in rows]
    i=0
    while i<len(acts) and acts[i]=="H": i+=1
    j=len(acts)
    while j>i and acts[j-1]=="H": j-=1
    rows,acts=rows[i:j],acts[i:j]
    if not rows:
        print(f"trial_{n:02d} {'EMPTY after hover trim':>40}"); bad.append(n); continue
    xs=[r["state"]["x"] for r in rows]; ys=[r["state"]["y"] for r in rows]
    ext=max(xs)-min(xs); dur=rows[-1]["timestamp"]-rows[0]["timestamp"]
    f=0;s=0
    for v in ys:
        t=1 if v>0.08 else (-1 if v<-0.08 else 0)
        if t and s and t!=s: f+=1
        if t: s=t
    flag=""
    if ext < 1.5: flag="<-- barely moved, exclude"; bad.append(n)
    elif len(rows) < 120: flag="<-- very short"
    print(f"trial_{n:02d} {len(rows):7d} {dur:6.1f} {ext:7.2f} {f:6d}  {flag}")
print("\nsuggested exclusions:", bad)
