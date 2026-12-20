import json, os, glob
from collections import Counter
root = os.environ.get("IL_DATASET",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "il_dataset"))
NAMES = {(0.2,0.0):"forward",(0.2,0.2):"forward_left",(0.2,-0.2):"forward_right",
         (0.0,0.2):"left",(0.0,-0.2):"right",(0.0,0.0):"hover"}
def nm(a):
    vx,vy = round(a[0],2), round(a[1],2)
    return NAMES.get((vx,vy), f"other({vx},{vy})")
tot=Counter(); frames=0; per=[]; missing=[]
for d in sorted(glob.glob(os.path.join(root,"trial_*"))):
    rows = json.load(open(os.path.join(d,"data_log.json")))
    # loader trim: strip leading/trailing hover
    i=0
    while i<len(rows) and nm(rows[i]["action"])=="hover": i+=1
    j=len(rows)
    while j>i and nm(rows[j-1]["action"])=="hover": j-=1
    kept=rows[i:j]
    c=Counter(nm(r["action"]) for r in kept)
    tot+=c; frames+=len(kept)
    xs=[r["state"]["x"] for r in kept]
    dur = kept[-1]["timestamp"]-kept[0]["timestamp"] if kept else 0
    lat=sum(v for k,v in c.items() if k!="forward" and k!="hover")
    per.append((os.path.basename(d),len(rows),len(kept),round(dur,1),round(xs[-1]-xs[0],2),
                round(100*lat/max(1,len(kept)),1)))
    nimg=len(glob.glob(os.path.join(d,"images","*.jpg")))
    if nimg < len(rows): missing.append((os.path.basename(d),nimg,len(rows)))
print(f"{'trial':9} {'raw':>5} {'kept':>5} {'sec':>6} {'dX(m)':>7} {'%steer':>7}")
for r in per: print(f"{r[0]:9} {r[1]:5d} {r[2]:5d} {r[3]:6.1f} {r[4]:7.2f} {r[5]:7.1f}")
print(f"\nTOTAL kept frames: {frames}")
print("\nCOMMAND MIX (mine vs original):")
staff={"forward":64.2,"forward_right":10.4,"forward_left":10.0,"right":9.1,"left":5.8,"hover":0.4}
for k,v in tot.most_common():
    print(f"  {k:16} {v:6d}  {100*v/frames:5.1f}%   original {staff.get(k,0):4.1f}%")
dx=[r[4] for r in per]
print(f"\nforward progress dX: min {min(dx):.2f}  median {sorted(dx)[len(dx)//2]:.2f}  max {max(dx):.2f}  (original median 3.07)")
if missing: print("\nTRIALS WITH FEWER IMAGES THAN LOG ROWS:", missing)
else: print("\nimage counts OK for all trials")
