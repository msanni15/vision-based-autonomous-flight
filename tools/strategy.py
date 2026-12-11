import json, os, csv
from collections import Counter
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

allc=Counter(); staffc=Counter(); ourc=Counter()
zero_x_time=0; total=0
for n in range(1,66):
    try: rows,acts=load(n)
    except Exception: continue
    c=Counter(acts); allc+=c
    (staffc if n<=38 else ourc).update(c)
    total+=len(acts)
    zero_x_time += c["L"]+c["R"]+c["H"]
print("### command mix over all 65 trials")
for k,v in allc.most_common():
    print(f"  {k:3} {v:6d}  {100*v/total:5.1f}%")
print(f"\n  frames making ZERO forward progress (L, R, hover): {zero_x_time} = {100*zero_x_time/total:.1f}% of all flight time")
print(f"  at 0.2 m/s that is ~{zero_x_time/20*0.2:.1f} m of forward travel never made across the dataset")

print("\n### if pure sideways were merged into the diagonals (L->FL, R->FR)")
merged={"F":allc["F"], "FL":allc["FL"]+allc["L"], "FR":allc["FR"]+allc["R"], "H":allc["H"]}
tm=sum(merged.values())
for k,v in merged.items(): print(f"  {k:3} {v:6d}  {100*v/tm:5.1f}%")

# what the pilots were steering AT, from the course's own scene review
csvp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "staff_onset_review.csv")
if os.path.exists(csvp):
    rows=list(csv.DictReader(open(csvp)))
    col=[c for c in rows[0] if "scene" in c.lower() or "review" in c.lower() or "label" in c.lower()]
    print(f"\n### staff_onset_review.csv: what each steering onset was reacting to")
    print(f"  columns: {list(rows[0].keys())}")
    if col:
        print(" ", Counter(r[col[0]] for r in rows).most_common())
