import os
import cv2, numpy as np, glob, random, math
root = os.environ.get("IL_DATASET",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "il_dataset"))
random.seed(0)
def angles(trials, n_per=6):
    out=[]
    for t in trials:
        files=sorted(glob.glob(f"{root}/trial_{t}/images/*.jpg")) or sorted(glob.glob(f"{root}/trial_{t:02d}/images/*.jpg"))
        if not files: continue
        for f in random.sample(files, min(n_per, len(files))):
            img=cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            img=img[110:]                       # same crop the policy sees
            edges=cv2.Canny(cv2.GaussianBlur(img,(5,5),0), 50, 150)
            lines=cv2.HoughLines(edges, 1, np.pi/360, threshold=120)
            if lines is None: continue
            for rho, theta in lines[:,0]:
                deg = math.degrees(theta) - 90      # 0 = perfectly horizontal line
                if abs(deg) < 20:                   # near-horizontal structures only
                    out.append(deg)
    return out
for label, trials in (("ORIGINAL 1-38", list(range(1,39))), ("OURS 39-65", list(range(39,66)))):
    a=angles(trials)
    a_sorted=sorted(a)
    med=a_sorted[len(a)//2]
    print(f"{label}: {len(a)} near-horizontal edges sampled")
    print(f"   median tilt {med:+.2f} deg   mean {np.mean(a):+.2f}   p25 {a_sorted[len(a)//4]:+.2f}  p75 {a_sorted[3*len(a)//4]:+.2f}")
