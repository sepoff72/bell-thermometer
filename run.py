"""Monte Carlo experiments. Usage: python run.py [first_seed] [trials] -> results.npz"""
import os, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
from bellsim import trial, ERAS

def job(a): return trial(a[0], a[1], **a[2])

if __name__ == "__main__":
    s0 = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    exp = {f"era|{e}": (n, e, {}) for e in ERAS}
    for w in (0, 2.5, 5, 10): exp[f"wind|{w}"] = (n // 2, "1950s tape", dict(wind_mean=w))
    for p in (0, .1, .3, 1): exp[f"pos|{p}"] = (n // 2, "1950s tape", dict(pos_sd=p))
    for s in (30, 20, 15, 10, 5): exp[f"snr|{s}"] = (n // 2, "1950s tape", dict(snr=s))
    for v in (-.06, -.04, -.02, 0, .02, .04, .06):          # same scene, only playback speed varies
        exp[f"speed|{v}"] = (1, "1950s tape", dict(speed=v, T=20.))
    jobs = [(s0 + i, e, k) for m, e, k in exp.values() for i in range(m)]
    with Pool(4) as p: out = p.map(job, jobs, chunksize=4)
    res, j = {}, 0
    for k, (m, _, _) in exp.items(): res[k] = np.array(out[j:j+m]); j += m
    f = sys.argv[3] if len(sys.argv) > 3 else "results.npz"
    np.savez(f, **res)
    # columns: true T, estimate, estimate without pitch correction, speed error, wind, confidence
    print(f"{'experiment':18s} accept  median|err|  within2C    err>5C    | all: median    err>5C | uncorrected median")
    for k, r in res.items():
        e = np.abs(r[:, 1] - r[:, 0]); ok = r[:, 5] > 1.3; nv = np.abs(r[:, 2] - r[:, 0]); a = e[ok]
        if k.startswith("speed"): print(k, r[0].round(2)); continue
        print(f"{k:18s} {ok.sum():3d}/{len(e):<3d} {np.median(a):8.2f} {np.mean(a<2):10.0%} {np.sum(a>5):8d}      | {np.median(e):8.2f} {np.sum(e>5):6d}   | {np.median(nv):6.2f}")
