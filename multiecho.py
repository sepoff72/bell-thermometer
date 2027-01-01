"""Can several echoes replace a known microphone position?
Works on delays, not audio: assumes each echo was already identified correctly,
with 0.1 ms timing noise and the same leg-by-leg wind model as bellsim."""
import numpy as np
from scipy.optimize import least_squares
from bellsim import leg, c_air
BELL = np.array([0., 0., 40.])
WALLS = [(0, 90.), (1, 110.), (0, -130.), (1, -70.), (0, 160.), (1, -150.)]   # axis, position

def excess(m, c, w=np.zeros(3), rng=None, k=6):
    t0 = leg(BELL, m, c, w, rng); out = []
    for ax, p in WALLS[:k]:
        img = m.copy(); img[ax] = 2 * p - m[ax]
        hit = BELL + (p - BELL[ax]) / (img[ax] - BELL[ax]) * (img - BELL)
        out.append(leg(BELL, hit, c, w, rng) + leg(hit, m, c, w, rng) - t0)
    return np.array(out)

def run(k, solve, n=400, guess_sd=3.):
    err = []
    for s in range(n):
        rng = np.random.default_rng(s); m = np.array([rng.uniform(-20, 20), rng.uniform(-20, 20), 25.])
        T = rng.uniform(-5, 30); sp = 2.5 * rng.weibull(2) / .8862; th = rng.uniform(0, 2*np.pi)
        obs = excess(m, c_air(T, .7), np.array([sp*np.cos(th), sp*np.sin(th), 0]), rng, k) + rng.normal(0, 1e-4, k)
        g = m + rng.normal(0, guess_sd, 3)
        if solve:    # unknowns: position and temperature; weak prior on position
            f = lambda q: np.r_[(excess(q[:3], c_air(q[3], .7), k=k) - obs) / 5e-4, (q[:3] - g) / guess_sd]
            est = least_squares(f, np.r_[g, 12.], x_scale=[1, 1, 1, 5]).x[3]
        else:
            est = least_squares(lambda q: (excess(g, c_air(q[0], .7), k=k) - obs) / 5e-4, [12.]).x[0]
        err.append(abs(est - T))
    return np.median(err), np.mean(np.array(err) < 2)
if __name__ == "__main__":
    print("mic position known only to +/-3 m per axis;  median |err|, share within 2C")
    for k in (1, 2, 3, 4, 6):
        a, b = run(k, False), run(k, True)
        print(f"{k} echoes: trust the guess {a[0]:5.2f} {a[1]:4.0%}   solve for position {b[0]:5.2f} {b[1]:4.0%}")
