"""Bell Thermometer simulation.

Synthesizes a bell strike + echoes as an old machine would have recorded them,
then hands ONLY the audio (plus a modern reference recording) to an estimator
that recovers the air temperature.

Key quantity: N = (pitch) x (echo delay) = bell cycles between strike and echo.
A machine running fast or slow changes pitch and delay by opposite factors, so N
is unaffected.

All parameters are ASSUMPTIONS chosen to be plausible, not measurements.
"""
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, lfilter
from scipy.linalg import solve_toeplitz

FS = 16000
T_CAL = 12.0                       # air temperature at the modern reference visit
ALPHA = -1.7e-4                    # assumed bronze pitch change per deg C
PARTIALS = np.array([0.5, 1.0, 1.2, 1.5, 2.0, 2.67, 3.0, 4.0, 5.33])
AMPS = np.array([.5, .7, .8, .35, 1., .3, .5, .35, .2])
DECAY = np.array([9, 5, 4, 2.5, 2.5, 1.2, 1., .7, .4])     # seconds
F0 = 400.0                         # prime partial, Hz

ERAS = {  # bandwidth Hz, SNR dB, sd of speed error, peak wow, pops per second
    "1930s disc":   dict(bw=5000, snr=20, speed=.02,  wow=.003,  pops=8),
    "1950s tape":   dict(bw=7500, snr=35, speed=.01,  wow=.0015, pops=0),
    "Modern":       dict(bw=7900, snr=50, speed=1e-5, wow=0,     pops=0),
}

def c_air(T, rh):
    """Speed of sound in still moist air, m/s (T in C, rh 0..1)."""
    e = rh * 6.112 * np.exp(17.62 * T / (243.12 + T))       # vapour pressure, hPa
    return 331.3 * np.sqrt((1 + T / 273.15) * (1 + 0.32 * e / 1013))

def leg(a, b, c, w, rng=None):
    """Travel time. A uniform wind nearly cancels between direct path and echo
    (same endpoints), so realism needs wind that differs from leg to leg:
    stronger with height, plus a gust averaged along each leg (25% of mean)."""
    d = b - a; L = np.linalg.norm(d)
    if rng is not None:
        v = np.linalg.norm(w)
        w = w * (max((a[2] + b[2]) / 2, 2) / 25) ** .3 + rng.normal(0, .25 * v, 3) * [1, 1, .5]
    return L / (c + w @ d / L)

class Site:
    """A bell tower, a microphone and one large facade that gives the echo."""
    def __init__(s, rng, mic=(0., 15., 25.), wall_x=90.):
        s.bell = np.array([0., 0., 40.]); s.mic = np.array(mic); s.wall = wall_x
        # facade relief: small late arrivals, the same at every visit
        s.relief = np.sort(rng.uniform(.0003, .004, 4)); s.relief_a = rng.uniform(.1, .4, 4)
        s.scat = rng.uniform(.03, 1.2, 40); s.scat_a = rng.normal(0, .05, 40) * np.exp(-s.scat / .5)
        s.split = rng.uniform(0, .3, len(PARTIALS))         # Hz, doublet warble
        s.click_f = rng.uniform(900, 7500, 150); s.click_d = rng.uniform(.003, .02, 150)

    def delays(s, c, w, mic=None, rng=None):
        m = s.mic if mic is None else mic
        img = m * [-1, 1, 1] + [2 * s.wall, 0, 0]
        f = (s.wall - s.bell[0]) / (img[0] - s.bell[0])
        hit = s.bell + f * (img - s.bell)
        t0 = leg(s.bell, m, c, w, rng)
        r = np.linalg.norm(m - s.bell) / np.linalg.norm(img - s.bell)
        return leg(s.bell, hit, c, w, rng) + leg(hit, m, c, w, rng) - t0, .8 * r

def record(site, rng, T, rh, wind, era, T_bronze, mic_shift=np.zeros(3), dur=1.3, force_speed=None):
    """Return the recording as played back today, and the true speed error."""
    c = c_air(T, rh); w = np.array([wind[0], wind[1], 0.])
    d, a = site.delays(c, w, site.mic + mic_shift, rng)
    n = int(dur * FS); tp = np.arange(n) / FS
    sp = rng.normal(0, era["speed"])
    if force_speed is not None: sp = force_speed
    rate = np.full(n, 1. + sp)
    for f, k in ((.55, 1.), (1.3, .5), (6., .3)):           # wow and flutter
        rate += era["wow"] * k * np.sin(2 * np.pi * (f * tp + rng.uniform()))
    tau = np.cumsum(rate) / FS - .2                         # real time; strike at 0
    scale = c_air(T_CAL, .7) / c
    arr = [(0., 1.), (d, a)] + [(d + x, a * y) for x, y in zip(site.relief, site.relief_a)] \
        + [(x * scale, y) for x, y in zip(site.scat, site.scat_a)]
    fb = F0 * PARTIALS * (1 + ALPHA * (T_bronze - T_CAL))
    amp = AMPS * rng.uniform(.6, 1.4, len(AMPS)); ph = rng.uniform(0, 2*np.pi, (2, len(AMPS)))
    bal = rng.uniform(.05, .3, len(AMPS))                   # strength of doublet twin
    camp = rng.normal(0, 1, 150) * .12; cph = rng.uniform(0, 2*np.pi, 150)
    x = np.zeros(n)
    def ring(t):
        y = np.zeros(t.size)
        for k in range(len(fb)):
            e = amp[k] * np.exp(-t / DECAY[k])
            y += e * (np.sin(2*np.pi*fb[k]*t + ph[0, k])
                      + bal[k] * np.sin(2*np.pi*(fb[k]+site.split[k])*t + ph[1, k]))
        m = t < .1; tt = t[m]                               # short clangy attack
        y[m] += (camp[:, None] * np.exp(-tt / site.click_d[:, None])
                 * np.sin(2*np.pi*site.click_f[:, None]*tt + cph[:, None])).sum(0)
        return y
    tg = np.arange(0, tau[-1] + 1e-3, 1 / (8 * FS)); yg = ring(tg)
    for j, (dt, g) in enumerate(arr):
        i = tau > dt
        # strike and main echo evaluated exactly; weak reflections interpolated
        x[i] += g * (ring(tau[i] - dt) if j < 2 else np.interp(tau[i] - dt, tg, yg))
    sig = np.sqrt(np.mean(x[tau > 0][:FS//2] ** 2))
    white = rng.normal(0, 1, n)
    rumble = sosfilt(butter(1, 300, fs=FS, output="sos"), rng.normal(0, 1, n))  # traffic
    noise = white / white.std() + rumble / rumble.std()
    x += noise / noise.std() * sig * 10 ** (-era["snr"] / 20)
    pops = rng.uniform(size=n) < era["pops"] / FS
    x += pops * rng.normal(0, 2 * sig, n)
    return sosfilt(butter(4, era["bw"], fs=FS, output="sos"), x), sp

# ---------------- estimator: sees audio only ----------------
def whiten(x, order=120):
    """Linear prediction strips the ringing and leaves the sharp attacks."""
    X = np.fft.rfft(x * np.hanning(len(x)), 2 * len(x))
    r = np.fft.irfft(np.abs(X) ** 2)[:order + 1]; r[0] *= 1 + 1e-6
    return lfilter(np.r_[1, -solve_toeplitz(r[:-1], r[1:])], 1, x)

def parabola(y, i):
    if i <= 0 or i >= len(y) - 1: return float(i)
    a, b, c = y[i-1:i+2]; return i + .5 * (a - c) / (a - 2*b + c)

def onset(x, w=800):
    """Sample where energy in the next 50 ms most exceeds the previous 50 ms."""
    h = sosfilt(butter(2, 300, "high", fs=FS, output="sos"), x)
    c = np.r_[0, np.cumsum(h ** 2)]; i = np.arange(w, FS // 2)
    return int(i[np.argmax((c[i + w] - c[i]) / (c[i] - c[i - w] + 1e-9 * c[-1]))])

def pitch_factor(x, i0, i1):
    """Playback speed vs nominal partials, from ringing between strike and echo."""
    seg = x[i0:i1] * np.hanning(i1 - i0); N = 1 << 17
    S = np.abs(np.fft.rfft(seg, N)); df = FS / N
    lf = F0 * PARTIALS[[1, 2, 4, 6, 7]]
    grid = np.linspace(.92, 1.08, 1601)                     # coarse: all partials together
    score = sum(np.log(S[np.rint(f * grid / df).astype(int)] + 1e-9) for f in lf)
    g = grid[np.argmax(score)]
    est, wt = [], []
    for f in lf:
        lo, hi = int(f*(g-.002)/df), int(f*(g+.002)/df)
        i = lo + int(np.argmax(S[lo:hi])); est.append(parabola(S, i) * df / f); wt.append(S[i] * f)
    o = np.argsort(est); cw = np.cumsum(np.array(wt)[o])    # weighted median
    return np.array(est)[o][np.searchsorted(cw, cw[-1] / 2)]

def analyse(x, d_ref, lo_f=.945, hi_f=1.055):
    """Return (pitch factor, echo delay in played-back s, confidence).
    The default search window spans roughly -18 to +45 C. Confidence is the echo
    peak over the best rival more than 4 ms away."""
    i0 = onset(x); g = pitch_factor(x, i0 + 160, i0 + int(.9 * d_ref * FS))
    e = whiten(x); s = i0 - 40; tpl = e[s:s + 360]
    lo, hi = int(d_ref / g * lo_f * FS), int(d_ref / g * hi_f * FS)
    seg = e[s + lo:s + hi + 360]
    cc = np.correlate(seg, tpl, "valid")
    cc /= np.sqrt(np.convolve(seg**2, np.ones(360), "valid") + 1e-12)
    cc = np.abs(cc); i = int(np.argmax(cc)); far = np.abs(np.arange(len(cc)) - i) > .004 * FS
    return g, (lo + parabola(cc, i)) / FS, cc[i] / (cc[far].max() if far.any() else cc[i])

def solve_T(ratio, pitch_corrected, rh=.7):
    """Invert N/N_cal (or raw delay ratio) for air temperature."""
    T = np.linspace(-60, 90, 6001)
    pred = c_air(T_CAL, rh) / c_air(T, rh)
    if pitch_corrected: pred = pred * (1 + ALPHA * (T - T_CAL))
    return float(np.interp(-ratio, -pred, T))

def trial(seed, era, snr=None, speed=None, wind_mean=2.5, pos_sd=.1, rh_sd=.15, bronze_sd=3., mic=(0., 15., 25.), T=None):
    rng = np.random.default_rng(seed); site = Site(rng, mic)
    d_nom, _ = site.delays(c_air(T_CAL, .7), np.zeros(3))
    ref, _ = record(site, rng, T_CAL, .7, (0, 0), ERAS["Modern"], T_CAL)
    g0, d0, _ = analyse(ref, d_nom, .985, 1.015)   # geometry is surveyed, so search narrowly
    T = rng.uniform(-5, 30) if T is None else T
    rh = np.clip(rng.normal(.7, rh_sd), .2, 1) if rh_sd else .7
    sp = wind_mean * rng.weibull(2) / .8862; th = rng.uniform(0, 2*np.pi)
    e = dict(ERAS[era])
    if snr is not None: e['snr'] = snr
    x, s = record(site, rng, T, rh, (sp*np.cos(th), sp*np.sin(th)), e,
                  T + rng.normal(0, bronze_sd), rng.normal(0, 1, 3) * pos_sd, force_speed=speed)
    g, d, q = analyse(x, d0)
    return T, solve_T(g*d/(g0*d0), True), solve_T(d/d0, False), s, sp, q
