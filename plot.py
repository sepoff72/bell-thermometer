import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile
from bellsim import *
d = np.load("results.npz"); B, O, INK, MUT = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUT, "xtick.color": MUT, "ytick.color": MUT,
  "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc", "axes.grid": True, "grid.color": "#eeeeee", "axes.axisbelow": True})
fig, ax = plt.subplots(1, 3, figsize=(17, 6.2)); fig.subplots_adjust(left=.05, right=.98, top=.74, bottom=.12, wspace=.42)
def head(a, t, s): a.text(0, 1.11, t, transform=a.transAxes, fontsize=13, weight="bold"); a.text(0, 1.045, s, transform=a.transAxes, color=MUT)
a = ax[0]; v = [-.06, -.04, -.02, 0, .02, .04, .06]; r = np.array([d[f"speed|{k}" if k else "speed|0"][0] for k in v]); x = np.array(v) * 100
a.axhline(20, color=MUT, lw=1, ls=":"); a.text(6, 15.5, "true: 20 °C", color=MUT, ha="right")
a.plot(x, r[:, 2], "-o", color=O, lw=2, ms=8); a.plot(x, r[:, 1], "-o", color=B, lw=2, ms=8)
a.text(2.6, 43, "echo only", ha="right"); a.text(-6, 25, "pitch × echo")
a.set(xlabel="playback speed error (%)", ylabel="estimated temperature (°C)"); head(a, "The bell cancels playback-speed errors", "One scene, replayed at seven speeds")
a = ax[1]; r = d["era|1930s disc"]; r = r[r[:, 5] > 1.3]
a.plot([-8, 33], [-8, 33], color=MUT, lw=1, ls=":")
a.scatter(r[:, 0], r[:, 2], s=64, color=O, ec="white", lw=1.5, label="echo only"); a.scatter(r[:, 0], r[:, 1], s=64, color=B, ec="white", lw=1.5, label="pitch × echo")
a.legend(frameon=False, loc="upper left"); a.set(xlabel="true temperature (°C)", ylabel="estimated temperature (°C)")
head(a, "Simulated 1930s discs", f"{len(r)} of 120 recordings passed the confidence check")
a = ax[2]; rows = [("Calm, mic ±10 cm", "wind|0"), ("Wind 2.5 m/s", "wind|2.5"), ("Wind 5 m/s", "wind|5"), ("Wind 10 m/s", "wind|10"), ("Mic exact", "pos|0"), ("Mic ±30 cm", "pos|0.3"), ("Mic ±1 m", "pos|1")]
y = [0, 1, 2, 3, 4.6, 5.6, 6.6]
for (n, k), yy in zip(rows, y):
    r = d[k]; r = r[r[:, 5] > 1.3]; m = np.median(abs(r[:, 1] - r[:, 0])); a.barh(yy, m, .55, color=B); a.text(m + .05, yy, f"{m:.1f}", va="center")
a.set_yticks(y, [n for n, _ in rows]); a.invert_yaxis(); a.grid(axis="y", visible=False); a.tick_params(axis="y", length=0); a.set_xlim(0, 3.1)
a.set(xlabel="median error (°C), simulated 1950s tape"); head(a, "Wind and mic position limit accuracy", "Wind rows use mic ±10 cm; mic rows use wind 2.5 m/s")
fig.text(.05, .94, "Bell Thermometer: recovering air temperature from simulated recordings", fontsize=17, weight="bold")
fig.text(.05, .895, "All data simulated. Bell, site, wind and equipment values are assumptions, not measurements.", color=MUT)
fig.savefig("results.png", dpi=150, facecolor="white")
rng = np.random.default_rng(3); s = Site(rng)
x, _ = record(s, rng, 20, .7, (2, 1), ERAS["1930s disc"], 20, dur=4)
wavfile.write("sample_1930s.wav", FS, (x / abs(x).max() * 30000).astype(np.int16))
