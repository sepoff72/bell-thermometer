# Bell Thermometer

**Can an old recording of a bell tell us how warm the air was that day?**

This is a simulation of an idea, not a proven method. It has not yet been tested on a real bell or a real archival recording.

## The idea

Sound travels about 0.17% faster for each 1 °C of warming, so an echo returns slightly sooner on a warm day. If a recording captures a bell and its echo off a building, and both still stand, the echo delay should reveal the air temperature.

The obstacle is that old discs and tapes rarely play back at exactly the right speed, which distorts the delay. The bell itself can correct this:

> **bell pitch × echo delay = number of bell vibrations between the strike and the echo**

Playing a recording too fast raises the pitch and shortens the delay by the same factor, so the product does not change. What remains depends mainly on air temperature. The bell's own pitch also shifts with temperature, but roughly ten times less, and the estimator corrects for it.

## Results (all simulated)

![Three charts of simulated results](results.png)

| Simulated equipment | Passed confidence check | Median error | Within 2 °C | Median error, echo alone |
|---|---|---|---|---|
| 1930s disc | 105 of 120 | 0.65 °C | 90% | 7.4 °C |
| 1950s tape | 117 of 120 | 0.65 °C | 94% | 3.2 °C |
| Modern | 100 of 120 | 0.63 °C | 92% | 0.8 °C |

"Median error" and "Within 2 °C" cover only recordings that passed the confidence check. "Echo alone" covers all 120. Two disc and two modern recordings passed the check but were still wrong by more than 5 °C.

## Limits

- **Microphone position:** an uncertainty of 1 m per axis raises the median error to 2.7 °C.
- **Wind:** median error is 1.1 °C at a mean wind of 5 m/s and 2.1 °C at 10 m/s. A uniform wind nearly cancels; gusts and changes with height do not.
- **Noise:** it works down to a signal-to-noise ratio of about 20 dB, is patchy at 15 dB and fails by 10 dB.
- **Unknown position:** with the microphone known only to ±3 m per axis, six echoes recover the temperature to 0.6 °C (median), but three leave 3.1 °C. This test assumes every echo is correctly identified.
- **Reference visit:** the method needs a clean modern recording from the same spot, with the bell and building unchanged.

## Assumptions

The bell, site, wind and equipment values are plausible choices, not measurements. They include:

- one large facade 90 m from the bell, giving one clear main echo
- a bronze pitch change of −0.017% per °C
- path-averaged gusts of 25% of mean wind speed on each leg
- a speed error (standard deviation) of 2% for discs and 1% for tape

Real sites will be messier.

## Run it

```
pip install numpy scipy matplotlib
python run.py          # main experiments, about a minute on 4 cores; writes results.npz
python plot.py         # writes results.png and sample_1930s.wav
python multiecho.py    # unknown microphone position test
```

| File | Purpose |
|---|---|
| `bellsim.py` | Audio synthesis and the temperature estimator |
| `run.py` | Monte Carlo experiments |
| `multiecho.py` | Solving for microphone position using several echoes |
| `plot.py` | Chart and sample audio |

## Is it new?

Measuring air temperature with sound is well established. A brief web search found no earlier use of a bell's pitch to cancel playback-speed error and recover past temperatures. That was not a full literature or patent search. The closest precursor found was a [wartime story about Big Ben](https://airminded.org/2019/01/16/a-tall-tale-of-big-ben/) and gleaning weather from its live broadcasts.

If you know of prior work, please open an issue.

## Next step

Record one real bell from one marked spot on a cold day and a warm day, and compare the estimates with a thermometer.

## How this was made

The idea, code and text were developed with substantial help from Claude, an AI assistant. They have not been peer reviewed.

## License

MIT. See [LICENSE](LICENSE).
