# Archive: the students' exploratory work

These files are kept for the record. **Their conclusions are superseded** by `paper_analysis/`.

| File | What it is |
|---|---|
| `Data Analyser - Kavee.ipynb` | The original exploratory notebook (7 October 2025). |
| `Data Analyser from Kavee.ipynb` | Its last version (19 October 2025), with the 1 A / 2 A / 4 A comparison, energy-loss, ESPEN and simulation-vs-experiment sections. |
| `Lab_Report_Summary.md` | The first lab-report summary (September 2025). |

Why the conclusions do not hold:

- The displacement sensor updates only about 60 times a second. The "waveform distortion" and harmonic content
  that these notebooks read as energy dissipation by the water come from that staircase, not from the water.
- The "energy loss" percentages compare wet runs with a dry baseline that mixes the three drive levels, and
  include the sensor's constant offset.
- The "experimental" energy-loss values in the simulation comparison (65.2 %, 58.3 %, ...) were typed in, not
  computed from the recordings.

The notebooks will not run as they are: the helper scripts they came with were removed. Everything that was
removed is still available at the git tag `pre-cleanup` (`git checkout pre-cleanup -- <file>`). Local folder
paths in the saved outputs were replaced by `.` and `~`.
