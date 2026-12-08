# Water-filled hollow spheres as vibration dampers

Shaker experiment: hollow 3D-printed spheres (10–100 mm) tested dry, half-filled and full of water,
at 6–40 Hz and three shaker currents (1 A, 2 A, 4 A).

```
data/<size> mm/<size> mm <dry|half|full>/<f> Hz/<date time>/Analog - ....csv   raw USB-205 recordings (1000 S/s)
simulation/ansys-fluent/*.mpeg                                                  Fluent sloshing animations (half-filled)
paper_analysis/wsd.py                 analysis library
paper_analysis/Paper_Analysis.ipynb   analysis notebook: raw data -> figures/ and tables/
paper_analysis/make_paper.py          paper generator: tables/ + figures/ -> paper/paper.tex -> paper/paper.pdf
paper_analysis/paper_config.toml      authors and apparatus details (not in the data files)
paper_analysis/paper/template.tex     manuscript text; numbers are filled in by make_paper.py
paper_analysis/paper/paper.pdf        the current draft
archive/                              the students' exploratory notebooks (superseded, kept for the record)
```

## What the analysis found

- The displacement sensor updates only about 60 times a second, so the 1 kHz recordings are staircases. The
  "waveform distortion" that the earlier notebooks read as energy loss comes from the sensor, not the water.
- The one reliable measurement is the amplitude at the drive frequency, below about 24 Hz.
- Half-filled and full spheres show no detectable difference.
- Dry and wet runs were recorded in different set-ups with an uncalibrated sensor, so neither the size nor
  the sign of a water effect is established, and no damping figure can be derived.
- Every drive frequency was 1.6-14 times the sloshing frequency. A liquid damper works near that resonance,
  so the experiment needs to be redone at a few hertz (about 2-13 Hz, depending on sphere size) with a
  calibrated, faster sensor. The paper lists how.

## Building the paper

```
pip install -r requirements.txt          # a LaTeX distribution with latexmk is needed for the PDF
cd paper_analysis
python make_paper.py --run-analysis      # raw data -> notebook -> tables/figures -> paper.pdf (~2 min)
python make_paper.py                     # rebuild the paper from the existing tables (seconds)
```

- Every number in the PDF is computed from the recordings at build time; none is typed into the text.
- Facts that are not in the data (authors' full names, shaker, sensor, wall thickness, ...) go in
  `paper_config.toml`. Empty entries appear in the PDF as red placeholders and are listed at the end of the build.
- To change the wording, edit `paper/template.tex`. The script checks the qualitative statements made
  there against the current numbers and stops if one no longer holds.
- `paper/` is self-contained (tex, bib, figures) and can be uploaded to Overleaf as is.

## History

The earlier exploratory scripts, reports and notebooks were removed from the working tree; the two main
notebooks and the first lab report are in `archive/`. Everything else is preserved at the git tag
`pre-cleanup` (`git checkout pre-cleanup -- <file>` restores any file).
