# Critical Insights for AI Assistants: Water-in-Ball Analysis

## 🚨 CHECK THE MEASUREMENT CHAIN FIRST

**CRITICAL INSIGHT**: The displacement sensor in this experiment updates only about 60 times a second (60.57 Hz). The 1 kHz recording is a staircase. Waveform distortion and extra frequencies in the 1 kHz stream come from the sensor, NOT from the water.

An earlier version of this file said that energy dissipation shows up as waveform distortion. That was wrong for these data: the re-analysis in `paper_analysis/` and three independent reviews showed the distortion is an instrument artefact.

### Application Rule:
- **Before interpreting a waveform or spectrum**: check how often the sensor value really changes (look for runs of repeated samples)
- **The only reliable observable** is the amplitude at the known drive frequency, below about 24 Hz, computed at the sensor's own sample instants (`paper_analysis/wsd.py`)
- **40 Hz runs are aliased** to about 20.6 Hz; 30 Hz runs sit on the sensor's Nyquist limit
- **Do not fit harmonic, sub-harmonic or multi-component models** to the 1 kHz stream

### Example:
```
Shaker (16 Hz) -> Ball (16 Hz) -> sensor (one new value every 16.5 ms) -> DAQ (1000 samples/s)
Extra lines at 60.57 +/- 16 Hz = sensor staircase, not water sloshing
```

## 🔬 KNOW WHAT THE DATA CAN SUPPORT

**CRITICAL INSIGHT**: This data set cannot give a damping ratio, an energy-loss percentage, or even the sign of the water effect. Do not report any of them.

### Why:
- **No calibration**: amplitudes are in sensor volts, and the sensor gain changes with its operating point (mean voltage)
- **Dry and wet runs were recorded in different set-ups**, dry always first, with no repeats. A sphere holding 0.3 g of water changes by 7-10 % between sessions on its own
- **The independent unit is the sphere (6)**, not the recording (311). Intervals must be computed over spheres
- **No force or phase channel, no free decay**: dissipation cannot be computed
- **Every drive frequency was 1.6-14 times the sloshing frequency**: a liquid damper only works near that resonance
- **The 4 A pass is saturated**: compare fill states at equal drive level

### Application Rule:
- **Compare fill states by matched ratios** (same sphere, frequency and level), for several assumed gain laws
- **Half vs full** (recorded minutes apart) is the only clean comparison
- **State what is not known** instead of fitting a model to fill the gap

## 📊 REAL DATA ALWAYS

**CRITICAL INSIGHT**: Never use mock or synthetic data. Always process actual experimental measurements.

### Application Rule:
- **Verify data source**: Show exact file names and data points
- **Process real measurements**: No synthetic signals
- **Document data pipeline**: From CSV to analysis

### Verification Pattern:
```python
print(f"Loaded {len(time)} data points from {csv_filename}")
print(f"Time range: {time[0]:.3f}s to {time[-1]:.3f}s")
print(f"Sample rate: {1/(time[1]-time[0]):.1f} Hz")
```

## 🎯 USER DOMAIN EXPERTISE

**CRITICAL INSIGHT**: User understands the physical system better than AI. Listen to domain expertise.

### Application Rule:
- **Treat user as domain expert**: They know the physics
- **Build on user insights**: Don't dismiss physical understanding
- **Implement user suggestions**: Especially when they identify fundamental flaws

### Example Pattern:
```
User: "The shaker forces the ball to follow its frequency"
AI: "You're absolutely right - let me implement waveform distortion analysis"
```

## 📈 COMPREHENSIVE VISUALIZATION

**CRITICAL INSIGHT**: Visualization must be comprehensive and inline in notebooks.

### Application Rule:
- **Multi-panel layouts**: Show multiple perspectives
- **Inline display**: Use %matplotlib inline
- **Physical interpretation**: Label components with physical meaning

### Implementation:
```python
%matplotlib inline
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
# 6 panels: components, superposition, comparison, contributions, parameters, dissipation
```

## ⚡ ENERGY CONSERVATION PRINCIPLE

**CRITICAL INSIGHT**: Energy dissipation must manifest somewhere. Look for where energy goes.

### Application Rule:
- **Quantify energy dissipation**: Calculate damping coefficients
- **Identify dissipation mechanisms**: Friction, viscosity, structural damping
- **Validate energy balance**: Total energy = input - dissipated

### Metrics:
```python
# Energy dissipation rate
dissipation_rate = zeta * omega * (amplitude^2 / 2)
# Decay time
decay_time = 1 / (zeta * omega)
```

## 🔄 ITERATIVE REFINEMENT

**CRITICAL INSIGHT**: Build analysis incrementally based on user feedback.

### Application Rule:
- **Start simple**: Basic models first
- **Add complexity gradually**: When simple models fail
- **Respond to feedback**: Implement user suggestions immediately
- **Preserve progress**: Don't rewrite everything

### Pattern:
```
Simple model → User feedback → Improved model → User feedback → Final model
```

## 🧪 HYPOTHESIS-DRIVEN ANALYSIS

**CRITICAL INSIGHT**: Formulate testable hypotheses before analysis.

### Application Rule:
- **State hypotheses clearly**: What are you testing?
- **Design tests**: How will you validate?
- **Interpret results**: What do the results mean?
- **Draw conclusions**: What did you learn?

### Framework:
```
Observation → Hypothesis → Prediction → Test → Results → Conclusion
```

## 🚫 COMMON PITFALLS TO AVOID

### 1. Trusting the Raw Waveform
- **Problem**: Reading the staircase of a slow sensor as distortion, harmonics or sloshing
- **Solution**: Characterise the sensor first; use only the drive-frequency amplitude

### 2. Claiming More Than the Design Allows
- **Problem**: Damping or "energy loss" figures from uncalibrated, unrepeated runs in different set-ups
- **Solution**: Matched ratios, intervals over spheres, and a plain statement of what cannot be concluded

### 3. Using Mock Data
- **Problem**: Testing with synthetic signals
- **Solution**: Always use real experimental data

### 4. Poor Visualization
- **Problem**: Charts in separate windows, generic labels
- **Solution**: Inline display with physical interpretation

### 5. Dismissing User Expertise
- **Problem**: Ignoring user's domain knowledge
- **Solution**: Treat user as domain expert and build on their insights

## 🎯 SUCCESS PATTERNS

### 1. Listen → Understand → Implement
- Listen to user insights
- Understand the physical system
- Implement user suggestions

### 2. Simple → Complex → Interpret
- Start with simple models
- Add complexity when needed
- Provide physical interpretation

### 3. Verify → Validate → Communicate
- Verify data sources
- Validate results
- Communicate clearly

---
*Critical insights for AI assistants working on scientific analysis*
