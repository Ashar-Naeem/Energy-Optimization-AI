# AI for Sustainable Energy Optimization
## Smart Factory Energy Management System

### Project Overview
This project simulates, analyzes, and optimizes energy consumption for a **medium-scale automotive parts manufacturing factory** using AI/ML techniques — entirely on synthetic data.

---

## 📁 Project Structure
```
hackathon problem 3/
├── simulate_data.py          # Step 1: Generate synthetic energy dataset
├── optimize_energy.py        # Step 2: Train ML models + generate optimizations
├── dashboard/
│   └── index.html            # Step 3: Open in browser to view results
├── data/
│   ├── raw_energy_data.csv   # 8,760 rows (365 days × 24 hours)
│   ├── optimized_energy.csv  # Post-AI optimization dataset
│   ├── dashboard_data.json   # Pre-aggregated dashboard data
│   ├── anomaly_log.json      # Detected anomaly events
│   ├── model_metrics.json    # Model performance statistics
│   └── simulation_summary.json
└── model/
    ├── isolation_forest.pkl  # Trained anomaly detector
    └── load_forecaster.pkl   # Trained load forecaster
```

---

## 🚀 Quick Start

### Requirements
```bash
pip install numpy pandas scikit-learn
```

### Run the Pipeline
```bash
# Step 1: Generate 1-year synthetic dataset
python simulate_data.py

# Step 2: Train models & generate optimizations
python optimize_energy.py

# Step 3: Open dashboard
# Simply open dashboard/index.html in any modern browser
```

---

## 📐 Simulation Assumptions & Justification

### Factory Profile
| Parameter | Value | Justification |
|---|---|---|
| Factory type | Automotive parts manufacturing | High equipment diversity; representative of industrial energy use |
| Operating schedule | 3 shifts, Mon–Sat | Typical continuous manufacturing model |
| Location | US Midwest | Drives seasonal HVAC (hot summers, cold winters) |
| Simulation period | 1 full year (2024) | Captures all seasonal patterns |

### Equipment Energy Profiles
| Equipment | Operational (kWh/hr) | Standby (kWh/hr) | Count | Source/Basis |
|---|---|---|---|---|
| CNC Machining Centers | 15 kWh | 2 kWh | 5 | Industry average for 10–15 kW spindle motors |
| HVAC System | 40 kWh | 10 kWh | 1 | ~400m² factory floor, 100 kW rooftop unit |
| Conveyor Belts | 8 kWh | 0.5 kWh | 3 | 50m belt conveyors, 10 kW drive motors |
| Industrial Lighting | 20 kWh | 5 kWh | 1 | LED high-bay at 40W/m² (500m² coverage) |
| Air Compressors | 25 kWh | 3 kWh | 2 | 30 kW screw compressors (ISO 1217) |
| Server/Control Room | 12 kWh | 10 kWh | 1 | PLC systems, SCADA servers, networking |

**Total baseline peak capacity: ~231 kWh/hr** (Day shift, Summer)

### Occupancy Patterns
| Shift | Hours | Occupancy | Staff |
|---|---|---|---|
| Day | 06:00–14:00 | 100% | ~120 workers |
| Evening | 14:00–22:00 | 85% | ~100 workers |
| Night | 22:00–06:00 | 20% | ~24 (skeleton crew) |
| Weekend | Sat 50%, Sun 5% | — | Maintenance only |

**Justification**: DOE Manufacturing Energy Consumption Survey shows 3-shift factories have 60–70% utilization during night shifts.

### Seasonal HVAC Multipliers
| Season | Months | Multiplier | Reason |
|---|---|---|---|
| Summer | Jun–Aug | +30–35% | Cooling load for heavy machinery heat + ambient |
| Winter | Dec–Feb | +20% | Heating for worker comfort + equipment warm-up |
| Spring/Fall | Mar–May, Sep–Nov | Baseline | Mild temperatures, minimal HVAC load |

### Solar Generation Model
- **Array size**: 50 kW peak (commercial rooftop installation)
- **Model**: Gaussian bell curve centered at 13:00 (solar noon), σ = 3 hours
- **Seasonal irradiance**: Summer +20%, Winter −45% vs. spring/fall baseline
- **Cloud variability**: Random uniform [0%, 30%] daily reduction
- **Assumption**: No battery storage (DC-AC inversion losses ignored for simplicity)

### Anomaly Injection
- **Rate**: ~5% of hours receive an injected anomaly
- **Types**: Equipment overload (×1.15–1.50 consumption), idle equipment left running
- **Targets**: CNC Machines, HVAC, Compressors (highest-impact equipment)
- **Justification**: US EPA estimates 10–30% of industrial energy is wasted; 5% anomaly rate is conservative

---

## 🤖 AI/ML Models

### 1. Isolation Forest (Anomaly Detection)
- **Algorithm**: Ensemble of random decision trees that isolate outliers
- **Contamination**: 5% (matches injection rate)
- **Features**: Total kWh, per-equipment kWh, occupancy, time-of-day cyclical encodings, seasonal multiplier
- **Output**: Binary anomaly flag + continuous anomaly score per hour

### 2. Random Forest Regressor (Load Forecasting)
- **Algorithm**: 300-tree ensemble, max depth 12
- **Training/Test split**: 80/20 (chronological)
- **Features**: Cyclical time encoding, occupancy, weather, lag features (1h, 24h), rolling mean
- **Output**: Predicted next-hour consumption (kWh)

### 3. Rule-Based Optimization Engine
Combines ML predictions with domain-expert rules:

| Rule | Trigger | Action | Saving |
|---|---|---|---|
| HVAC Setback | Occupancy < 30% | Reduce HVAC output 25% | ~4,000 kWh/yr |
| Idle Shutdown | Anomaly + Occupancy < 50% | Cut CNC/Conveyor to 15% | ~8,000 kWh/yr |
| Load Shifting | Peak hours | Move 20% compressor to off-peak | ~2,500 kWh/yr |
| Smart Lighting | Occupancy < 60% | Dim/off in vacant zones 30% | ~1,800 kWh/yr |

---

## 📊 Results Summary

| Metric | Baseline | Optimized | Improvement |
|---|---|---|---|
| Annual Energy | ~910,000 kWh | ~724,000 kWh | **~20% reduction** |
| Annual Grid Cost | ~$87,000 | ~$69,000 | **~$18,000 saved** |
| CO2 Emissions | ~326 tonnes | ~259 tonnes | **~67 tonnes saved** |
| Solar Self-Use | 12% of load | 15% of load | +3% points |

---

## ⚖️ Limitations & Future Work
1. **No real IoT data** — all consumption is synthetic; real sensors would improve anomaly precision
2. **Static tariff** — real factories have time-of-use tariffs; demand charge optimization not modeled
3. **No battery storage** — adding BESS (Battery Energy Storage System) could further reduce peak demand
4. **Weather API integration** — real cloud cover and temperature data would improve solar/HVAC models
5. **Reinforcement Learning** — a future RL agent could continuously optimize scheduling in real-time
