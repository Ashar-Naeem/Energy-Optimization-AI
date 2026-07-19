"""
simulate_data.py
================
Synthetic Energy Dataset Generator for Smart Factory Environment
Hackathon Problem 3: AI for Sustainable Energy Optimization

DOCUMENTED ASSUMPTIONS:
-----------------------
Factory Type    : Medium-scale manufacturing (automotive parts)
Operating Model : 3 shifts/day, 5 days/week (Mon–Fri) + reduced Sat
Location        : US Midwest (affects seasonal heating/cooling)
Grid Rate       : $0.12 / kWh (industrial tariff)
CO2 Factor      : 0.4 kg CO2 / kWh (US average grid)
Solar Array     : 50 kW peak rooftop installation

Equipment baseline kWh (per operational hour):
  CNC Machines x5    : 15 kWh each = 75 kWh total
  HVAC System        : 40 kWh peak operational / 10 kWh standby
  Conveyor Belts x3  : 8 kWh each = 24 kWh total
  Industrial Lighting: 20 kWh operational / 5 kWh standby
  Compressors x2     : 25 kWh each = 50 kWh total
  Server/Control Room: 12 kWh (constant, 24/7)

Shift Schedule:
  Day Shift    : 06:00–14:00 (100% occupancy)
  Evening Shift: 14:00–22:00 (85% occupancy)
  Night Shift  : 22:00–06:00 (20% skeleton crew)

Seasonal HVAC Multipliers:
  Summer (Jun–Aug): +30% (cooling load)
  Winter (Dec–Feb): +20% (heating load)
  Spring/Fall     : baseline (100%)

Solar Generation Model:
  Peak output: 50 kW at solar noon (12:00)
  Generation window: 06:00–20:00 (bell curve)
  Seasonal irradiance: Summer +40%, Winter -40%
  Random cloud cover: 0–30% reduction (daily variability)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os
import json

# ── Reproducibility ─────────────────────────────────────────────────────────
np.random.seed(42)

# ── Constants ────────────────────────────────────────────────────────────────
GRID_RATE       = 0.12      # $/kWh
CO2_PER_KWH     = 0.40      # kg/kWh
SOLAR_PEAK_KW   = 50.0      # kW peak solar

# Equipment profile: {name: (operational_kWh, standby_kWh, count)}
EQUIPMENT = {
    "CNC_Machines":     (15.0,  2.0,  5),
    "HVAC":             (40.0, 10.0,  1),
    "Conveyor_Belts":   ( 8.0,  0.5,  3),
    "Lighting":         (20.0,  5.0,  1),
    "Compressors":      (25.0,  3.0,  2),
    "Server_Room":      (12.0, 10.0,  1),  # always "standby" rate (constant)
}

# Seasonal multipliers for HVAC (month -> multiplier)
SEASONAL_HVAC = {
    1: 1.20,  # Jan - Winter
    2: 1.20,  # Feb - Winter
    3: 1.00,  # Mar - Spring
    4: 1.00,  # Apr - Spring
    5: 1.05,  # May - Late Spring
    6: 1.30,  # Jun - Summer
    7: 1.35,  # Jul - Peak Summer
    8: 1.30,  # Aug - Summer
    9: 1.05,  # Sep - Early Fall
    10: 1.00, # Oct - Fall
    11: 1.05, # Nov - Early Winter
    12: 1.15, # Dec - Winter
}

# Solar irradiance seasonal multipliers
SOLAR_SEASONAL = {
    1: 0.55, 2: 0.65, 3: 0.80, 4: 0.90, 5: 1.00, 6: 1.15,
    7: 1.20, 8: 1.15, 9: 0.95, 10: 0.80, 11: 0.65, 12: 0.50,
}


def get_shift_occupancy(hour: int, is_weekday: bool, is_saturday: bool) -> float:
    """Return occupancy fraction [0–1] for a given hour."""
    if not is_weekday and not is_saturday:
        return 0.05   # Sunday - nearly empty (security only)
    
    sat_scale = 0.50 if is_saturday else 1.0
    
    if 6 <= hour < 14:   # Day shift
        return 1.00 * sat_scale
    elif 14 <= hour < 22: # Evening shift
        return 0.85 * sat_scale
    else:                  # Night shift
        return 0.20 * sat_scale


def compute_equipment_power(hour: int, occupancy: float, hvac_mult: float,
                             anomaly: dict) -> dict:
    """
    Compute per-equipment kWh consumption for one hour.
    Server room runs at standby rate (constant).
    All other equipment scales with occupancy.
    Anomaly dict can spike specific equipment.
    """
    breakdown = {}
    for name, (op_kwh, standby_kwh, count) in EQUIPMENT.items():
        if name == "Server_Room":
            # Always running (between standby and operational)
            base = standby_kwh + (op_kwh - standby_kwh) * 0.6
            breakdown[name] = base * count
        elif name == "HVAC":
            base = standby_kwh + (op_kwh - standby_kwh) * occupancy
            base *= hvac_mult
            breakdown[name] = base * count
        elif name == "Lighting":
            # Lights on during any occupied shift; dim during night
            if occupancy > 0.15:
                base = op_kwh * occupancy + standby_kwh * (1 - occupancy)
            else:
                base = standby_kwh
            breakdown[name] = base * count
        else:
            base = standby_kwh + (op_kwh - standby_kwh) * occupancy
            breakdown[name] = base * count
        
        # Apply anomaly spike if flagged
        if name in anomaly:
            breakdown[name] *= anomaly[name]
    
    return breakdown


def compute_solar_kw(hour: int, month: int, cloud_cover: float) -> float:
    """
    Bell-curve solar model peaking at 12:00 (solar noon).
    Returns kWh generated in that hour.
    """
    if hour < 6 or hour >= 20:
        return 0.0
    # Gaussian centred at 13 (1pm), std=3h
    gen = SOLAR_PEAK_KW * np.exp(-0.5 * ((hour - 13) / 3.0) ** 2)
    gen *= SOLAR_SEASONAL.get(month, 1.0)
    gen *= (1.0 - cloud_cover)
    return max(0.0, gen)


def inject_anomaly(hour: int, day_of_year: int) -> dict:
    """
    Randomly inject energy anomalies (overheating, idle equipment left on).
    Returns a dict of {equipment_name: multiplier} — >1 means overconsumption.
    """
    anomaly = {}
    # ~5% chance per hour of an anomaly
    if np.random.random() < 0.05:
        targets = ["CNC_Machines", "HVAC", "Compressors"]
        target  = np.random.choice(targets)
        spike   = np.random.uniform(1.15, 1.50)   # 15–50% overconsumption
        anomaly[target] = spike
    return anomaly


def generate_dataset(start_date: str = "2024-01-01",
                      days: int = 365) -> pd.DataFrame:
    """
    Generate a full synthetic hourly energy dataset.
    Returns a DataFrame with one row per hour.
    """
    records = []
    base_dt = datetime.strptime(start_date, "%Y-%m-%d")
    
    # Pre-generate daily cloud cover (same cloud cover all day for simplicity)
    cloud_cover_by_day = {d: np.random.uniform(0.0, 0.30) for d in range(days)}
    
    anomaly_log = []
    
    for day_idx in range(days):
        current_date = base_dt + timedelta(days=day_idx)
        month        = current_date.month
        weekday      = current_date.weekday()   # 0=Mon … 6=Sun
        is_weekday   = weekday < 5
        is_saturday  = weekday == 5
        hvac_mult    = SEASONAL_HVAC[month]
        cloud        = cloud_cover_by_day[day_idx]
        
        for hour in range(24):
            occupancy = get_shift_occupancy(hour, is_weekday, is_saturday)
            anomaly   = inject_anomaly(hour, day_idx)
            breakdown = compute_equipment_power(hour, occupancy, hvac_mult, anomaly)
            solar_kw  = compute_solar_kw(hour, month, cloud)
            
            # Add Gaussian noise (±3%) to total
            total_raw = sum(breakdown.values())
            noise     = np.random.normal(0, total_raw * 0.03)
            total_kwh = max(0.0, total_raw + noise)
            
            # Net grid consumption (subtract solar, can't go below 0)
            solar_kwh     = min(solar_kw, total_kwh)  # can't exceed total load
            grid_kwh      = max(0.0, total_kwh - solar_kwh)
            
            # Flag anomaly
            has_anomaly   = len(anomaly) > 0
            anomaly_equip = list(anomaly.keys())[0] if has_anomaly else None
            
            record = {
                "timestamp":          current_date + timedelta(hours=hour),
                "date":               current_date.date(),
                "hour":               hour,
                "month":              month,
                "weekday":            current_date.strftime("%A"),
                "is_weekday":         is_weekday,
                "occupancy_pct":      round(occupancy * 100, 1),
                "season":             get_season(month),
                "cloud_cover_pct":    round(cloud * 100, 1),
                # Equipment breakdown
                "cnc_machines_kwh":   round(breakdown["CNC_Machines"], 2),
                "hvac_kwh":           round(breakdown["HVAC"], 2),
                "conveyor_belts_kwh": round(breakdown["Conveyor_Belts"], 2),
                "lighting_kwh":       round(breakdown["Lighting"], 2),
                "compressors_kwh":    round(breakdown["Compressors"], 2),
                "server_room_kwh":    round(breakdown["Server_Room"], 2),
                # Totals
                "total_kwh":          round(total_kwh, 2),
                "solar_kwh":          round(solar_kwh, 2),
                "grid_kwh":           round(grid_kwh, 2),
                # Flags
                "has_anomaly":        has_anomaly,
                "anomaly_equipment":  anomaly_equip,
                "hvac_multiplier":    round(hvac_mult, 2),
            }
            records.append(record)
            
            if has_anomaly:
                anomaly_log.append({
                    "timestamp": str(record["timestamp"]),
                    "equipment": anomaly_equip,
                    "multiplier": round(list(anomaly.values())[0], 3)
                })
    
    df = pd.DataFrame(records)
    return df, anomaly_log


def get_season(month: int) -> str:
    if month in [12, 1, 2]:  return "Winter"
    if month in [3, 4, 5]:   return "Spring"
    if month in [6, 7, 8]:   return "Summer"
    return "Fall"


def print_summary(df: pd.DataFrame):
    print("\n" + "="*60)
    print("  SIMULATION SUMMARY — Smart Factory Energy Dataset")
    print("="*60)
    print(f"  Total records      : {len(df):,} hours ({len(df)//24} days)")
    print(f"  Date range         : {df['date'].min()} → {df['date'].max()}")
    print(f"  Total consumption  : {df['total_kwh'].sum():,.0f} kWh")
    print(f"  Total solar gen    : {df['solar_kwh'].sum():,.0f} kWh")
    print(f"  Total grid draw    : {df['grid_kwh'].sum():,.0f} kWh")
    print(f"  Anomaly events     : {df['has_anomaly'].sum():,} hours")
    print(f"  Avg hourly consume : {df['total_kwh'].mean():.1f} kWh")
    print(f"  Peak hour consume  : {df['total_kwh'].max():.1f} kWh")
    print(f"\n  By Season:")
    season_stats = df.groupby("season")["total_kwh"].mean().round(1)
    for season, avg in season_stats.items():
        print(f"    {season:<8}: {avg:>6.1f} kWh/hr avg")
    print("="*60 + "\n")


if __name__ == "__main__":
    print("Generating synthetic energy dataset...")
    os.makedirs("data", exist_ok=True)
    
    df, anomaly_log = generate_dataset(start_date="2024-01-01", days=365)
    
    # Save main dataset
    df.to_csv("data/raw_energy_data.csv", index=False)
    print(f"✓ Saved: data/raw_energy_data.csv ({len(df):,} rows)")
    
    # Save anomaly log
    with open("data/anomaly_log.json", "w") as f:
        json.dump(anomaly_log, f, indent=2)
    print(f"✓ Saved: data/anomaly_log.json ({len(anomaly_log)} events)")
    
    # Save summary statistics
    summary = {
        "total_hours": len(df),
        "total_kwh": round(df["total_kwh"].sum(), 2),
        "total_solar_kwh": round(df["solar_kwh"].sum(), 2),
        "total_grid_kwh": round(df["grid_kwh"].sum(), 2),
        "anomaly_events": int(df["has_anomaly"].sum()),
        "avg_hourly_kwh": round(df["total_kwh"].mean(), 2),
        "peak_hourly_kwh": round(df["total_kwh"].max(), 2),
        "total_cost_usd": round(df["grid_kwh"].sum() * GRID_RATE, 2),
        "total_co2_kg": round(df["grid_kwh"].sum() * CO2_PER_KWH, 2),
    }
    with open("data/simulation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Saved: data/simulation_summary.json")
    
    print_summary(df)
