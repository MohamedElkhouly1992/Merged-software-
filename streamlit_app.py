import streamlit as st
import pandas as pd
import numpy as np
import json
import math
from pathlib import Path
from dataclasses import dataclass, asdict
import tempfile
import zipfile
from io import BytesIO

st.set_page_config(page_title="Reduced-Order-Model-ROM--Degradation", layout="wide")

# =========================================================
# Dataclasses
# =========================================================
@dataclass
class BuildingConfig:
    building_name: str = "Validation Building"
    building_type: str = "Educational / University"
    conditioned_area_m2: float = 4000.0
    floors: int = 4
    n_spaces: int = 40
    floor_to_floor_m: float = 3.2
    wall_u_value: float = 0.45
    roof_u_value: float = 0.30
    window_u_value: float = 2.20
    shgc: float = 0.35
    glazing_ratio: float = 0.28
    infiltration_ach: float = 0.45
    occupancy_density_p_m2: float = 0.08
    lighting_w_m2: float = 9.0
    equipment_w_m2: float = 11.0
    sensible_heat_per_person_w: float = 75.0
    aspect_ratio: float = 1.5
    occupied_start_hour: int = 8
    occupied_end_hour: int = 18

@dataclass
class HVACConfig:
    hvac_type: str = "VAV + DX cooling + gas heating"
    cooling_cop: float = 3.2
    heating_efficiency: float = 0.88
    airflow_m3_h_m2: float = 8.5
    fan_total_efficiency: float = 0.60
    fan_static_pressure_pa: float = 650.0
    pump_specific_w_m2: float = 1.3
    auxiliary_w_m2: float = 0.55
    cooling_setpoint_c: float = 24.0
    heating_setpoint_c: float = 20.0
    weekend_occupancy_factor: float = 0.18
    electricity_co2_kg_kwh: float = 0.55
    gas_co2_kg_kwh: float = 0.20
    weather_sensitivity_cop_per_c: float = 0.015
    weather_sensitivity_heat_per_c: float = 0.010
    rf_star: float = 0.35
    dp_clean_pa: float = 180.0
    dp_max_pa: float = 420.0
    deg_trigger: float = 0.55

SEVERITY_MULT = {
    "Mild": 0.70,
    "Moderate": 1.00,
    "Severe": 1.35,
    "High": 1.60,
}
STRATEGY_CFG = {
    "S0": {"maint_factor": 0.00, "flow_recovery": 0.00, "setpoint_shift_c": 0.00},
    "S1": {"maint_factor": 0.18, "flow_recovery": 0.10, "setpoint_shift_c": 0.20},
    "S2": {"maint_factor": 0.34, "flow_recovery": 0.18, "setpoint_shift_c": 0.30},
    "S3": {"maint_factor": 0.52, "flow_recovery": 0.28, "setpoint_shift_c": 0.40},
}
CLIMATE_LEVELS = {
    "C0_Baseline": {"temp_add": 0.0, "solar_mult": 1.00, "rh_add": 0.0},
    "C1_Warm": {"temp_add": 1.5, "solar_mult": 1.03, "rh_add": 1.0},
    "C2_Hot": {"temp_add": 3.0, "solar_mult": 1.06, "rh_add": 2.0},
    "C3_Extreme": {"temp_add": 5.0, "solar_mult": 1.10, "rh_add": 3.5},
}

# =========================================================
# Utilities
# =========================================================
def infer_col(cols, candidates):
    mapping = {str(c).strip().lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in mapping:
            return mapping[cand.lower()]
    return None

def read_csv_fallback(file_obj) -> pd.DataFrame:
    for enc in ["utf-8", "latin1", "cp1252", "ISO-8859-1"]:
        try:
            file_obj.seek(0)
            return pd.read_csv(file_obj, encoding=enc)
        except Exception:
            pass
    file_obj.seek(0)
    raise ValueError("Could not read CSV file.")

def aggregate_weather_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date_only"] = pd.to_datetime(out["Date/Time"]).dt.floor("D")
    daily = out.groupby("date_only", as_index=False).agg(
        T_amb_C=("T_amb_C", "mean"),
        RH_pct=("RH_pct", "mean"),
        GHI_Wm2=("GHI_Wm2", "sum"),
    )
    return daily.rename(columns={"date_only": "Date/Time"})

def read_epw(uploaded_file) -> pd.DataFrame:
    content = uploaded_file.getvalue().decode("utf-8", errors="ignore").splitlines()
    rows = []
    for line in content[8:]:
        parts = line.split(",")
        if len(parts) < 14:
            continue
        try:
            year = int(float(parts[0])); month = int(float(parts[1])); day = int(float(parts[2]))
            hour = int(float(parts[3])); dry = float(parts[6]); rh = float(parts[8]); ghi = float(parts[13])
        except Exception:
            continue
        hour0 = max(min(hour - 1, 23), 0)
        ts = pd.Timestamp(year=year, month=month, day=day, hour=hour0)
        rows.append({"Date/Time": ts, "T_amb_C": dry, "RH_pct": rh, "GHI_Wm2": ghi})
    if not rows:
        raise ValueError("No valid rows parsed from EPW.")
    return aggregate_weather_to_daily(pd.DataFrame(rows))

def read_weather_csv(uploaded_file) -> pd.DataFrame:
    df = read_csv_fallback(uploaded_file)
    df = df[[c for c in df.columns if not str(c).startswith("Unnamed")]].copy()
    d = infer_col(df.columns, ["Date/Time", "date", "timestamp", "datetime"])
    t = infer_col(df.columns, ["Outdoor Dry-Bulb Temperature", "Outside Dry-Bulb Temperature", "T_amb_C", "temperature", "temp"])
    rh = infer_col(df.columns, ["Relative Humidity", "Outside Relative Humidity", "RH_pct", "humidity", "rh"])
    ghi = infer_col(df.columns, ["Global Solar Radiation", "Global Horizontal Solar", "GHI_Wm2", "ghi"])
    direct = infer_col(df.columns, ["Direct Normal Solar", "Direct Solar", "Direct Normal Radiation"])
    diffuse = infer_col(df.columns, ["Diffuse Horizontal Solar", "Diffuse Solar", "Diffuse Radiation"])
    if d is None or t is None:
        raise ValueError("Weather CSV must contain date/time and dry-bulb temperature.")
    if ghi is not None:
        solar = pd.to_numeric(df[ghi], errors="coerce")
    else:
        solar = pd.Series([0.0] * len(df))
        if direct is not None:
            solar = solar + pd.to_numeric(df[direct], errors="coerce").fillna(0)
        if diffuse is not None:
            solar = solar + pd.to_numeric(df[diffuse], errors="coerce").fillna(0)
    if rh is not None:
        rh_series = pd.to_numeric(df[rh], errors="coerce")
    else:
        rh_series = pd.Series([60.0] * len(df))
    out = pd.DataFrame({
        "Date/Time": pd.to_datetime(df[d], errors="coerce"),
        "T_amb_C": pd.to_numeric(df[t], errors="coerce"),
        "RH_pct": rh_series,
        "GHI_Wm2": solar,
    }).dropna(subset=["Date/Time", "T_amb_C"]).reset_index(drop=True)
    return aggregate_weather_to_daily(out)

def read_weather_auto(uploaded_file) -> pd.DataFrame:
    return read_epw(uploaded_file) if uploaded_file.name.lower().endswith(".epw") else read_weather_csv(uploaded_file)

def geometry(b: BuildingConfig):
    floor_area = b.conditioned_area_m2 / max(b.floors, 1)
    depth = math.sqrt(floor_area / max(b.aspect_ratio, 1e-9))
    width = floor_area / max(depth, 1e-9)
    perimeter = 2 * (width + depth)
    wall_area = perimeter * b.floor_to_floor_m * b.floors
    roof_area = floor_area
    window_area = wall_area * b.glazing_ratio
    opaque_wall_area = max(wall_area - window_area, 0.0)
    volume = b.conditioned_area_m2 * b.floor_to_floor_m
    return {
        "floor_area_m2": floor_area,
        "wall_area_m2": wall_area,
        "roof_area_m2": roof_area,
        "window_area_m2": window_area,
        "opaque_wall_area_m2": opaque_wall_area,
        "volume_m3": volume,
    }

def weekend_factor(ts: pd.Timestamp, h: HVACConfig) -> float:
    return h.weekend_occupancy_factor if ts.weekday() >= 5 else 1.0

def internal_gains_kw(b: BuildingConfig, occ_factor: float):
    q_people = b.conditioned_area_m2 * b.occupancy_density_p_m2 * b.sensible_heat_per_person_w * occ_factor / 1000.0
    q_lighting = b.conditioned_area_m2 * b.lighting_w_m2 * occ_factor / 1000.0
    q_equipment = b.conditioned_area_m2 * b.equipment_w_m2 * occ_factor / 1000.0
    return {"q_people_kw": q_people, "q_lighting_kw": q_lighting, "q_equipment_kw": q_equipment, "q_internal_kw": q_people + q_lighting + q_equipment}

def solar_gains_kw(b: BuildingConfig, geom: dict, ghi: float):
    return ghi * geom["window_area_m2"] * b.shgc / 1000.0

def cooling_cop(h: HVACConfig, t_amb: float, deg_index: float):
    base = max(1.5, h.cooling_cop * (1.0 - h.weather_sensitivity_cop_per_c * max(t_amb - 24.0, 0.0)))
    return max(1.2, base * (1.0 - 0.28 * deg_index))

def heating_eff(h: HVACConfig, t_amb: float, deg_index: float):
    base = max(0.60, h.heating_efficiency * (1.0 - h.weather_sensitivity_heat_per_c * max(20.0 - t_amb, 0.0)))
    return max(0.50, base * (1.0 - 0.16 * deg_index))

def fan_energy_kwh_day(b: BuildingConfig, h: HVACConfig, occ_factor: float, deg_index: float, flow_recovery: float):
    mech_air = h.airflow_m3_h_m2 * b.conditioned_area_m2 * max(occ_factor, 0.35)
    effective_pressure = h.fan_static_pressure_pa * (1.0 + 0.75 * deg_index) * (1.0 - 0.25 * flow_recovery)
    fan_kw = (mech_air / 3600.0) * effective_pressure / max(h.fan_total_efficiency * 1000.0, 1e-9)
    return fan_kw * 24.0

def pump_energy_kwh_day(b: BuildingConfig, h: HVACConfig, occ_factor: float, deg_index: float):
    return h.pump_specific_w_m2 * b.conditioned_area_m2 * max(occ_factor, 0.35) * (1.0 + 0.30 * deg_index) * 24.0 / 1000.0

def aux_energy_kwh_day(b: BuildingConfig, h: HVACConfig, occ_factor: float):
    return h.auxiliary_w_m2 * b.conditioned_area_m2 * max(occ_factor, 0.35) * 24.0 / 1000.0

def degradation_index(day_idx: int, t_amb: float, rh: float, severity_mult: float, maint_factor: float):
    time_term = 1.0 - math.exp(-0.004 * (day_idx + 1))
    stress_term = 1.0 + 0.025 * max(t_amb - 28.0, 0.0) + 0.010 * max(rh - 60.0, 0.0)
    deg = min(1.0, time_term * severity_mult * stress_term * (1.0 - 0.75 * maint_factor))
    return max(0.0, deg)

def apply_climate(weather: pd.DataFrame, climate_key: str) -> pd.DataFrame:
    c = CLIMATE_LEVELS[climate_key]
    out = weather.copy()
    out["T_amb_C"] = out["T_amb_C"] + c["temp_add"]
    out["RH_pct"] = out["RH_pct"] + c["rh_add"]
    out["GHI_Wm2"] = out["GHI_Wm2"] * c["solar_mult"]
    return out

def simulate(weather: pd.DataFrame, b: BuildingConfig, h: HVACConfig, severity: str | None, strategy: str | None, climate_key: str, baseline=False):
    geom = geometry(b)
    rows = []
    weather = apply_climate(weather, climate_key)

    ua_total_w_k = (
        b.wall_u_value * geom["opaque_wall_area_m2"]
        + b.roof_u_value * geom["roof_area_m2"]
        + b.window_u_value * geom["window_area_m2"]
    )
    rho_cp_kwh_m3k = 1.2 * 1.005 / 3600.0
    infil_air_m3_h = b.infiltration_ach * geom["volume_m3"]
    severity_mult = 1.0 if baseline else SEVERITY_MULT[severity]
    strat = {"maint_factor": 0.0, "flow_recovery": 0.0, "setpoint_shift_c": 0.0} if baseline else STRATEGY_CFG[strategy]

    for i, r in weather.reset_index(drop=True).iterrows():
        ts = r["Date/Time"]; t = float(r["T_amb_C"]); rh = float(r["RH_pct"]); ghi = float(r["GHI_Wm2"])
        occ = weekend_factor(ts, h)
        gains = internal_gains_kw(b, occ)
        q_solar = solar_gains_kw(b, geom, ghi)
        deg = 0.0 if baseline else degradation_index(i, t, rh, severity_mult, strat["maint_factor"])
        cool_sp = h.cooling_setpoint_c + strat["setpoint_shift_c"]
        heat_sp = h.heating_setpoint_c - 0.5 * strat["setpoint_shift_c"]
        dt_cool = max(t - cool_sp, 0.0)
        dt_heat = max(heat_sp - t, 0.0)
        q_env_cool_kw = ua_total_w_k * dt_cool / 1000.0
        q_env_heat_kw = ua_total_w_k * dt_heat / 1000.0
        mech_air_m3_h = h.airflow_m3_h_m2 * b.conditioned_area_m2 * (1.0 - 0.18 * deg + 0.12 * strat["flow_recovery"])
        q_vent_cool_kw = (mech_air_m3_h + infil_air_m3_h) * rho_cp_kwh_m3k * dt_cool
        q_vent_heat_kw = (mech_air_m3_h + infil_air_m3_h) * rho_cp_kwh_m3k * dt_heat
        q_cool_kw = max((q_env_cool_kw + q_vent_cool_kw + gains["q_internal_kw"] + q_solar) * (1.0 + 0.10 * deg), 0.0)
        q_heat_kw = max((q_env_heat_kw + q_vent_heat_kw - 0.75 * gains["q_internal_kw"] - q_solar) * (1.0 + 0.08 * deg), 0.0)
        cop_c = cooling_cop(h, t, deg)
        eff_h = heating_eff(h, t, deg)
        cooling_kwh = q_cool_kw * 24.0 / max(cop_c, 1e-9)
        heating_gas_kwh = q_heat_kw * 24.0 / max(eff_h, 1e-9)
        fan_kwh = fan_energy_kwh_day(b, h, occ, deg, strat["flow_recovery"])
        pump_kwh = pump_energy_kwh_day(b, h, occ, deg)
        aux_kwh = aux_energy_kwh_day(b, h, occ)
        total_hvac = cooling_kwh + heating_gas_kwh + fan_kwh + pump_kwh + aux_kwh
        operative_temp = 22.5 + 0.18 * (t - 22.5) + 0.0005 * ghi + 0.03 * gains["q_internal_kw"] - 0.05 * q_cool_kw + 0.04 * q_heat_kw + 0.75 * deg - 0.30 * strat["flow_recovery"]
        comfort_dev = abs(operative_temp - 24.0)
        co2_kg = ((cooling_kwh + fan_kwh + pump_kwh + aux_kwh) * h.electricity_co2_kg_kwh + heating_gas_kwh * h.gas_co2_kg_kwh)
        rows.append({
            "Date/Time": ts,
            "Scenario Key": "BASELINE" if baseline else f"{strategy}_{severity}_{climate_key}",
            "Strategy": "BASELINE" if baseline else strategy,
            "Severity": "None" if baseline else severity,
            "Climate": climate_key,
            "Outdoor Dry-Bulb Temperature": t,
            "Relative Humidity": rh,
            "Global Solar Radiation": ghi,
            "Occupancy Factor": occ,
            "People Gains (kW)": gains["q_people_kw"],
            "Lighting Gains (kW)": gains["q_lighting_kw"],
            "Equipment Gains (kW)": gains["q_equipment_kw"],
            "Internal Gains Total (kW)": gains["q_internal_kw"],
            "Solar Gains (kW)": q_solar,
            "Transmission UA Load Proxy (kW)": q_env_cool_kw if q_env_cool_kw > 0 else q_env_heat_kw,
            "Ventilation/Infiltration Load (kW)": q_vent_cool_kw if q_vent_cool_kw > 0 else q_vent_heat_kw,
            "Cooling Load (kW)": q_cool_kw,
            "Heating Load (kW)": q_heat_kw,
            "Cooling Electricity (kWh)": cooling_kwh,
            "Heating (Gas) (kWh)": heating_gas_kwh,
            "System Fans (kWh)": fan_kwh,
            "System Pumps (kWh)": pump_kwh,
            "Auxiliary Energy (kWh)": aux_kwh,
            "Total HVAC Energy (kWh)": total_hvac,
            "Cooling COP": cop_c,
            "Heating Efficiency": eff_h,
            "Operative Temperature": operative_temp,
            "Comfort Deviation": comfort_dev,
            "Degradation Index": deg,
            "CO2 Production (kg)": co2_kg,
        })
    return pd.DataFrame(rows)

def build_outputs(all_data: pd.DataFrame):
    fuel_breakdown = all_data[[
        "Date/Time", "System Fans (kWh)", "System Pumps (kWh)", "Auxiliary Energy (kWh)",
        "Heating (Gas) (kWh)", "Cooling Electricity (kWh)", "Total HVAC Energy (kWh)"
    ]].rename(columns={
        "System Fans (kWh)": "System Fans",
        "System Pumps (kWh)": "System Pumps",
        "Auxiliary Energy (kWh)": "Auxiliary Energy",
        "Heating (Gas) (kWh)": "Heating (Gas)",
        "Cooling Electricity (kWh)": "Cooling (Electricity)",
        "Total HVAC Energy (kWh)": "Total HVAC Energy",
    })
    fuels_total = pd.DataFrame([{
        "Cooling (Electricity)": float(fuel_breakdown["Cooling (Electricity)"].sum()),
        "Heating (Gas)": float(fuel_breakdown["Heating (Gas)"].sum()),
        "System Fans": float(fuel_breakdown["System Fans"].sum()),
        "System Pumps": float(fuel_breakdown["System Pumps"].sum()),
        "Auxiliary Energy": float(fuel_breakdown["Auxiliary Energy"].sum()),
        "Total HVAC Energy": float(fuel_breakdown["Total HVAC Energy"].sum()),
    }])
    comfort = all_data[["Date/Time", "Operative Temperature", "Comfort Deviation"]].copy()
    system_loads = all_data[["Date/Time", "Cooling Load (kW)", "Heating Load (kW)", "Cooling COP", "Heating Efficiency"]].copy()
    internal_gains = all_data[["Date/Time", "People Gains (kW)", "Lighting Gains (kW)", "Equipment Gains (kW)", "Internal Gains Total (kW)", "Solar Gains (kW)"]].copy()
    site_data = all_data[["Date/Time", "Outdoor Dry-Bulb Temperature", "Relative Humidity", "Global Solar Radiation", "Occupancy Factor"]].copy()
    fabrics_vent = all_data[["Date/Time", "Transmission UA Load Proxy (kW)", "Ventilation/Infiltration Load (kW)"]].copy()
    co2_prod = all_data[["Date/Time", "CO2 Production (kg)"]].copy()
    summary = pd.DataFrame([{
        "Cooling Electricity Total (kWh)": float(all_data["Cooling Electricity (kWh)"].sum()),
        "Heating Gas Total (kWh)": float(all_data["Heating (Gas) (kWh)"].sum()),
        "Fans Total (kWh)": float(all_data["System Fans (kWh)"].sum()),
        "Pumps Total (kWh)": float(all_data["System Pumps (kWh)"].sum()),
        "Aux Total (kWh)": float(all_data["Auxiliary Energy (kWh)"].sum()),
        "Total HVAC Energy (kWh)": float(all_data["Total HVAC Energy (kWh)"].sum()),
        "Mean Cooling Load (kW)": float(all_data["Cooling Load (kW)"].mean()),
        "Mean Heating Load (kW)": float(all_data["Heating Load (kW)"].mean()),
        "Mean Operative Temperature (C)": float(all_data["Operative Temperature"].mean()),
        "Mean Comfort Deviation (C)": float(all_data["Comfort Deviation"].mean()),
        "Mean Degradation Index": float(all_data["Degradation Index"].mean()),
        "Mean Cooling COP": float(all_data["Cooling COP"].mean()),
        "Total CO2 Production (kg)": float(all_data["CO2 Production (kg)"].sum()),
    }])
    return {
        "ALL DATA.csv": all_data,
        "FUEL BREAKDOWN.csv": fuel_breakdown,
        "FUELS TOTAL.csv": fuels_total,
        "COMFORT.csv": comfort,
        "SYSTEM LOADS.csv": system_loads,
        "INTERNAL GAINS.csv": internal_gains,
        "SITE DATA.csv": site_data,
        "FABRICS AND VENTILATIONS.csv": fabrics_vent,
        "CO2 PRODUCTION.csv": co2_prod,
        "SUMMARY.csv": summary,
    }

def to_excel_bytes(all_outputs: dict[str, pd.DataFrame]) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    with pd.ExcelWriter(tmp_path, engine="openpyxl") as writer:
        for sheet_name, df in all_outputs.items():
            safe = sheet_name.replace(".csv", "")[:31]
            df.to_excel(writer, sheet_name=safe, index=False)
    data = tmp_path.read_bytes()
    tmp_path.unlink(missing_ok=True)
    return data

def to_zip_bytes(all_outputs: dict[str, pd.DataFrame], config_obj: dict) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, df in all_outputs.items():
            zf.writestr(name, df.to_csv(index=False))
        zf.writestr("run_config.json", json.dumps(config_obj, indent=2))
    return buf.getvalue()

# =========================================================
# UI
# =========================================================
st.title("Reduced-Order-Model-ROM--Degradation")
st.caption("Merged final deployment build: Streamlit interface + reduced-order degradation engine + organized exports.")

with st.sidebar:
    st.header("Weather input")
    weather_file = st.file_uploader("Upload weather file (CSV or EPW)", type=["csv", "epw"])

    st.header("Analysis mode")
    axis_mode = st.selectbox(
        "Select analysis mode",
        ["Baseline only", "One-axis Severity", "One-axis Strategy", "Two-axis Severity–Strategy", "Three-axis Severity–Strategy–Climate"],
    )

    st.header("Building")
    b = BuildingConfig()
    b.building_name = st.text_input("Building name", b.building_name)
    b.building_type = st.text_input("Building type", b.building_type)
    b.conditioned_area_m2 = st.number_input("Conditioned area (m²)", value=float(b.conditioned_area_m2))
    b.floors = st.number_input("Floors", min_value=1, value=int(b.floors))
    b.n_spaces = st.number_input("Spaces", min_value=1, value=int(b.n_spaces))
    b.wall_u_value = st.number_input("Wall U-value", value=float(b.wall_u_value))
    b.roof_u_value = st.number_input("Roof U-value", value=float(b.roof_u_value))
    b.window_u_value = st.number_input("Window U-value", value=float(b.window_u_value))
    b.shgc = st.number_input("SHGC", value=float(b.shgc))
    b.glazing_ratio = st.number_input("Glazing ratio", value=float(b.glazing_ratio))
    b.infiltration_ach = st.number_input("Infiltration (ACH)", value=float(b.infiltration_ach))
    b.occupancy_density_p_m2 = st.number_input("Occupancy density (person/m²)", value=float(b.occupancy_density_p_m2))
    b.lighting_w_m2 = st.number_input("Lighting power density (W/m²)", value=float(b.lighting_w_m2))
    b.equipment_w_m2 = st.number_input("Equipment power density (W/m²)", value=float(b.equipment_w_m2))
    b.sensible_heat_per_person_w = st.number_input("Sensible heat per person (W)", value=float(b.sensible_heat_per_person_w))

    st.header("HVAC")
    h = HVACConfig()
    h.hvac_type = st.text_input("HVAC type", h.hvac_type)
    h.cooling_cop = st.number_input("Cooling COP", value=float(h.cooling_cop))
    h.heating_efficiency = st.number_input("Heating efficiency", value=float(h.heating_efficiency))
    h.airflow_m3_h_m2 = st.number_input("Airflow intensity (m³/h·m²)", value=float(h.airflow_m3_h_m2))
    h.fan_total_efficiency = st.number_input("Fan efficiency", value=float(h.fan_total_efficiency))
    h.fan_static_pressure_pa = st.number_input("Fan static pressure (Pa)", value=float(h.fan_static_pressure_pa))
    h.pump_specific_w_m2 = st.number_input("Pump specific (W/m²)", value=float(h.pump_specific_w_m2))
    h.auxiliary_w_m2 = st.number_input("Auxiliary (W/m²)", value=float(h.auxiliary_w_m2))
    h.cooling_setpoint_c = st.number_input("Cooling setpoint (°C)", value=float(h.cooling_setpoint_c))
    h.heating_setpoint_c = st.number_input("Heating setpoint (°C)", value=float(h.heating_setpoint_c))

    st.header("Fixed scenario selectors")
    severity_pick = st.selectbox("Fixed severity", list(SEVERITY_MULT.keys()), index=1)
    strategy_pick = st.selectbox("Fixed strategy", list(STRATEGY_CFG.keys()), index=3)
    climate_pick = st.selectbox("Fixed climate", list(CLIMATE_LEVELS.keys()), index=0)

run = st.button("Run merged simulation", type="primary")

if weather_file is None:
    st.info("Upload a weather CSV or EPW file.")
elif run:
    try:
        weather = read_weather_auto(weather_file)
        all_outputs = {}
        summary_frames = []

        # baseline
        baseline_df = simulate(weather, b, h, None, None, "C0_Baseline", baseline=True)
        baseline_outputs = build_outputs(baseline_df)
        for k, v in baseline_outputs.items():
            all_outputs[f"BASELINE_{k}"] = v
        baseline_summary = baseline_outputs["SUMMARY.csv"].copy()
        baseline_summary.insert(0, "Scenario Key", "BASELINE")
        baseline_summary.insert(1, "Strategy", "BASELINE")
        baseline_summary.insert(2, "Severity", "None")
        baseline_summary.insert(3, "Climate", "C0_Baseline")
        summary_frames.append(baseline_summary)

        if axis_mode == "One-axis Severity":
            scenarios = [(strategy_pick, sev, climate_pick) for sev in SEVERITY_MULT.keys()]
        elif axis_mode == "One-axis Strategy":
            scenarios = [(stg, severity_pick, climate_pick) for stg in STRATEGY_CFG.keys()]
        elif axis_mode == "Two-axis Severity–Strategy":
            scenarios = [(stg, sev, climate_pick) for stg in STRATEGY_CFG.keys() for sev in SEVERITY_MULT.keys()]
        elif axis_mode == "Three-axis Severity–Strategy–Climate":
            scenarios = [(stg, sev, clm) for stg in STRATEGY_CFG.keys() for sev in SEVERITY_MULT.keys() for clm in CLIMATE_LEVELS.keys()]
        else:
            scenarios = []

        for strategy, severity, climate in scenarios:
            df = simulate(weather, b, h, severity, strategy, climate, baseline=False)
            outputs = build_outputs(df)
            prefix = f"{strategy}_{severity}_{climate}"
            for k, v in outputs.items():
                all_outputs[f"{prefix}_{k}"] = v
            s = outputs["SUMMARY.csv"].copy()
            s.insert(0, "Scenario Key", prefix)
            s.insert(1, "Strategy", strategy)
            s.insert(2, "Severity", severity)
            s.insert(3, "Climate", climate)
            summary_frames.append(s)

        scenario_summary = pd.concat(summary_frames, ignore_index=True)
        all_outputs["scenario_summary_table.csv"] = scenario_summary

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Weather days", len(weather))
        c2.metric("Scenarios", max(len(summary_frames) - 1, 0))
        c3.metric("Baseline total HVAC (kWh)", round(float(baseline_outputs["SUMMARY.csv"]["Total HVAC Energy (kWh)"].iloc[0]), 2))
        c4.metric("Mode", axis_mode)

        st.subheader("Scenario summary table")
        st.dataframe(scenario_summary, use_container_width=True)

        st.subheader("Built-in plots")
        if len(summary_frames) > 1:
            st.line_chart(scenario_summary.set_index("Scenario Key")["Total HVAC Energy (kWh)"])
            st.line_chart(scenario_summary.set_index("Scenario Key")["Mean Degradation Index"])
            st.line_chart(scenario_summary.set_index("Scenario Key")["Mean Comfort Deviation (C)"])
            st.line_chart(scenario_summary.set_index("Scenario Key")["Mean Cooling COP"])
        else:
            st.line_chart(baseline_outputs["ALL DATA.csv"].set_index("Date/Time")["Total HVAC Energy (kWh)"])

        st.subheader("Sheet preview")
        selected_sheet = st.selectbox("Select output sheet", list(all_outputs.keys()))
        st.dataframe(all_outputs[selected_sheet].head(250), use_container_width=True)

        config_export = {
            "building": asdict(b),
            "hvac": asdict(h),
            "axis_mode": axis_mode,
            "fixed_severity": severity_pick,
            "fixed_strategy": strategy_pick,
            "fixed_climate": climate_pick,
        }

        excel_bytes = to_excel_bytes(all_outputs)
        zip_bytes = to_zip_bytes(all_outputs, config_export)

        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button(
                "Download Excel workbook",
                data=excel_bytes,
                file_name="rom_degradation_merged_outputs.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
        with d2:
            st.download_button(
                "Download ZIP of all CSV outputs",
                data=zip_bytes,
                file_name="rom_degradation_merged_outputs.zip",
                mime="application/zip"
            )
        with d3:
            st.download_button(
                "Download config JSON",
                data=json.dumps(config_export, indent=2),
                file_name="rom_degradation_merged_config.json",
                mime="application/json"
            )

    except Exception as e:
        st.error(f"Simulation failed: {e}")
