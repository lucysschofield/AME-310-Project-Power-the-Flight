"""Aircraft, route planning, fuel, and time-stepped flight model.

This module contains flight equations and is independent of Streamlit.
"""
from __future__ import annotations

import math
from typing import Any

from engine import atmosphere, engine_cycle

AIRPORTS = {
    "LAX": (33.9416, -118.4085, "Los Angeles International"),
    "AVX": (33.4042, -118.4156, "Catalina / Avalon"),
    "SFO": (37.6213, -122.3790, "San Francisco International"),
    "DEN": (39.8561, -104.6737, "Denver International"),
    "HNL": (21.3187, -157.9225, "Daniel K. Inouye International"),
    "SEA": (47.4502, -122.3088, "Seattle-Tacoma International"),
    "PHX": (33.4342, -112.0116, "Phoenix Sky Harbor"),
    "LAS": (36.0840, -115.1537, "Harry Reid International"),
    "SAN": (32.7338, -117.1933, "San Diego International"),
    "BUR": (34.2007, -118.3587, "Hollywood Burbank"),
}


def aircraft_params(plane_size: str = "regional") -> dict[str, Any]:
    """Return the class-level aircraft values from the MATLAB project."""
    configs = {
        "small": dict(plane_size="small", installed_power_kW=500, max_takeoff_mass_kg=6000,
                      empty_mass_kg=3600, max_fuel_mass_kg=1300, cruise_speed_m_s=120,
                      cruise_altitude_m=6000, lift_to_drag_cruise=15,
                      propeller_efficiency_cruise=.85, climb_power_factor=2.0,
                      climb_rate_m_s=6, engine_count=1, range_km=1000,
                      engine_airflow_kg_s=1.6),
        "regional": dict(plane_size="regional", installed_power_kW=2500,
                         max_takeoff_mass_kg=20_000, empty_mass_kg=12_000,
                         max_fuel_mass_kg=4500, cruise_speed_m_s=140,
                         cruise_altitude_m=7600, lift_to_drag_cruise=15,
                         propeller_efficiency_cruise=.85, climb_power_factor=2.0,
                         climb_rate_m_s=8, engine_count=2, range_km=1600,
                         engine_airflow_kg_s=4.5),
    }
    try:
        result = configs[plane_size.lower()].copy()
    except (KeyError, AttributeError):
        raise ValueError("Choose plane_size 'small' or 'regional'.") from None
    result.update(gravity_m_s2=9.80665, dt_s=30, descent_power_fraction=.10,
                  reserve_fraction=.10,
                  reference={"JetA_LHV_kJ_kg": 43000,
                             "BSFC_min_kg_kWh": .50 * .45359237 / .745699872,
                             "BSFC_max_kg_kWh": .65 * .45359237 / .745699872,
                             "reserve_fraction": .10})
    return result


def _coords(point: str | dict[str, float]) -> tuple[float, float, str, str]:
    if isinstance(point, str):
        code = point.upper().strip()
        if code not in AIRPORTS:
            raise ValueError(f"Unknown airport: {code}")
        lat, lon, name = AIRPORTS[code]
        return lat, lon, code, name
    lat, lon = float(point["latitude_deg"]), float(point["longitude_deg"])
    if not math.isfinite(lat) or not math.isfinite(lon) or not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise ValueError("Latitude must be in [-90, 90] and longitude in [-180, 180].")
    return lat, lon, str(point.get("code", "CUSTOM")), str(point.get("name", "Custom coordinates"))


def route_planner(origin: str | dict[str, float], destination: str | dict[str, float],
                  aircraft: dict[str, Any]) -> dict[str, Any]:
    """Plan great-circle distance and climb/cruise/descent phases."""
    lat1d, lon1d, code1, name1 = _coords(origin)
    lat2d, lon2d, code2, name2 = _coords(destination)
    lat1, lat2 = math.radians(lat1d), math.radians(lat2d)
    dlat, dlon = lat2 - lat1, math.radians(lon2d - lon1d)
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    angle = 2 * math.atan2(math.sqrt(min(max(a, 0), 1)), math.sqrt(max(1 - min(max(a, 0), 1), 0)))
    distance_km = 6371.0 * angle
    climb_s = aircraft["cruise_altitude_m"] / aircraft["climb_rate_m_s"]
    descent_s = climb_s
    climb_km = aircraft["cruise_speed_m_s"] * climb_s / 1000
    descent_km = climb_km
    cruise_km = max(0.0, distance_km - climb_km - descent_km)
    cruise_s = cruise_km * 1000 / aircraft["cruise_speed_m_s"]
    track_lat, track_lon = great_circle_track(lat1d, lon1d, lat2d, lon2d, angle)
    phases = [
        dict(name="climb", distance_km=climb_km, duration_s=climb_s,
             altitude_start_m=0.0, altitude_end_m=aircraft["cruise_altitude_m"]),
        dict(name="cruise", distance_km=cruise_km, duration_s=cruise_s,
             altitude_start_m=aircraft["cruise_altitude_m"], altitude_end_m=aircraft["cruise_altitude_m"]),
        dict(name="descent", distance_km=descent_km, duration_s=descent_s,
             altitude_start_m=aircraft["cruise_altitude_m"], altitude_end_m=0.0),
    ]
    return dict(origin=dict(code=code1, name=name1, latitude_deg=lat1d, longitude_deg=lon1d),
                destination=dict(code=code2, name=name2, latitude_deg=lat2d, longitude_deg=lon2d),
                airports=AIRPORTS.copy(), distance_km=distance_km,
                track_latitude_deg=track_lat, track_longitude_deg=track_lon,
                phases=phases, flight_time_s=sum(p["duration_s"] for p in phases),
                range_feasible=distance_km <= aircraft["range_km"],
                phase_fit_feasible=distance_km >= climb_km + descent_km,
                feasible=(distance_km <= aircraft["range_km"] and distance_km >= climb_km + descent_km),
                same_airport=distance_km <= 1e-6,
                plane_size=aircraft["plane_size"])


def great_circle_track(lat1d: float, lon1d: float, lat2d: float, lon2d: float,
                       angle: float, points: int | None = None) -> tuple[list[float], list[float]]:
    n = points or max(2, min(201, math.ceil(angle * 120) + 1))
    p1, p2 = math.radians(lat1d), math.radians(lat2d)
    l1, l2 = math.radians(lon1d), math.radians(lon2d)
    v1 = (math.cos(p1)*math.cos(l1), math.cos(p1)*math.sin(l1), math.sin(p1))
    v2 = (math.cos(p2)*math.cos(l2), math.cos(p2)*math.sin(l2), math.sin(p2))
    out_lat, out_lon = [], []
    for i in range(n):
        t = i / (n - 1)
        if angle < 1e-10 or abs(math.sin(angle)) < 1e-10:
            lat, lon = p1 + t*(p2-p1), l1 + t*(l2-l1)
        else:
            a = math.sin((1-t)*angle)/math.sin(angle)
            b = math.sin(t*angle)/math.sin(angle)
            x, y, z = (a*v1[j]+b*v2[j] for j in range(3))
            lat, lon = math.atan2(z, math.hypot(x, y)), math.atan2(y, x)
        out_lat.append(math.degrees(lat)); out_lon.append(math.degrees(lon))
    return out_lat, out_lon


def flight_power_required(aircraft: dict[str, Any], mass_kg: float) -> dict[str, float]:
    drag_n = mass_kg * aircraft["gravity_m_s2"] / aircraft["lift_to_drag_cruise"]
    prop_kw = drag_n * aircraft["cruise_speed_m_s"] / 1000
    shaft_kw = prop_kw / aircraft["propeller_efficiency_cruise"]
    return dict(drag_N=drag_n, cruise_propulsive_kW=prop_kw, cruise_shaft_kW=shaft_kw,
                climb_propulsive_kW=prop_kw*aircraft["climb_power_factor"],
                climb_shaft_kW=shaft_kw*aircraft["climb_power_factor"])


def fuel_model(mdot_fuel_kg_s: float, dt_s: float, fuel_remaining_kg: float) -> dict[str, float | bool]:
    requested = max(mdot_fuel_kg_s, 0) * max(dt_s, 0)
    burned = min(requested, max(fuel_remaining_kg, 0))
    return dict(requested_burn_kg=requested, burned_kg=burned,
                remaining_kg=max(fuel_remaining_kg, 0)-burned, fuel_starved=requested > fuel_remaining_kg)


def _phase_at(time_s: float, ends: list[float]) -> int | None:
    for i, end in enumerate(ends):
        if time_s < end - 1e-10:
            return i
    return None


def simulate_flight(route: dict[str, Any], aircraft: dict[str, Any], engine: dict[str, float],
                    dt_s: float = 30.0, fuel_load_kg: float | None = None,
                    duration_s: float = math.inf, start_state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run one flight segment with endpoint histories and optional continuation."""
    if dt_s <= 0 or duration_s < 0:
        raise ValueError("dt_s must be positive and duration_s nonnegative.")
    fuel_load = aircraft["max_fuel_mass_kg"] if fuel_load_kg is None else float(fuel_load_kg)
    if start_state is None:
        state = dict(time_s=0., distance_km=0., altitude_m=0., fuel_remaining_kg=fuel_load,
                     fuel_initial_kg=fuel_load, power_shortfall=False,
                     temperature_limit_exceeded=False, engine_warning=False)
    else:
        state = dict(start_state)
        state.setdefault("fuel_initial_kg", fuel_load)
        state.setdefault("power_shortfall", False)
        state.setdefault("temperature_limit_exceeded", False)
        state.setdefault("engine_warning", False)
    if state["fuel_remaining_kg"] < 0 or state["fuel_remaining_kg"] > aircraft["max_fuel_mass_kg"]:
        raise ValueError("Starting fuel must be within aircraft fuel capacity.")
    if aircraft["empty_mass_kg"] + state["fuel_remaining_kg"] > aircraft["max_takeoff_mass_kg"]:
        raise ValueError("Starting fuel and empty weight exceed maximum takeoff mass.")
    if not route["feasible"]:
        # Preserve MATLAB's behavior: route warning does not prevent sim execution.
        pass
    ends, acc = [], 0.0
    for phase in route["phases"]:
        acc += phase["duration_s"]; ends.append(acc)
    run_budget = min(duration_s, max(route["flight_time_s"]-state["time_s"], 0.0))
    hist = {key: [] for key in ["time_s", "altitude_m", "distance_km", "weight_kg", "fuel_remaining_kg",
                                 "W_c_kW", "W_t_kW", "W_net_kW", "W_available_prop_kW",
                                 "W_required_prop_kW", "W_required_shaft_kW", "T1_K", "P1_kPa",
                                 "T2_K", "T3_K", "T4_K", "mdot_air_per_engine_kg_s",
                                 "mdot_air_sea_level_per_engine_kg_s",
                                 "mdot_fuel_kg_s", "Qdot_in_kW", "eta_th",
                                 "energy_residual_overall_kW", "phase", "power_shortfall", "engine_warning"]}

    def add_sample(st: dict[str, Any], cyc: dict[str, Any], phase_name: str,
                   required_prop: float, required_shaft: float, shortfall: bool) -> None:
        s = cyc["states"]
        row = dict(time_s=st["time_s"], altitude_m=st["altitude_m"], distance_km=st["distance_km"],
                   weight_kg=aircraft["empty_mass_kg"]+st["fuel_remaining_kg"],
                   fuel_remaining_kg=st["fuel_remaining_kg"], W_c_kW=cyc["W_c_kW"]*aircraft["engine_count"],
                   W_t_kW=cyc["W_t_kW"]*aircraft["engine_count"],
                   W_net_kW=cyc["W_net_kW"]*aircraft["engine_count"],
                   W_available_prop_kW=cyc["W_net_kW"]*aircraft["engine_count"]*aircraft["propeller_efficiency_cruise"],
                   W_required_prop_kW=required_prop, W_required_shaft_kW=required_shaft,
                   T1_K=s["T1_K"], P1_kPa=s["P1_kPa"], T2_K=s["T2_K"], T3_K=s["T3_K"], T4_K=s["T4_K"],
                   mdot_air_per_engine_kg_s=cyc["mdot_air_actual_kg_s"],
                   mdot_air_sea_level_per_engine_kg_s=cyc["mdot_air_sea_level_kg_s"],
                   mdot_fuel_kg_s=cyc["mdot_fuel_kg_s"]*aircraft["engine_count"],
                   Qdot_in_kW=cyc["Qdot_in_kW"]*aircraft["engine_count"], eta_th=cyc["eta_th"],
                   energy_residual_overall_kW=cyc["energy_residuals_kW"]["overall"]*aircraft["engine_count"],
                   phase=phase_name, power_shortfall=shortfall,
                   engine_warning=any(cyc["validity"]["warnings"].values()))
        for key, value in row.items(): hist[key].append(value)

    idx0 = _phase_at(state["time_s"], ends)
    initial_phase = "start" if idx0 is None else route["phases"][idx0]["name"]
    cyc0 = engine_cycle(engine["mdot_air"]*(.1 if initial_phase == "descent" else 1),
                        engine["rp"], engine["T3"], engine["n_c"], state["altitude_m"])
    add_sample(state, cyc0, initial_phase, 0., 0., False)
    elapsed = 0.0
    while elapsed < run_budget-1e-10 and state["time_s"] < route["flight_time_s"]-1e-10 and state["fuel_remaining_kg"] > 1e-10:
        i = _phase_at(state["time_s"], ends)
        if i is None: break
        phase = route["phases"][i]
        phase_start = ends[i] - phase["duration_s"]
        phase_elapsed = max(state["time_s"]-phase_start, 0.)
        phase_remaining = phase["duration_s"]-phase_elapsed
        dt = min(dt_s, run_budget-elapsed, phase_remaining)
        if dt <= 1e-10: break
        f_end = min((phase_elapsed+dt)/phase["duration_s"], 1.)
        altitude_next = phase["altitude_start_m"] + f_end*(phase["altitude_end_m"]-phase["altitude_start_m"])
        distance_step = phase["distance_km"]*dt/phase["duration_s"] if phase["duration_s"] else 0.
        mass = aircraft["empty_mass_kg"] + state["fuel_remaining_kg"]
        req = flight_power_required(aircraft, mass)
        if phase["name"] == "climb": flow_fraction, power_mult = 1., aircraft["climb_power_factor"]
        elif phase["name"] == "descent": flow_fraction, power_mult = aircraft["descent_power_fraction"], aircraft["descent_power_fraction"]
        else: flow_fraction, power_mult = 1., 1.
        rated_flow = engine["mdot_air"]*flow_fraction
        # Use the midpoint ambient state for the interval-average fuel rate. This
        # reduces time-step bias as density changes through climb/descent while
        # keeping end-state power and displayed thermodynamic states at altitude_next.
        altitude_mid = .5*(state["altitude_m"]+altitude_next)
        cyc_mid = engine_cycle(rated_flow, engine["rp"], engine["T3"], engine["n_c"], altitude_mid)
        cyc = engine_cycle(rated_flow, engine["rp"], engine["T3"], engine["n_c"], altitude_next)
        required_prop = req["cruise_propulsive_kW"]*power_mult
        required_shaft = req["cruise_shaft_kW"]*power_mult
        available = cyc["W_net_kW"]*aircraft["engine_count"]*aircraft["propeller_efficiency_cruise"]
        shortfall = available+1e-9 < required_prop
        total_flow = cyc_mid["mdot_fuel_kg_s"]*aircraft["engine_count"]
        burned = fuel_model(total_flow, dt, state["fuel_remaining_kg"])
        state["fuel_remaining_kg"] = burned["remaining_kg"]
        state["time_s"] += dt
        state["distance_km"] = min(state["distance_km"]+distance_step, route["distance_km"])
        state["altitude_m"] = altitude_next
        state["power_shortfall"] |= shortfall
        state["temperature_limit_exceeded"] |= cyc["validity"]["warnings"]["turbine_temperature_limit"]
        state["engine_warning"] |= any(cyc["validity"]["warnings"][k] for k in
                                         ("invalid_compressor_design", "combustor_would_require_cooling", "no_positive_shaft_power"))
        add_sample(state, cyc, phase["name"], required_prop, required_shaft, shortfall)
        # Store the interval-average fuel and heat rates used by the energy/fuel
        # integral, while device states and power remain evaluated at the endpoint.
        hist["mdot_fuel_kg_s"][-1] = cyc_mid["mdot_fuel_kg_s"]*aircraft["engine_count"]
        hist["Qdot_in_kW"][-1] = cyc_mid["Qdot_in_kW"]*aircraft["engine_count"]
        elapsed += dt
    arrived = state["distance_km"] >= route["distance_km"]-1e-6
    state["fuel_exhausted"] = state["fuel_remaining_kg"] <= 1e-10
    state["arrived"] = arrived
    state["reserve_met"] = state["fuel_remaining_kg"] >= aircraft["reserve_fraction"]*aircraft["max_fuel_mass_kg"]
    fuel_burned = (start_state["fuel_remaining_kg"] if start_state else fuel_load)-state["fuel_remaining_kg"]
    shaft_energy = sum(hist["W_net_kW"][i]*(hist["time_s"][i]-hist["time_s"][i-1])/3600
                       for i in range(1, len(hist["time_s"])))
    bsfc = fuel_burned/shaft_energy if shaft_energy > 0 else math.nan
    return dict(route=route, history=hist, total_fuel_burned_kg=fuel_burned,
                fuel_remaining_kg=state["fuel_remaining_kg"], fuel_load_kg=(start_state["fuel_remaining_kg"] if start_state else fuel_load),
                flight_time_s=state["time_s"], average_BSFC_kg_kWh=bsfc,
                power_shortfall=state["power_shortfall"],
                temperature_limit_exceeded=state["temperature_limit_exceeded"],
                engine_warning=state["engine_warning"], arrived=arrived,
                reserve_met=state["reserve_met"], route_feasible=route["feasible"],
                mission_success=arrived and route["feasible"] and state["reserve_met"] and
                                not state["power_shortfall"] and not state["temperature_limit_exceeded"] and not state["engine_warning"],
                completed=arrived or state["fuel_exhausted"], fuel_exhausted=state["fuel_exhausted"],
                engine_design=dict(engine), current_state=state, initial_state=start_state or dict(state))


def flight_assessment(route: dict[str, Any], aircraft: dict[str, Any], engine: dict[str, float],
                      fuel_load_kg: float, dt_s: float = 120.) -> dict[str, Any]:
    """Planner feasibility and full-capacity fuel estimate."""
    full = simulate_flight(route, aircraft, engine, dt_s, aircraft["max_fuel_mass_kg"])
    loaded = simulate_flight(route, aircraft, engine, dt_s, fuel_load_kg)
    req = flight_power_required(aircraft, aircraft["empty_mass_kg"]+fuel_load_kg)
    need = full["total_fuel_burned_kg"]
    reserve = aircraft["reserve_fraction"]*aircraft["max_fuel_mass_kg"]
    issues = []
    if not route["feasible"]: issues.append("Route is outside range or too short for climb/descent phases.")
    if loaded["power_shortfall"]: issues.append("At least one phase has a power shortfall.")
    if loaded["engine_warning"] or loaded["temperature_limit_exceeded"]: issues.append("Engine cycle has a design or temperature warning.")
    if fuel_load_kg < need: issues.append(f"Fuel load {fuel_load_kg:.0f} kg is below estimated need {need:.0f} kg.")
    if issues: status, message = "red", issues[0]
    elif fuel_load_kg-need < reserve: status, message = "yellow", f"Estimated reserve is below {reserve:.0f} kg."
    else: status, message = "green", "Range and power checks pass; estimated fuel supports reserve."
    return dict(status=status, message=message, required_power=req,
                available_propulsive_kW=loaded["history"]["W_available_prop_kW"][0],
                estimated_fuel_need_kg=need, flight=loaded)
