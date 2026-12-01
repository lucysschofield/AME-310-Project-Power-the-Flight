"""Mission briefings and engineering-based performance scoring.

Grades compare simulated fuel use with a route-specific best feasible reference
design. The reference uses the same aircraft, route, fuel load, and engine model.
"""
from __future__ import annotations

import math
from typing import Any

from engine import engine_cycle
from flight import aircraft_params, flight_power_required, simulate_flight

_BEST_FUEL_CACHE: dict[tuple, float] = {}


def missions() -> list[dict[str, Any]]:
    """Return the four ordered teaching missions and their recommended setups."""
    return [
        dict(id=1, title="Tutorial: Catalina Hop", origin="LAX", destination="AVX", plane_size="small",
             fuel_capacity_kg=1300, start_fuel_kg=800, cruise_altitude_m=1000, range_allowance_km=1000,
             story_blurb="A short island hop introduces how compressor pressure ratio, mass flow, and turbine inlet temperature affect shaft power. Reach Catalina with no phase power shortfall.",
             constraints=dict(require_arrival=True, require_power_met=True, minimum_reserve_fraction=.10,
                              maximum_T3_K=1400, minimum_cruise_altitude_m=0, target_BSFC_kg_kWh=math.nan,
                              required_plane_size="small"),
             hints=["Raise sea-level-rated airflow if climb power is short; actual airflow falls with air density.",
                    "Raising T3 raises turbine work and fuel heat input. Stay at or below 1,400 K.",
                    "Higher compressor losses (larger n_c) reduce net shaft power."],
             recommended_engine=dict(mdot_air=3.5, rp=8, T3=1375, n_c=1.40)),
        dict(id=2, title="LAX to SFO: Reserve", origin="LAX", destination="SFO", plane_size="regional",
             fuel_capacity_kg=4500, start_fuel_kg=4500, cruise_altitude_m=7600, range_allowance_km=1600,
             story_blurb="Fly the coastal route and arrive with at least 10% of regional fuel capacity on board. Balance adequate power against fuel burn across all phases.",
             constraints=dict(require_arrival=True, require_power_met=True, minimum_reserve_fraction=.10,
                              maximum_T3_K=1400, minimum_cruise_altitude_m=0, target_BSFC_kg_kWh=math.nan,
                              required_plane_size="regional"),
             hints=["Air density at cruise altitude is lower, so increase the sea-level airflow rating to preserve actual airflow.",
                    "A larger pressure ratio can improve cycle efficiency, but it also raises compressor work and exit temperature.",
                    "Keep enough fuel for the 10% reserve after climb, cruise, and idle descent."],
             recommended_engine=dict(mdot_air=10.0, rp=10, T3=1390, n_c=1.40)),
        dict(id=3, title="LAX to Denver: Thin-Air Climb", origin="LAX", destination="DEN", plane_size="regional",
             fuel_capacity_kg=4500, start_fuel_kg=4500, cruise_altitude_m=10000, range_allowance_km=1600,
             story_blurb="Climb from the coast to the high Rockies cruise altitude. Meet climb power as ambient pressure and density fall, and keep T3 within its material limit.",
             constraints=dict(require_arrival=True, require_power_met=True, minimum_reserve_fraction=.10,
                              maximum_T3_K=1400, minimum_cruise_altitude_m=10000, target_BSFC_kg_kWh=math.nan,
                              required_plane_size="regional"),
             hints=["The 10 km density correction substantially reduces engine airflow and power; use a high sea-level-rated airflow.",
                    "Climb requires twice cruise power in this course model, so design for the climb phase first.",
                    "Raising T3 helps specific turbine work, but the 1,400 K material limit is a hard constraint."],
             recommended_engine=dict(mdot_air=13.5, rp=10, T3=1395, n_c=1.40)),
        dict(id=4, title="LAX to Honolulu: Fuel Challenge", origin="LAX", destination="HNL", plane_size="regional",
             fuel_capacity_kg=4500, start_fuel_kg=4500, cruise_altitude_m=7600, range_allowance_km=4300,
             story_blurb="Long-range endurance exercise using an educational 4,300 km demonstrator envelope. This is not certified regional-aircraft range data.",
             constraints=dict(require_arrival=True, require_power_met=True, minimum_reserve_fraction=.10,
                              maximum_T3_K=1400, minimum_cruise_altitude_m=0, target_BSFC_kg_kWh=.28,
                              required_plane_size="regional"),
             hints=["The long cruise magnifies fuel-flow differences; tune airflow close to the power needed along the route.",
                    "Use a higher pressure ratio and n_c near 1.40 to approach the model's efficient reference design.",
                    "Do not trade away the required 10% fuel reserve to reach Honolulu."],
             recommended_engine=dict(mdot_air=8.0, rp=12, T3=1300, n_c=1.40)),
    ]


def _best_possible_route_fuel(route: dict[str, Any], aircraft: dict[str, Any],
                              fuel_load_kg: float) -> float:
    """Find the least fuel among a small set of feasible, route-sized designs.

    The reference designs use the same engine equations and route simulator as
    the player. Airflow is sized to meet the greatest takeoff-weight climb or
    cruise demand, then the completed simulation is checked for shortfall,
    material limit, arrival, and the standard 10% fuel reserve.
    """
    if route.get("same_airport") or not route.get("feasible"):
        return math.nan
    origin, destination = route["origin"], route["destination"]
    key = (origin["code"], destination["code"], round(route["distance_km"], 3),
           round(aircraft["cruise_altitude_m"], 1), aircraft["plane_size"],
           round(fuel_load_kg, 1), aircraft["engine_count"])
    if key in _BEST_FUEL_CACHE:
        return _BEST_FUEL_CACHE[key]

    mass = aircraft["empty_mass_kg"] + fuel_load_kg
    demand = flight_power_required(aircraft, mass)
    best = math.inf
    # Thermal efficiency is highest at the largest allowed pressure ratio with an
    # isentropic compressor (rp = 25, n_c = 1.40), so the reference uses those
    # and sweeps T3. A lower T3 with more airflow can burn less fuel than T3 at
    # its 1,400 K limit, so the whole allowed T3 range is searched.
    for rp in (25.,):
        for n_c, T3_ref in ((1.40, t) for t in (1000., 1050., 1100., 1150., 1200., 1250., 1300., 1350., 1400.)):
            trial = dict(mdot_air=1., rp=rp, T3=T3_ref, n_c=n_c)
            unit_outputs = []
            for phase in route["phases"]:
                if phase["name"] == "climb":
                    altitude, required = phase["altitude_end_m"], demand["climb_propulsive_kW"]
                elif phase["name"] == "cruise":
                    altitude, required = phase["altitude_start_m"], demand["cruise_propulsive_kW"]
                else:
                    continue  # Idle uses the same 10% flow and 10% power fraction.
                unit = engine_cycle(1., rp, T3_ref, n_c, altitude)["W_net_kW"]
                unit_outputs.append(required / max(unit * aircraft["engine_count"] *
                                                   aircraft["propeller_efficiency_cruise"], 1e-12))
            if not unit_outputs:
                continue
            # The phase-end sizing estimate gives a safe upper bracket. Refine it
            # against the actual time-stepped route so the reference is not overly
            # conservative and truly represents minimum feasible airflow.
            upper = max(unit_outputs) * 1.02
            upper = min(max(upper, .5), 20.)
            trial["mdot_air"] = upper
            candidate = simulate_flight(route, aircraft, trial, 30., fuel_load_kg)
            if candidate["power_shortfall"]:
                continue
            lower = .5
            for _ in range(18):
                middle = .5*(lower+upper)
                trial["mdot_air"] = middle
                test = simulate_flight(route, aircraft, trial, 30., fuel_load_kg)
                if test["power_shortfall"]:
                    lower = middle
                else:
                    upper = middle
                    candidate = test
            trial["mdot_air"] = upper
            candidate = simulate_flight(route, aircraft, trial, 30., fuel_load_kg)
            reserve = .10 * aircraft["max_fuel_mass_kg"]
            if (candidate["arrived"] and not candidate["power_shortfall"] and
                    not candidate["fuel_exhausted"] and not candidate["temperature_limit_exceeded"] and
                    not candidate["engine_warning"] and candidate["fuel_remaining_kg"] >= reserve):
                best = min(best, candidate["total_fuel_burned_kg"])
    result = best if math.isfinite(best) else math.nan
    _BEST_FUEL_CACHE[key] = result
    return result


def score_flight(flight: dict[str, Any], mission: dict[str, Any] | None = None,
                 aircraft: dict[str, Any] | None = None) -> dict[str, Any]:
    """Score engineering targets, then grade by fuel relative to a route baseline.

    Grade bands: A = target met with fuel <= 1.10x the best feasible route
    fuel; B = target met with fuel <= 1.25x; C = any other design that meets the
    target. D = arrived but missed a mission target; F = did not arrive (or the
    route/numerics are invalid). Each letter has one meaning, and the formula
    uses no arbitrary point total.
    """
    mission = mission or {}
    aircraft = aircraft or aircraft_params(mission.get("plane_size", "regional"))
    constraints = mission.get("constraints", {})
    h = flight["history"]
    t = h["time_s"]
    n = len(t)
    distance = max(h["distance_km"], default=0.)
    burned = flight.get("total_fuel_burned_kg", flight.get("fuel_load_kg", 0)-flight["fuel_remaining_kg"])
    fuel_per_km = burned/max(distance, 1e-12)
    bsfc = flight.get("average_BSFC_kg_kWh", math.nan)
    ref_min = aircraft["reference"]["BSFC_min_kg_kWh"]
    ref_max = aircraft["reference"]["BSFC_max_kg_kWh"]
    dt = [t[i]-t[i-1] for i in range(1,n)]
    eta_vals = h["eta_th"][1:]
    total_dt = sum(dt)
    eta_avg = sum(eta*step for eta,step in zip(eta_vals,dt))/total_dt if total_dt else math.nan
    cruise_idx = [i for i in range(1,n) if h["phase"][i] == "cruise" and t[i]-t[i-1]>0]
    if cruise_idx:
        duration = sum(t[i]-t[i-1] for i in cruise_idx)
        excess = sum(max(h["W_available_prop_kW"][i]-h["W_required_prop_kW"][i],0)*(t[i]-t[i-1]) for i in cruise_idx)/duration
        demand_avg = sum(h["W_required_prop_kW"][i]*(t[i]-t[i-1]) for i in cruise_idx)/duration
        excess_fraction = excess/demand_avg if demand_avg > 0 else math.nan
    else:
        excess = excess_fraction = math.nan
    residual = max((abs(v) for v in h["energy_residual_overall_kW"] if math.isfinite(v)), default=math.nan)
    max_t3 = max((v for v in h["T3_K"] if math.isfinite(v)), default=math.nan)
    capacity = aircraft["max_fuel_mass_kg"]
    reserve_fraction = constraints.get("minimum_reserve_fraction", aircraft["reserve_fraction"])
    max_t_limit = constraints.get("maximum_T3_K", 1400.)
    required_plane = constraints.get("required_plane_size", aircraft["plane_size"])
    arrived = bool(flight.get("arrived", False))
    route_ok = bool(flight.get("route_feasible", False))
    power_met = not bool(flight.get("power_shortfall", True))
    reserve_ok = flight["fuel_remaining_kg"]+1e-9 >= reserve_fraction*capacity
    temperature_ok = math.isfinite(max_t3) and max_t3 <= max_t_limit+1e-9
    target_bsfc = constraints.get("target_BSFC_kg_kWh", math.nan)
    target_bsfc_ok = math.isnan(target_bsfc) or (math.isfinite(bsfc) and bsfc < target_bsfc)
    altitude_ok = (constraints.get("minimum_cruise_altitude_m",0)<=0 or
                   max(h["altitude_m"],default=0)>=constraints["minimum_cruise_altitude_m"]-1e-6)
    plane_ok = aircraft["plane_size"].lower() == str(required_plane).lower()
    fuel_cap_ok = burned <= mission.get("fuel_capacity_kg",capacity)+1e-9
    engine_warning = bool(flight.get("engine_warning",False)) or any(h.get("engine_warning",[]))
    numeric_keys = ("time_s","distance_km","altitude_m","weight_kg","fuel_remaining_kg","W_net_kW",
                    "W_available_prop_kW","W_required_prop_kW","T1_K","P1_kPa","T2_K","T3_K","T4_K")
    numeric_valid = all(all(math.isfinite(x) for x in h[k]) for k in numeric_keys)
    numeric_valid = numeric_valid and all(t[i] > t[i-1] for i in range(1,n)) and math.isfinite(residual) and residual <= 1e-6
    required_power = constraints.get("require_power_met",True)
    required_arrival = constraints.get("require_arrival",True)
    target = (route_ok and plane_ok and fuel_cap_ok and temperature_ok and altitude_ok and target_bsfc_ok and
              (not required_arrival or arrived) and (not required_power or power_met) and reserve_ok and
              numeric_valid and not engine_warning)
    route = flight.get("route")
    best_fuel = (_best_possible_route_fuel(route, aircraft, flight.get("fuel_load_kg", capacity))
                 if route else math.nan)
    fuel_ratio = burned / best_fuel if math.isfinite(best_fuel) and best_fuel > 0 else math.nan
    if not target:
        grade = "D" if (arrived and route_ok and numeric_valid) else "F"
    elif math.isfinite(fuel_ratio) and fuel_ratio <= 1.10:
        grade = "A"
    elif math.isfinite(fuel_ratio) and fuel_ratio <= 1.25:
        grade = "B"
    else:
        grade = "C"
    return dict(grade=grade, pass_=target, fuel_burned_kg=burned, fuel_per_km_kg_km=fuel_per_km,
                best_possible_fuel_kg=best_fuel, fuel_ratio_to_best=fuel_ratio,
                average_BSFC_kg_kWh=bsfc, reference_BSFC_range=[ref_min,ref_max],
                thermal_efficiency_time_average=eta_avg, average_cruise_excess_power_kW=excess,
                average_cruise_excess_fraction=excess_fraction, maximum_T3_K=max_t3,
                maximum_energy_residual_kW=residual, arrived=arrived, route_feasible=route_ok,
                power_met=power_met, reserve_ok=reserve_ok, engine_warning=engine_warning,
                numerical_valid=numeric_valid)
