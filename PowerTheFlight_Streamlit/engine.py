"""Power the Flight engine-cycle model.

All thermodynamic calculations live here, separate from Streamlit.
Units: K, kPa, kW, kg/s, kJ/(kg K). The equations mirror the MATLAB model.
"""
from __future__ import annotations

import math
from typing import Any

CP = 1.005
K_AIR = 1.4
R_AIR = 0.287
LHV = 43_000.0
ETA_COMB = 0.99


def atmosphere(altitude_m: float) -> tuple[float, float]:
    """ISA temperature [K] and pressure [kPa] from 0 to 20 km."""
    h = float(altitude_m)
    if not math.isfinite(h) or not 0 <= h <= 20_000:
        raise ValueError("Altitude must be finite and between 0 and 20,000 m.")
    t0, p0, lapse, g, r, tropopause = 288.15, 101.325, 0.0065, 9.80665, 287.0, 11_000.0
    t11 = t0 - lapse * tropopause
    p11 = p0 * (t11 / t0) ** (g / (r * lapse))
    if h <= tropopause:
        t = t0 - lapse * h
        p = p0 * (t / t0) ** (g / (r * lapse))
    else:
        t = t11
        p = p11 * math.exp(-g * (h - tropopause) / (r * t11))
    return t, p


def engine_cycle(mdot_air: float, rp: float, T3: float, n_c: float,
                 altitude: float = 0.0) -> dict[str, Any]:
    """Run compressor -> constant-pressure combustor -> turbine.

    Compressor: T2=T1*rp**((nc-1)/nc); Wc=mdot*cp*(T1-T2), negative.
    Combustor: P3=P2; Qin=mdot*cp*(T3-T2); mfuel=Qin/(LHV*eta_comb).
    Turbine: nt=2*k-nc; T4=T3*(P4/P3)**((nt-1)/nt); Wt=mdot*cp*(T3-T4).
    The mdot_air input is a sea-level-rated engine airflow [kg/s]. The actual
    inlet flow is density limited: mdot = mdot_SL*(rho/rho_SL), with
    rho=P/(R*T). Ideal gas, constant cp/k, SSSF, negligible KE/PE, no
    pressure losses, exhaust to ambient, and added fuel mass neglected in
    device balances.
    """
    vals = (mdot_air, rp, T3, n_c, altitude)
    if not all(math.isfinite(float(v)) for v in vals):
        raise ValueError("All engine inputs must be finite scalars.")
    if mdot_air <= 0 or rp <= 0 or n_c <= 0 or T3 <= 0:
        raise ValueError("Airflow, pressure ratio, temperatures, and exponent must be positive.")
    T1, P1 = atmosphere(altitude)
    # Density-limited inlet flow: the design airflow is the sea-level rating.
    # P is in kPa and R in kJ/(kg K), so P/(R*T) gives kg/m^3.
    rho1 = P1 / (R_AIR * T1)
    rho_sl = 101.325 / (R_AIR * 288.15)
    density_ratio = rho1 / rho_sl
    mdot_air_actual = mdot_air * density_ratio
    T2 = T1 * rp ** ((n_c - 1) / n_c)
    P2 = rp * P1
    T2s = T1 * rp ** ((K_AIR - 1) / K_AIR)
    eta_c = (T2s - T1) / (T2 - T1) if T2 != T1 else 1.0
    Wc = mdot_air_actual * CP * (T1 - T2)
    P3 = P2
    qin = mdot_air_actual * CP * (T3 - T2)
    mfuel = qin / (LHV * ETA_COMB)
    nt = 2 * K_AIR - n_c
    T4 = T3 * (P1 / P3) ** ((nt - 1) / nt)
    T4s = T3 * (P1 / P3) ** ((K_AIR - 1) / K_AIR)
    eta_t = (T3 - T4) / (T3 - T4s) if T3 != T4s else 1.0
    Wt = mdot_air_actual * CP * (T3 - T4)
    Wnet = Wt + Wc
    qex = mdot_air_actual * CP * (T4 - T1)
    residuals = {
        "compressor": Wc + mdot_air_actual * CP * (T2 - T1),
        "combustor": qin - mdot_air_actual * CP * (T3 - T2),
        "turbine": Wt + mdot_air_actual * CP * (T4 - T3),
        "overall": qin - Wnet - qex,
    }
    warnings = {
        "turbine_temperature_limit": T3 > 1400,
        "no_positive_shaft_power": T4 <= T1 or Wnet <= 0,
        "invalid_compressor_design": rp < 1 or n_c < K_AIR,
        "combustor_would_require_cooling": T2 >= T3,
    }
    entropy = {
        "s1": 0.0,
        "s2": CP * math.log(T2 / T1) - R_AIR * math.log(P2 / P1),
        "s3": CP * math.log(T3 / T1) - R_AIR * math.log(P3 / P1),
        "s4": CP * math.log(T4 / T1),
    }
    return {
        "states": {"T1_K": T1, "P1_kPa": P1, "T2_K": T2, "P2_kPa": P2,
                   "T3_K": T3, "P3_kPa": P3, "T4_K": T4, "P4_kPa": P1},
        "W_c_kW": Wc, "W_t_kW": Wt, "W_net_kW": Wnet,
        "Qdot_in_kW": qin, "Qdot_exhaust_kW": qex, "mdot_fuel_kg_s": mfuel,
        "eta_c": eta_c, "eta_t": eta_t,
        "eta_th": Wnet / qin if qin else math.nan,
        "back_work_ratio": abs(Wc) / Wt if Wt else math.nan,
        "n_t": nt, "entropy_kJ_kgK": entropy,
        "BSFC_kg_kWh": 3600 * mfuel / Wnet if Wnet else math.nan,
        "energy_residuals_kW": residuals,
        "mass_flow_kg_s": {"compressor_in": mdot_air_actual, "compressor_out": mdot_air_actual,
                           "combustor_in": mdot_air_actual, "combustor_out": mdot_air_actual,
                           "turbine_in": mdot_air_actual, "turbine_out": mdot_air_actual},
        "validity": {"valid": not any(warnings.values()), "warnings": warnings},
        "mdot_air_sea_level_kg_s": mdot_air,
        "mdot_air_actual_kg_s": mdot_air_actual,
        "density_ratio": density_ratio,
        "inputs": {"mdot_air": mdot_air, "rp": rp, "T3": T3, "n_c": n_c, "altitude": altitude},
    }
