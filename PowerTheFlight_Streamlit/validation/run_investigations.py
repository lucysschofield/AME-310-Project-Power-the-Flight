"""Create Python-port parameter studies, publication-style PNGs, and CSVs."""
from __future__ import annotations
import csv, math, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"results"; OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT))
from engine import engine_cycle
from flight import aircraft_params, flight_power_required, route_planner, simulate_flight
from plot_images import chart_grid, heatmap

BLUE="#007e94"; ORANGE="#e27d31"; GREEN="#27966d"

def save_rows(name, rows):
    path=OUT/(name+".csv")
    if rows:
        with path.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return path

def main():
    # Study 1: compressor work rises with rp; the best net-power ratio can differ from the efficiency optimum.
    rp=np.linspace(2,25,94); cycles=[engine_cycle(8.,float(r),1350.,1.42,0.) for r in rp]
    wn=np.array([c["W_net_kW"] for c in cycles]); eta=np.array([c["eta_th"] for c in cycles])
    save_rows("investigation_01_pressure_ratio",[dict(rp=float(r),W_net_kW=float(w),eta_th=float(e)) for r,w,e in zip(rp,wn,eta)])
    i1=int(np.argmax(wn)); i2=int(np.argmax(eta))
    chart_grid(OUT/"investigation_01_pressure_ratio.png","PRESSURE RATIO TRADE-OFF · POWER VS. EFFICIENCY OPTIMA",[
        dict(title=f"Net power optimum: rp={rp[i1]:.2f}",xlabel="Compressor pressure ratio, rp",ylabel="Net shaft power (kW)",series=[dict(name="Wnet",x=rp,y=wn,color=BLUE)],vlines=[(float(rp[i1]),"Power max",BLUE)]),
        dict(title=f"Efficiency optimum: rp={rp[i2]:.2f}",xlabel="Compressor pressure ratio, rp",ylabel="Thermal efficiency (-)",series=[dict(name="eta_th",x=rp,y=eta,color=ORANGE)],vlines=[(float(rp[i2]),"Efficiency max",ORANGE)])])
    print(f"Study 1 maxima: power rp={rp[i1]:.2f}; efficiency rp={rp[i2]:.2f}")

    # Study 2: increasing T3 raises turbine work and fuel input; vertical line is the model's material limit.
    t3=np.linspace(1000,1600,61); cs=[engine_cycle(8.,10.,float(t),1.42,0.) for t in t3]
    rows=[dict(T3_K=float(t),W_net_kW=c["W_net_kW"],mdot_fuel_kg_s=c["mdot_fuel_kg_s"]) for t,c in zip(t3,cs)]; save_rows("investigation_02_T3",rows)
    chart_grid(OUT/"investigation_02_T3.png","TURBINE INLET TEMPERATURE · POWER AND FUEL FLOW",[
        dict(title="Net shaft power",xlabel="T3 (K)",ylabel="Wnet (kW)",series=[dict(name="Wnet",x=t3,y=[c["W_net_kW"] for c in cs],color=BLUE)],vlines=[(1400,"Material limit", "#c83247")]),
        dict(title="Fuel flow",xlabel="T3 (K)",ylabel="Fuel flow (kg/s)",series=[dict(name="Fuel",x=t3,y=[c["mdot_fuel_kg_s"] for c in cs],color=ORANGE)],vlines=[(1400,"Material limit", "#c83247")])])

    # Study 3: compressor/turbine mirror assumption means increasing n_c increases losses on both sides.
    nc=np.linspace(1.4,1.65,51); cs=[engine_cycle(8.,10.,1350.,float(n),0.) for n in nc]
    rows=[dict(n_c=float(n),W_c_kW=c["W_c_kW"],W_t_kW=c["W_t_kW"],W_net_kW=c["W_net_kW"],eta_th=c["eta_th"],back_work_ratio=c["back_work_ratio"]) for n,c in zip(nc,cs)]; save_rows("investigation_03_polytropic_exponent",rows)
    chart_grid(OUT/"investigation_03_polytropic_exponent.png","POLYTROPIC EXPONENT · DEVICE WORK AND CYCLE PERFORMANCE",[
        dict(title="Work and net shaft power",xlabel="Compressor exponent n_c",ylabel="Power (kW)",series=[
            dict(name="Wc",x=nc,y=[c["W_c_kW"] for c in cs],color=BLUE),dict(name="Wt",x=nc,y=[c["W_t_kW"] for c in cs],color=ORANGE),dict(name="Wnet",x=nc,y=[c["W_net_kW"] for c in cs],color=GREEN)]),
        dict(title="Thermal efficiency",xlabel="Compressor exponent n_c",ylabel="eta_th (-)",series=[dict(name="eta_th",x=nc,y=[c["eta_th"] for c in cs],color=BLUE)]),
        dict(title="Back-work ratio",xlabel="Compressor exponent n_c",ylabel="|Wc|/Wt (-)",series=[dict(name="BWR",x=nc,y=[c["back_work_ratio"] for c in cs],color=ORANGE)])])

    # Study 4: density correction reduces actual airflow, power, and fuel flow with altitude.
    # The plotted input is fixed sea-level-rated airflow; actual inlet flow follows rho/rho_SL.
    alt=np.linspace(0,9000,46); cs=[engine_cycle(8.,10.,1350.,1.42,float(h)) for h in alt]
    save_rows("investigation_04_altitude",[dict(altitude_m=float(h),mdot_air_sea_level_kg_s=8.,mdot_air_actual_kg_s=c["mdot_air_actual_kg_s"],W_net_kW=c["W_net_kW"],mdot_fuel_kg_s=c["mdot_fuel_kg_s"],T1_K=c["states"]["T1_K"],P1_kPa=c["states"]["P1_kPa"]) for h,c in zip(alt,cs)])
    chart_grid(OUT/"investigation_04_altitude.png","ALTITUDE EFFECT · DENSITY-LIMITED ENGINE AIRFLOW",[
        dict(title="Net shaft power",xlabel="Altitude (m)",ylabel="Wnet (kW)",series=[dict(name="Wnet",x=alt,y=[c["W_net_kW"] for c in cs],color=BLUE)]),
        dict(title="Fuel flow",xlabel="Altitude (m)",ylabel="Fuel flow (kg/s)",series=[dict(name="Fuel",x=alt,y=[c["mdot_fuel_kg_s"] for c in cs],color=ORANGE)]),
        dict(title="Actual inlet airflow",xlabel="Altitude (m)",ylabel="Airflow (kg/s)",series=[dict(name="Actual flow",x=alt,y=[c["mdot_air_actual_kg_s"] for c in cs],color=GREEN)])])

    # Study 5: LAX-DEN trade-off surface. Invalid temperature / shortfall / fuel starvation = NaN (infeasible).
    aircraft=aircraft_params("regional"); aircraft["cruise_altitude_m"]=10000.; aircraft["range_km"]=1600.
    route=route_planner("LAX","DEN",aircraft); mdots=np.linspace(4,20,9); temps=np.linspace(1200,1400,9); fuel=np.full((len(temps),len(mdots)),np.nan)
    for ti,t in enumerate(temps):
        for mi,m in enumerate(mdots):
            sim=simulate_flight(route,aircraft,dict(mdot_air=float(m),rp=12.,T3=float(t),n_c=1.4),120.,4500.)
            reserve_required=aircraft["reserve_fraction"]*aircraft["max_fuel_mass_kg"]
            if (sim["arrived"] and not sim["power_shortfall"] and not sim["fuel_exhausted"] and
                    not sim["temperature_limit_exceeded"] and sim["fuel_remaining_kg"]>=reserve_required):
                fuel[ti,mi]=sim["total_fuel_burned_kg"]
    rows=[]
    for ti,t in enumerate(temps):
        for mi,m in enumerate(mdots): rows.append(dict(mdot_air_kg_s=float(m),T3_K=float(t),fuel_burned_kg=float(fuel[ti,mi]) if np.isfinite(fuel[ti,mi]) else "infeasible"))
    save_rows("investigation_05_LAX_DEN_tradeoff",rows)
    heatmap(OUT/"investigation_05_LAX_DEN_tradeoff.png","LAX TO DENVER · FUEL / FEASIBILITY TRADE-OFF (rp=12)",
            "Air mass flow per engine (kg/s)","Turbine inlet temperature T3 (K)",list(mdots),list(temps),fuel.tolist(),"Fuel (kg)")

    # Study 6: size sea-level airflow for climb power, then reject any flight that
    # still has a phase shortfall, fuel exhaustion, or less than 10% fuel reserve.
    distances=np.linspace(100,1600,16); rows=[]
    distance_series=[]
    for size,color in [("small",GREEN),("regional",BLUE)]:
        ac=aircraft_params(size); ac["cruise_altitude_m"]=min(ac["cruise_altitude_m"],9000.)
        initial_mass=ac["empty_mass_kg"]+ac["max_fuel_mass_kg"]
        power=flight_power_required(ac,initial_mass)
        unit_flows=[]
        for phase in ("climb","cruise"):
            phase_data=next(q for q in route_planner("LAX","SFO",ac)["phases"] if q["name"]==phase)
            altitude=phase_data["altitude_end_m"] if phase=="climb" else phase_data["altitude_start_m"]
            required=power["climb_propulsive_kW"] if phase=="climb" else power["cruise_propulsive_kW"]
            unit=engine_cycle(1.,10.,1380.,1.4,altitude)["W_net_kW"]
            unit_flows.append(required/(unit*ac["engine_count"]*ac["propeller_efficiency_cruise"]))
        flow=max(unit_flows)*1.03
        vals=[]
        for d in distances:
            # Place a custom point approximately d km north of LAX (short regional-scale study range).
            dest={"latitude_deg":33.9416+d/111.2,"longitude_deg":-118.4085,"name":"Synthetic distance point"}
            rt=route_planner("LAX",dest,ac)
            reason=""
            if d>ac["range_km"]: reason="outside range"
            elif not rt["phase_fit_feasible"]: reason="climb/descent do not fit"
            elif flow>20.: reason="required climb airflow exceeds design range"
            else:
                sim=simulate_flight(rt,ac,dict(mdot_air=flow,rp=10.,T3=1380.,n_c=1.4),120.,ac["max_fuel_mass_kg"])
                reserve=ac["reserve_fraction"]*ac["max_fuel_mass_kg"]
                if sim["power_shortfall"]: reason="climb/cruise power shortfall"
                elif sim["fuel_exhausted"] or sim["fuel_remaining_kg"]<reserve: reason="fuel reserve below 10%"
                elif sim["temperature_limit_exceeded"]: reason="material temperature limit"
                else: val=sim["total_fuel_burned_kg"]
            if reason: val=math.nan
            vals.append(val); rows.append(dict(plane_size=size,distance_km=float(d),range_limit_km=ac["range_km"],
                design_airflow_kg_s=flow,climb_feasible=not bool(reason),fuel_burned_kg=val if math.isfinite(val) else "infeasible: "+reason))
        distance_series.append(dict(name=f"{size.title()} class · range {ac['range_km']} km",x=distances,y=vals,color=color))
    save_rows("investigation_06_fuel_vs_distance",rows)
    chart_grid(OUT/"investigation_06_fuel_vs_distance.png","FUEL REQUIRED VS. DISTANCE BY AIRCRAFT CLASS",[
        dict(title="Fuel burned; shaded class limits in CSV",xlabel="Route distance (km)",ylabel="Fuel burned (kg)",series=distance_series,
             vlines=[(1000,"Small range",GREEN),(1600,"Regional range",BLUE)])])
    print(f"Saved six studies (7 CSV files, 7 PNGs) to {OUT}")

if __name__=="__main__": main()
