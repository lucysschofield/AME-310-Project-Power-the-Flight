"""Run core Python-port checks and save a report/figures.

Run from the Streamlit folder with: python validation/run_all_validation.py
"""
from __future__ import annotations
import csv, json, math, random, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from engine import engine_cycle, atmosphere, CP, K_AIR, LHV, ETA_COMB
from flight import aircraft_params, route_planner, simulate_flight
from plot_images import chart_grid

OUT=Path(__file__).resolve().parent
FIG=OUT/"figures"; FIG.mkdir(exist_ok=True)

def close(a,b,rtol=1e-10,atol=1e-10): return abs(a-b)<=atol+rtol*max(abs(a),abs(b))

def main():
    rng=random.Random(310)
    max_res={k:0. for k in ["compressor","combustor","turbine","overall"]}
    for _ in range(100):
        mdot=rng.uniform(1,10); rp=rng.uniform(2,20); T3=rng.uniform(1000,1400); nc=rng.uniform(1.4,1.55); alt=rng.uniform(0,9000)
        cycle=engine_cycle(mdot,rp,T3,nc,alt)
        for name,value in cycle["energy_residuals_kW"].items(): max_res[name]=max(max_res[name],abs(value))
    balance=max(max_res.values())<1e-8

    # Independent sea-level hand calculation for the specified course case.
    T1,P1=atmosphere(0); mdot,rp,T3,nc=10.,10.,1400.,1.45
    T2_hand=T1*rp**((nc-1)/nc); Wc_hand=mdot*CP*(T1-T2_hand)
    Qin_hand=mdot*CP*(T3-T2_hand); nt=2*K_AIR-nc
    T4_hand=T3*(1/rp)**((nt-1)/nt); Wt_hand=mdot*CP*(T3-T4_hand)
    Wnet_hand=Wt_hand+Wc_hand; eta_hand=Wnet_hand/Qin_hand
    code=engine_cycle(mdot,rp,T3,nc,0.)
    hand_values={"T2_K":T2_hand,"W_c_kW":Wc_hand,"Qdot_in_kW":Qin_hand,"T4_K":T4_hand,
                 "W_t_kW":Wt_hand,"W_net_kW":Wnet_hand,"eta_th":eta_hand}
    code_values={"T2_K":code["states"]["T2_K"],"W_c_kW":code["W_c_kW"],"Qdot_in_kW":code["Qdot_in_kW"],
                 "T4_K":code["states"]["T4_K"],"W_t_kW":code["W_t_kW"],"W_net_kW":code["W_net_kW"],"eta_th":code["eta_th"]}
    hand_pct=max(abs(hand_values[k]-code_values[k])/max(abs(hand_values[k]),1e-12)*100 for k in hand_values)

    ideal=engine_cycle(10.,10.,1400.,K_AIR,0.)
    ideal_eta=1-10**(-(K_AIR-1)/K_AIR)
    isentropic=abs(ideal["eta_c"]-1)<1e-12 and abs(ideal["eta_t"]-1)<1e-12 and abs(ideal["eta_th"]-ideal_eta)<1e-12
    mass_ok=all(v==10. for v in ideal["mass_flow_kg_s"].values())

    aircraft=aircraft_params("regional"); aircraft["cruise_altitude_m"]=7600.
    route=route_planner("LAX","SFO",aircraft)
    design=dict(mdot_air=8.,rp=10.,T3=1400.,n_c=1.4)
    flight=simulate_flight(route,aircraft,design,30.,aircraft["max_fuel_mass_kg"])
    h=flight["history"]
    heat=sum(h["Qdot_in_kW"][i]*(h["time_s"][i]-h["time_s"][i-1]) for i in range(1,len(h["time_s"])))
    fuel_energy=flight["total_fuel_burned_kg"]*LHV*ETA_COMB
    fuel_rel=abs(fuel_energy-heat)/max(abs(heat),1e-12)*100
    flight_energy=fuel_rel<1e-8

    fuel_dt=[]
    for step in [5,15,30,60,120]:
        sim=simulate_flight(route,aircraft,design,float(step),aircraft["max_fuel_mass_kg"])
        fuel_dt.append((step,sim["total_fuel_burned_kg"]))
    spread=(max(v for _,v in fuel_dt)-min(v for _,v in fuel_dt))/max(sum(v for _,v in fuel_dt)/len(fuel_dt),1e-12)*100
    stable=spread<1.

    rp_vals=[2+i*.5 for i in range(47)]
    eta_vals=[engine_cycle(8.,r,1350.,1.42,7600.)["eta_th"] for r in rp_vals]
    t3_vals=[1000+i*20 for i in range(31)]
    p_vals=[engine_cycle(8.,10.,t,1.42,0.)["W_net_kW"] for t in t3_vals]
    mdot_vals=[1+i*.5 for i in range(19)]
    flow_vals=[engine_cycle(m,10.,1350.,1.42,0.)["W_net_kW"] for m in mdot_vals]
    nc_vals=[1.4+i*.01 for i in range(26)]
    eta_nc=[engine_cycle(8.,10.,1350.,n,0.)["eta_th"] for n in nc_vals]
    altitude_power=[engine_cycle(8.,10.,1350.,1.42,float(h))["W_net_kW"] for h in (0.,3000.,6000.,9000.)]
    density_flow=[engine_cycle(8.,10.,1350.,1.42,float(h))["mdot_air_actual_kg_s"] for h in (0.,3000.,6000.,9000.)]
    trends=(all(b>a for a,b in zip(p_vals,p_vals[1:])) and all(b>a for a,b in zip(flow_vals,flow_vals[1:]))
            and all(b>=a-1e-12 for a,b in zip(eta_vals,eta_vals[1:])) and all(b<=a+1e-12 for a,b in zip(eta_nc,eta_nc[1:]))
            and all(b<a for a,b in zip(altitude_power,altitude_power[1:]))
            and all(b<a for a,b in zip(density_flow,density_flow[1:])))
    bsfc=code["BSFC_kg_kWh"]
    real_direction=bsfc < aircraft["reference"]["BSFC_min_kg_kWh"]
    checks=[
        ("Device energy balances",balance,f"Maximum residual {max(max_res.values()):.3e} kW"),
        ("Hand calculation agreement",hand_pct<1e-10,f"Maximum relative difference {hand_pct:.3e}%"),
        ("Isentropic / ideal Brayton limit",isentropic,f"eta_c={ideal['eta_c']:.6f}, eta_t={ideal['eta_t']:.6f}, eta={ideal['eta_th']:.6f}"),
        ("Air mass conservation",mass_ok,"All device air mass flows equal"),
        ("Flight fuel-energy balance",flight_energy,f"Relative energy mismatch {fuel_rel:.3e}%"),
        ("Time-step stability",stable,f"Fuel spread across 5-120 s steps {spread:.3f}%"),
        ("Expected parameter trends",trends,"Power rises with T3/airflow and falls with altitude-density-corrected airflow; efficiency trends remain physical"),
        ("Ideal-vs-real BSFC direction",real_direction,f"Ideal BSFC {bsfc:.3f}; real reference {aircraft['reference']['BSFC_min_kg_kWh']:.3f}-{aircraft['reference']['BSFC_max_kg_kWh']:.3f}"),
    ]
    report=[dict(Check=n,Status="PASS" if ok else "FAIL",Details=detail) for n,ok,detail in checks]
    with (OUT/"validation_report.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["Check","Status","Details"]); w.writeheader(); w.writerows(report)
    summary=dict(checks=report,max_device_residuals_kW=max_res,hand_calculation=hand_values,
                 isentropic_ideal=ideal_eta,timestep_fuel_kg=fuel_dt)
    (OUT/"validation_report.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")

    balance_series=[dict(name=name,x=[0,1],y=[value,value],color=color) for (name,value),color in zip(max_res.items(),["#00bdd2","#f3a340","#43cf94","#b48cff"])]
    chart_grid(FIG/"energy_residuals.png","100 RANDOM ENGINE-CYCLE ENERGY-BALANCE CHECKS",[
        dict(title="Maximum absolute device residual",xlabel="Device index",ylabel="Residual (kW)",series=balance_series,xlim=(0,1),ylim=(0,max(max_res.values()) if max(max_res.values())>1e-15 else 1e-15))])
    chart_grid(FIG/"fuel_vs_timestep.png","FLIGHT FUEL VS. TIME STEP",[
        dict(title="Total route fuel burn",xlabel="Integration step (s)",ylabel="Fuel burned (kg)",series=[dict(name="Fuel",x=[x for x,_ in fuel_dt],y=[y for _,y in fuel_dt],color="#007e94")])])
    chart_grid(FIG/"engine_trend_checks.png","ENGINE PARAMETER TREND CHECKS",[
        dict(title="Power vs. T3",xlabel="T3 (K)",ylabel="Wnet (kW)",series=[dict(name="Wnet",x=t3_vals,y=p_vals)]),
        dict(title="Power vs. airflow",xlabel="Airflow (kg/s)",ylabel="Wnet (kW)",series=[dict(name="Wnet",x=mdot_vals,y=flow_vals)]),
        dict(title="Efficiency vs. pressure ratio",xlabel="rp (-)",ylabel="Efficiency (-)",series=[dict(name="eta_th",x=rp_vals,y=eta_vals)]),
        dict(title="Efficiency vs. compressor exponent",xlabel="n_c (-)",ylabel="Efficiency (-)",series=[dict(name="eta_th",x=nc_vals,y=eta_nc)]),
    ])
    for row in report: print(f"{row['Status']:4} | {row['Check']:34} | {row['Details']}")
    if not all(ok for _,ok,_ in checks): raise SystemExit("One or more validation checks failed.")
    print(f"\nValidation passed. Artifacts: {OUT}")

if __name__=="__main__": main()
