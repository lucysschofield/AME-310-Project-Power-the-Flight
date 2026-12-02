"""Power the Flight — Streamlit interface for the AME 310 virtual lab.

Run with: streamlit run app.py
Presentation only: all thermodynamic/flight calculations are delegated to
engine.py, flight.py, and game.py.
"""
from __future__ import annotations

import copy
import csv
import io
import math
import os
from datetime import datetime
from bisect import bisect_left
from pathlib import Path
from time import monotonic

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from engine import engine_cycle
from flight import AIRPORTS, aircraft_params, atmosphere, flight_assessment, flight_power_required, route_planner, simulate_flight
from game import missions, score_flight
from plot_images import chart_grid

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
BG, PANEL, CARD, FG, MUTED, CYAN = "#090e16", "#101925", "#142232", "#e0eaf2", "#7d94a8", "#00c7dc"
GREEN, AMBER, RED = "#42d392", "#f3b545", "#ff667a"
AIRPORT_CODES = list(AIRPORTS)
DEFAULT_ENGINE = dict(mdot_air=4.5, rp=10., T3=1300., n_c=1.45)

st.set_page_config(page_title="Power the Flight | AME 310", page_icon="✈️", layout="wide", initial_sidebar_state="collapsed")
st.markdown(f"""
<style>
:root {{ --bg:{BG}; --panel:{PANEL}; --card:{CARD}; --fg:{FG}; --muted:{MUTED}; --accent:{CYAN}; }}
.stApp {{background: radial-gradient(ellipse at 78% -10%, #15364a 0, {BG} 44%); color:var(--fg); font-family:'Segoe UI',Arial,sans-serif;}}
[data-testid="stHeader"] {{background:transparent;}}
[data-testid="stToolbar"] {{visibility:hidden;}}
section.main > div {{padding-top:1.35rem; max-width:1550px;}}
h1,h2,h3,.brand {{font-family:'Arial Narrow','Segoe UI',sans-serif; letter-spacing:.07em;}}
h1 {{font-size:2.35rem!important; color:{FG};}}
h2 {{color:{CYAN}; font-size:1.45rem!important;}}
h3 {{color:{FG};}}
[data-testid="stMetric"] {{background:linear-gradient(140deg,{CARD},{PANEL}); border:1px solid #24384b; padding:14px 16px; border-radius:9px;}}
[data-testid="stMetricLabel"] {{color:{MUTED}!important; letter-spacing:.08em; text-transform:uppercase; font-size:.72rem;}}
[data-testid="stMetricValue"] {{color:{FG}; font-size:1.4rem;}}
[data-testid="stVerticalBlockBorderWrapper"] {{border-color:#26394b!important; background:rgba(16,25,37,.78); border-radius:10px;}}
.eyebrow {{color:{CYAN};font-size:.78rem;font-weight:700;letter-spacing:.19em;text-transform:uppercase;}}
.subtle {{color:{MUTED};}}
.status-chip {{display:inline-block;padding:.34rem .7rem;border-radius:999px;border:1px solid #2b485c;color:{CYAN};font-size:.78rem;letter-spacing:.09em;font-weight:700;}}
.rule {{height:1px;background:linear-gradient(90deg,transparent,#23566b,transparent);margin:1rem 0;}}
.big-title {{font-family:'Barlow Condensed',sans-serif;font-weight:700;letter-spacing:.11em;font-size:3.2rem;color:{FG};text-align:center;margin:.2rem 0 0;}}
.menu-sub {{color:{CYAN};font-size:.94rem;letter-spacing:.15em;text-align:center;font-weight:600;}}
.warning-box {{border-left:4px solid {AMBER};background:#332a17;padding:10px 14px;border-radius:4px;color:#ffe2a5;}}
.good-box {{border-left:4px solid {GREEN};background:#102b24;padding:10px 14px;border-radius:4px;color:#bdf5dc;}}
.bad-box {{border-left:4px solid {RED};background:#351c24;padding:10px 14px;border-radius:4px;color:#ffd1d9;}}
div.stButton > button {{border-radius:6px;border:1px solid #2c5268;background:linear-gradient(145deg,#15354a,#102434);color:{FG};font-weight:700;letter-spacing:.055em;min-height:2.65rem;}}
div.stButton > button:hover {{border-color:{CYAN};color:#fff;}}
div[data-baseweb="select"] > div, input, textarea {{background-color:{CARD}!important;color:{FG}!important;border-color:#294155!important;}}
[data-testid="stSlider"] [data-baseweb="slider"] {{accent-color:{CYAN};}}
.stCaption {{color:{MUTED}!important;}}
</style>
""", unsafe_allow_html=True)


def init_state() -> None:
    defaults = {"screen":"menu", "completed_missions":[], "selected_mission":None,
                "flight_result":None, "route":None, "aircraft":None, "flight_segments":[],
                "flight_running":False, "flight_cursor":0, "flight_speed":60, "flight_saved_design":None,
                "flight_playback_time_s":0.0, "flight_last_wall_s":None, "flight_feedback":None,                 "cycle_tutorial_complete":False}
    for key, value in defaults.items():
        if key not in st.session_state: st.session_state[key] = value


def header(title: str, section: str = "VIRTUAL THERMODYNAMICS LABORATORY") -> None:
    c1, c2 = st.columns([5,1])
    with c1:
        st.markdown(f'<div class="eyebrow">{section} · AME 310</div><h1 style="margin:.15rem 0 0">{title}</h1>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
        if st.button("⌂  MAIN MENU", key=f"home_{title}", width="stretch"):
            st.session_state.screen="menu"; st.rerun()
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)


def card_title(text: str, tag: str = "") -> None:
    st.markdown(f'<div class="eyebrow">{tag}</div><h2>{text}</h2>', unsafe_allow_html=True)


def chart_style(fig: go.Figure, height: int = 330) -> go.Figure:
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#101925",
                      font=dict(color=FG, family="Inter, sans-serif", size=11),
                      margin=dict(l=45,r=18,t=44,b=42), legend=dict(orientation="h",y=1.12,x=0),
                      hovermode="x unified")
    fig.update_xaxes(gridcolor="#243444", zerolinecolor="#32495a")
    fig.update_yaxes(gridcolor="#243444", zerolinecolor="#32495a")
    return fig


def cycle_schematic(cycle: dict, title: str = "COMPRESSOR  →  COMBUSTOR  →  TURBINE") -> go.Figure:
    s=cycle["states"]
    fig=go.Figure()
    blocks=[(1.25,"COMPRESSOR",f"Wc {cycle['W_c_kW']:.0f} kW"),(4.45,"COMBUSTOR",f"Qin {cycle['Qdot_in_kW']:.0f} kW"),(7.65,"TURBINE",f"Wt {cycle['W_t_kW']:.0f} kW")]
    for x,label,sub in blocks:
        hot = label == "COMBUSTOR" and s["T3_K"] > 1400
        edge = RED if hot else CYAN
        fill = "#3b1b25" if hot else "#142638"
        fig.add_shape(type="rect",x0=x-.86,x1=x+.86,y0=1.0,y1=2.8,line=dict(color=edge,width=2),fillcolor=fill)
        fig.add_annotation(x=x,y=2.12,text=f"<b>{label}</b>",showarrow=False,font=dict(color=FG,size=12))
        fig.add_annotation(x=x,y=1.58,text=sub,showarrow=False,font=dict(color=CYAN,size=11))
    for x0,x1 in [(2.12,3.58),(5.32,6.78)]:
        fig.add_annotation(x=x1,y=1.9,ax=x0,ay=1.9,text="",showarrow=True,arrowhead=3,arrowcolor=CYAN,arrowsize=1.5,arrowwidth=2)
    # One shaft joining the three devices, following the original live schematic.
    fig.add_shape(type="line",x0=.5,x1=8.5,y0=.63,y1=.63,line=dict(color="#54768c",width=3))
    fig.add_annotation(x=4.5,y=.32,text=f"ONE SHAFT  ·  Wnet = {cycle['W_net_kW']:.1f} kW",showarrow=False,font=dict(color=GREEN,size=12))
    state_x=[.38,3.35,5.6,8.65]
    for i,(x,num) in enumerate(zip(state_x,[1,2,3,4])):
        t=s[f"T{i+1}_K"]; p=s[f"P{i+1}_kPa"]
        fig.add_trace(go.Scatter(x=[x],y=[3.62],mode="markers+text",text=[f"STATE {num}<br>{t:.1f} K · {p:.1f} kPa"],
                                 textposition="top center",marker=dict(size=8,color=CYAN),showlegend=False,
                                 hovertemplate=f"State {num}<br>T={t:.2f} K<br>P={p:.2f} kPa<extra></extra>"))
    fig.update_layout(title=dict(text=title,x=.02,font=dict(size=13,color=CYAN)),showlegend=False)
    fig.update_xaxes(visible=False,range=[-.25,9.25]); fig.update_yaxes(visible=False,range=[0,4.75])
    return chart_style(fig,315)


def ts_chart(cycle: dict) -> go.Figure:
    s=cycle["states"]; ent=cycle["entropy_kJ_kgK"]
    xs=[ent[f"s{i}"] for i in range(1,5)]; ys=[s[f"T{i}_K"] for i in range(1,5)]
    fig=go.Figure(); fig.add_trace(go.Scatter(x=xs+[xs[0]],y=ys+[ys[0]],mode="lines+markers+text",
        text=["1","2","3","4",""],textposition="top center",line=dict(color=CYAN,width=3),marker=dict(size=9),name="Cycle"))
    fig.update_layout(title="T–s DIAGRAM  |  IDEAL-GAS ENTROPY",xaxis_title="Entropy relative to state 1 (kJ/kg K)",yaxis_title="Temperature (K)")
    return chart_style(fig)


def power_chart(cycle: dict) -> go.Figure:
    values=[cycle["W_t_kW"],abs(cycle["W_c_kW"]),cycle["W_net_kW"],cycle["Qdot_in_kW"]]
    fig=go.Figure(go.Bar(x=["Wt","|Wc|","Wnet","Q̇in"],y=values,marker_color=[CYAN,"#768da0",GREEN,AMBER],text=[f"{x:.0f}" for x in values],textposition="outside"))
    fig.update_layout(title="POWER / HEAT RATES",yaxis_title="Rate (kW)")
    return chart_style(fig)


def render_menu() -> None:
    st.markdown('<div style="height:7vh"></div><div class="big-title">POWER THE FLIGHT</div><div class="menu-sub">AME 310&nbsp;&nbsp; | &nbsp;&nbsp;VIRTUAL THERMODYNAMICS LABORATORY</div><p style="text-align:center;color:#7d94a8;letter-spacing:.18em;font-size:.8rem;margin-top:1.2rem">ENGINEERING CONTROL ROOM</p>', unsafe_allow_html=True)
    st.markdown('<div style="height:2vh"></div>',unsafe_allow_html=True)
    left,center,right=st.columns([1.1,1.45,1.1])
    with center:
        for label,screen,key in [("MISSION MODE","missions","main_mission"),("FREE-PLAY LAB","freeplay","main_free"),("COMPARISON MODE","comparison","main_compare"),("ABOUT / ASSUMPTIONS","about","main_about")]:
            if st.button(label,key=key,width="stretch"): st.session_state.screen=screen; st.rerun()
        st.markdown('<p style="text-align:center;color:#7d94a8;letter-spacing:.2em;margin-top:1.7rem">DESIGN&nbsp;&nbsp; | &nbsp;&nbsp;ANALYZE&nbsp;&nbsp; | &nbsp;&nbsp;FLY</p>',unsafe_allow_html=True)
        if st.button("QUICK TOUR",key="quick_tour",width="stretch"): st.session_state.screen="tour"; st.rerun()


def render_about() -> None:
    header("MODEL SCOPE AND ASSUMPTIONS","ABOUT / ASSUMPTIONS")
    st.markdown("""
### ENGINE CYCLE
- Think of this as a three-step air path: the compressor squeezes air and raises its pressure; the combustor burns fuel to heat that pressurized air; the turbine expands hot gas and takes out work. The order matters because compressed air is needed for heat addition, and the turbine must receive hot, high-pressure gas to produce shaft work.
- Air is an ideal gas with constant `cp = 1.005 kJ/(kg K)`, `k = 1.4`, and `R = 0.287 kJ/(kg K)`.
- Compressor and turbine use polytropic temperature-pressure relations; `n_t = 2k - n_c` is the model's mirrored-quality assumption.
- Combustor pressure loss is neglected (`P3 = P2`); exhaust returns to ambient (`P4 = P1`). Fuel mass is neglected in air balances.
- Jet-A LHV is 43,000 kJ/kg with 0.99 combustion efficiency. Device kinetic and potential energy changes are negligible.

### FLIGHT MODEL
- Ambient conditions use the bundled ISA model from 0 to 20,000 m. Engine airflow is sea-level-rated and scales with inlet density (`mdot = mdot_SL × rho/rho_SL`).
- Drag is estimated from `Weight/(L/D)`; cruise speed, lift-to-drag ratio, propeller efficiency, and climb rate are fixed by aircraft class.
- Climb uses about 2× cruise power; descent uses 10% engine airflow and power. Fuel burn changes aircraft weight.
- No wind, acceleration, runway, payload, or weather model is included. Aircraft/engine reference values are approximate class estimates.

### LIMITS
- Turbine inlet temperature above 1,400 K is flagged. This is a teaching model, not certified aircraft performance software.
""")

    render_cycle_order_game("about")

def render_cycle_order_game(prefix: str) -> None:
    """Teach the cycle order: compressor, heat addition, then turbine work."""
    st.markdown("#### Put the engine parts in the order air encounters them")
    options = ["Compressor", "Combustor", "Turbine"]
    cols = st.columns(3)
    selected = [col.selectbox(f"Step {i}", options, key=f"{prefix}_cycle_{i}") for i, col in enumerate(cols, 1)]
    if st.button("CHECK COMPONENT ORDER", key=f"{prefix}_cycle_check", width="stretch"):
        st.session_state[f"{prefix}_cycle_checked"] = selected == options
    if st.session_state.get(f"{prefix}_cycle_checked", False):
        st.session_state.cycle_tutorial_complete = True
        st.success("Correct: Compressor → Combustor → Turbine.")
        st.write("The compressor raises air pressure first. The combustor adds heat to this pressurized air. The turbine then expands the hot, pressurized gas to make shaft work that turns the compressor and propeller.")
        if prefix == "mission" and st.button("CONTINUE TO MISSION LIST", key="mission_cycle_continue", width="stretch"):
            st.rerun()
    elif f"{prefix}_cycle_checked" in st.session_state:
        st.error("Follow the flow: compress air before burning fuel, then let the turbine extract work from the hot gas.")

def render_tour() -> None:
    header("QUICK TOUR","START HERE")
    pages=[("01 · DESIGN","Use the Free-Play Lab sliders to explore airflow, pressure ratio, turbine inlet temperature, compressor quality, and altitude."),
           ("02 · PLAN","Choose a route and aircraft, then inspect phase times, power demand, fuel use, and range feasibility."),
           ("03 · FLY","Watch the route progress and see changing ambient conditions, fuel, power, and turbine temperature."),
           ("04 · COMPARE","Run two route/engine designs together and export the flight metrics for review."),
           ("05 · EXPLAIN","Performance grades follow documented engineering thresholds; excess cruise power counts as wasted output.")]
    for title,body in pages:
        with st.container(border=True): st.markdown(f"### {title}\n{body}")
    if st.button("BACK TO MAIN MENU",key="tour_home"): st.session_state.screen="menu"; st.rerun()


def render_freeplay() -> None:
    header("FREE-PLAY LAB","ENGINE CYCLE · LIVE STATE MONITOR")
    a,b=st.columns([.82,2.18],gap="large")
    with a:
        card_title("ENGINE INPUTS","DESIGN CONTROLS")
        mdot=st.slider("Sea-level-rated air mass flow  ·  kg/s",.5,20.,float(st.session_state.get("fp_mdot",4.5)),.05,key="fp_mdot")
        rp=st.slider("Compressor pressure ratio  ·  P2/P1",.5,25.,float(st.session_state.get("fp_rp",10.)),.1,key="fp_rp")
        T3=st.slider("Turbine inlet temperature  ·  K",800.,1600.,float(st.session_state.get("fp_T3",1300.)),5.,key="fp_T3")
        nc=st.slider("Engine quality  ·  n_c",1.4,1.65,float(st.session_state.get("fp_nc",1.45)),.005,key="fp_nc")
        alt=st.slider("Altitude  ·  m",0.,20000.,float(st.session_state.get("fp_alt",0.)),100.,key="fp_alt")
        st.caption("Engine quality: 1.40 = perfect; higher n_c means more compressor losses.")
        st.caption("LIVE ENGINE · results recalculate immediately when a control changes.")
        if st.button("RESET DEFAULTS",key="fp_reset",width="stretch"):
            for k,v in {"fp_mdot":4.5,"fp_rp":10.,"fp_T3":1300.,"fp_nc":1.45,"fp_alt":0.}.items(): st.session_state[k]=v
            st.rerun()
    cycle=engine_cycle(mdot,rp,T3,nc,alt); s=cycle["states"]
    with b:
        st.markdown('<div class="eyebrow">ENGINE CYCLE / LIVE STATE MONITOR</div>',unsafe_allow_html=True)
        st.plotly_chart(cycle_schematic(cycle),width="stretch",key="fp_schematic")
        p1,p2=st.columns(2)
        p1.plotly_chart(ts_chart(cycle),width="stretch",key="fp_ts")
        p2.plotly_chart(power_chart(cycle),width="stretch",key="fp_power")
    st.markdown("### CYCLE PERFORMANCE")
    cols=st.columns(5)
    cols[0].metric("NET SHAFT POWER",f"{cycle['W_net_kW']:.1f} kW")
    cols[1].metric("THERMAL EFFICIENCY",f"{cycle['eta_th']:.1%}")
    cols[2].metric("BACK-WORK RATIO",f"{cycle['back_work_ratio']:.3f}")
    cols[3].metric("FUEL FLOW / BSFC",f"{cycle['mdot_fuel_kg_s']:.4f} kg/s",f"{cycle['BSFC_kg_kWh']:.3f} kg/(kW·hr)")
    resid=max(abs(v) for v in cycle["energy_residuals_kW"].values())
    cols[4].metric("ENERGY RESIDUAL",f"{resid:.2e} kW", "PASS" if resid<1e-8 else "CHECK")
    warnings=[k.replace("_"," ").upper() for k,v in cycle["validity"]["warnings"].items() if v]
    if warnings: st.error("ENGINE WARNING  ·  "+"  |  ".join(warnings))
    elif T3>1400: st.error("TURBINE INLET TEMPERATURE ABOVE MATERIAL LIMIT")
    else: st.success("CYCLE VALID  ·  AIR MASS FLOW CONSERVED THROUGH ALL DEVICES")
    st.caption(f"Density-corrected inlet flow: {cycle['mdot_air_actual_kg_s']:.2f} kg/s ({cycle['density_ratio']:.1%} of sea-level rating).")
    st.caption(f"State 1: {s['T1_K']:.1f} K, {s['P1_kPa']:.2f} kPa  ·  State 2: {s['T2_K']:.1f} K, {s['P2_kPa']:.2f} kPa  ·  State 3: {s['T3_K']:.1f} K  ·  State 4: {s['T4_K']:.1f} K, ambient pressure")


def airport_map(route: dict | None, height: int=500, marker_index: int | None=None) -> go.Figure:
    fig=go.Figure()
    # Bundled coarse West Coast coastline and island outline; offline fallback.
    coast=[(-125,49),(-124.7,48),(-124.4,46),(-124.1,44),(-124.2,42),(-123.8,40),(-124.2,38),(-123.4,36),(-122.7,34.8),(-120.8,34.4),(-119.5,34.1),(-118.5,33.8),(-117.3,32.5),(-117.1,31.5)]
    fig.add_trace(go.Scatter(x=[p[0] for p in coast],y=[p[1] for p in coast],mode="lines",line=dict(color="#536f7e",width=3),name="Approx. coastline",hoverinfo="skip"))
    # A simple mainland silhouette adds context without online map tiles.
    inland=[(-125,49),(-123,49),(-122,48),(-123,46),(-122.5,44),(-123,42),(-122,40),(-122,38),(-121,36),(-120,34),(-117,32),(-114,32),(-109,31),(-105,31),(-104,40),(-110,49),(-125,49)]
    fig.add_trace(go.Scatter(x=[p[0] for p in inland],y=[p[1] for p in inland],fill="toself",fillcolor="rgba(40,75,89,.22)",line=dict(color="#2b4554",width=1),name="Land",hoverinfo="skip"))
    for code,(lat,lon,name) in AIRPORTS.items():
        fig.add_trace(go.Scatter(x=[lon],y=[lat],mode="markers+text",text=[code],textposition="top center",marker=dict(size=8,color=CYAN),textfont=dict(size=10,color=FG),name=code,showlegend=False,hovertemplate=f"{code} · {name}<extra></extra>"))
    if route:
        fig.add_trace(go.Scatter(x=route["track_longitude_deg"],y=route["track_latitude_deg"],mode="lines",line=dict(color="#38e1c1",width=3,dash="solid"),name="Great-circle route"))
        if marker_index is not None:
            i=min(max(marker_index,0),len(route["track_latitude_deg"])-1)
            before=max(0,i-1); after=min(len(route["track_latitude_deg"])-1,i+1)
            lat1,lat2=map(math.radians,(route["track_latitude_deg"][before],route["track_latitude_deg"][after]))
            dlon=math.radians(route["track_longitude_deg"][after]-route["track_longitude_deg"][before])
            heading=math.degrees(math.atan2(math.sin(dlon)*math.cos(lat2),
                math.cos(lat1)*math.sin(lat2)-math.sin(lat1)*math.cos(lat2)*math.cos(dlon)))
            fig.add_trace(go.Scatter(x=[route["track_longitude_deg"][i]],y=[route["track_latitude_deg"][i]],mode="markers",
                marker=dict(size=18,color=AMBER,symbol="triangle-up",angle=heading,angleref="up",line=dict(color="#fff",width=1)),name="Aircraft"))
        lons=route["track_longitude_deg"]; lats=route["track_latitude_deg"]
        lon_span=max(lons)-min(lons); lat_span=max(lats)-min(lats)
        lon_pad=max(.35,lon_span*.18); lat_pad=max(.25,lat_span*.22)
        x_range=[min(lons)-lon_pad,max(lons)+lon_pad]
        y_range=[max(10.,min(lats)-lat_pad),min(55.,max(lats)+lat_pad)]
    else:
        x_range,y_range=[-165,-102],[15,52]
    fig.update_layout(title="WEST COAST / PACIFIC ROUTE MAP",xaxis_title="Longitude (deg)",yaxis_title="Latitude (deg)",
        yaxis=dict(scaleanchor="x",scaleratio=1,range=y_range),xaxis=dict(range=x_range))
    return chart_style(fig,height)


def engine_controls(prefix: str, defaults: dict, include_alt: bool=False) -> dict:
    out={}
    out["mdot_air"]=st.slider("Sea-level-rated airflow per engine (kg/s)",.5,20.,float(defaults["mdot_air"]),.05,key=f"{prefix}_mdot")
    out["rp"]=st.slider("Compressor pressure ratio",1.,25.,float(defaults["rp"]),.1,key=f"{prefix}_rp")
    out["T3"]=st.slider("Turbine inlet temperature T3 (K)",800.,1600.,float(defaults["T3"]),5.,key=f"{prefix}_T3")
    out["n_c"]=st.slider("Compressor exponent n_c",1.4,1.65,float(defaults["n_c"]),.005,key=f"{prefix}_nc")
    return out


def custom_point(label: str, default_lat: float, default_lon: float, key: str) -> dict:
    c1,c2=st.columns(2)
    lat=c1.number_input(f"{label} latitude (°)",-90.,90.,float(default_lat),.01,key=key+"_lat")
    lon=c2.number_input(f"{label} longitude (°)",-180.,180.,float(default_lon),.01,key=key+"_lon")
    return dict(latitude_deg=lat,longitude_deg=lon,name="Custom coordinates")


def render_missions() -> None:
    header("MISSION MODE","BRIEFING / ENGINEERING CHALLENGES")
    if not st.session_state.cycle_tutorial_complete: st.info("Complete the cycle-order tutorial before Mission 1."); render_cycle_order_game("mission"); return
    progress=set(st.session_state.completed_missions); all_missions=missions()
    for m in all_missions:
        unlocked=(m["id"]==1 or m["id"]-1 in progress)
        with st.container(border=True):
            a,b=st.columns([4,1])
            with a:
                st.markdown(f"### {m['id']:02d} · {m['title']}  {'🟢 COMPLETE' if m['id'] in progress else ''}")
                st.write(m["story_blurb"])
                st.caption(f"ROUTE {m['origin']} → {m['destination']}  ·  {m['plane_size'].upper()} CLASS  ·  FUEL {m['start_fuel_kg']:,.0f} kg  ·  CRUISE {m['cruise_altitude_m']:,.0f} m")
            with b:
                if st.button("BRIEFING →" if unlocked else "LOCKED",key=f"mission_{m['id']}",disabled=not unlocked,width="stretch"):
                    st.session_state.selected_mission=m["id"]; st.session_state.screen="briefing"; st.rerun()
    st.caption("Missions unlock in order when the previous mission target passes. Free-Play has no mission locks.")


def render_briefing() -> None:
    m=next((x for x in missions() if x["id"]==st.session_state.selected_mission),missions()[0])
    header(m["title"],f"MISSION {m['id']:02d} · BRIEFING")
    st.markdown(f"### {m['origin']} → {m['destination']}\n{m['story_blurb']}")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("AIRCRAFT CLASS",m["plane_size"].upper()); c2.metric("START FUEL",f"{m['start_fuel_kg']:,} kg")
    c3.metric("CRUISE ALTITUDE",f"{m['cruise_altitude_m']:,} m"); c4.metric("ROUTE RANGE LIMIT",f"{m['range_allowance_km']:,} km")
    st.markdown("#### MISSION TARGET")
    for k,v in m["constraints"].items():
        if k in ("require_arrival","require_power_met") and v: st.write("✓ Reach the destination" if k=="require_arrival" else "✓ Meet required power in every phase")
        elif k=="minimum_reserve_fraction": st.write(f"✓ Arrive with at least {v:.0%} fuel reserve")
        elif k=="maximum_T3_K": st.write(f"✓ Keep T3 at or below {v:.0f} K")
        elif k=="minimum_cruise_altitude_m" and v: st.write(f"✓ Reach at least {v:.0f} m cruise altitude")
        elif k=="target_BSFC_kg_kWh" and math.isfinite(v): st.write(f"✓ Average BSFC below {v:.3f} kg/(kW·hr)")
    for hint in m.get("hints",[]): st.info("THERMODYNAMICS HINT  ·  "+hint)
    c1,c2=st.columns(2)
    if c1.button("CONFIGURE ENGINE + ROUTE",key="brief_config",width="stretch"):
        st.session_state.screen="planner"; st.rerun()
    if c2.button("BACK TO MISSION LIST",key="brief_back",width="stretch"): st.session_state.screen="missions"; st.rerun()


def render_planner() -> None:
    m=next((x for x in missions() if x["id"]==st.session_state.selected_mission),None) if st.session_state.get("selected_mission") else None
    header("FLIGHT PLANNER","MISSION MODE · SETUP" if m else "ROUTE PLANNING · FREE-PLAY")
    left,right=st.columns([.92,1.5],gap="large")
    with left:
        card_title("ROUTE & ENGINE SETUP","CONFIGURATION")
        if m:
            origin,destination=m["origin"],m["destination"]
            size=m["plane_size"]
            st.info(f"MISSION ROUTE LOCKED  ·  {origin} → {destination}  ·  {size.upper()}")
        else:
            o1,o2=st.columns(2)
            origin=o1.selectbox("ORIGIN",AIRPORT_CODES+ ["Custom coordinates"],index=AIRPORT_CODES.index("LAX"),key="plan_origin")
            destination=o2.selectbox("DESTINATION",AIRPORT_CODES+["Custom coordinates"],index=AIRPORT_CODES.index("SFO"),key="plan_destination")
            if origin==destination and origin!="Custom coordinates": st.warning("Select different airports.")
            if origin=="Custom coordinates": origin=custom_point("Origin",34.,-118.,"origin_custom")
            if destination=="Custom coordinates": destination=custom_point("Destination",37.,-122.,"dest_custom")
            size=st.selectbox("PLANE SIZE",["small","regional"],index=1,key="plan_size")
        aircraft=aircraft_params(size)
        altitude_default=m["cruise_altitude_m"] if m else aircraft["cruise_altitude_m"]
        cruise_alt=st.slider("Cruise altitude (m)",0.,12000.,float(altitude_default),100.,key=f"plan_alt_{m['id'] if m else 'free'}")
        aircraft["cruise_altitude_m"]=cruise_alt
        if m: aircraft["range_km"]=m["range_allowance_km"]
        fuel_default=m["start_fuel_kg"] if m else min(1500,aircraft["max_fuel_mass_kg"])
        fuel_key=f"plan_fuel_{m['id'] if m else 'free'}"
        if fuel_key in st.session_state and st.session_state[fuel_key] > aircraft["max_fuel_mass_kg"]:
            st.session_state[fuel_key]=aircraft["max_fuel_mass_kg"]
        fuel=st.number_input("FUEL LOADED (kg)",0.,float(aircraft["max_fuel_mass_kg"]),
                             float(min(fuel_default,aircraft["max_fuel_mass_kg"])),step=25.,key=fuel_key)
        engine_defaults=m["recommended_engine"] if m else DEFAULT_ENGINE
        st.markdown("#### ENGINE DESIGN  |  LIVE MODEL INPUTS")
        engine=engine_controls("plan_engine_"+(str(m['id']) if m else "free"),engine_defaults)
        st.caption("Polytropic compressor quality: 1.40 = isentropic; higher values mean more losses.")
        if m:
            for hint in m["hints"]: st.info("HINT  ·  "+hint)
    try:
        route=route_planner(origin,destination,aircraft)
        assessment=flight_assessment(route,aircraft,engine,fuel,dt_s=30.)
    except Exception as exc:
        st.error(f"Route/engine input error: {exc}"); return
    with right:
        st.plotly_chart(airport_map(route,480),width="stretch",key="planner_map")
        distance=route["distance_km"]
        c=st.columns(4)
        c[0].metric("DISTANCE",f"{distance:.1f} km",f"{distance/1.852:.1f} nmi")
        c[1].metric("EST. FLIGHT TIME",f"{route['flight_time_s']/3600:.2f} hr")
        c[2].metric("CRUISE ALTITUDE",f"{cruise_alt:,.0f} m",f"{cruise_alt*3.28084:,.0f} ft")
        c[3].metric("EST. FUEL NEED",f"{assessment['estimated_fuel_need_kg']:.1f} kg")
        phase_df=pd.DataFrame([dict(Phase=p["name"].title(),Distance_km=p["distance_km"],Time_min=p["duration_s"]/60,Altitude_start_m=p["altitude_start_m"],Altitude_end_m=p["altitude_end_m"]) for p in route["phases"]])
        st.dataframe(phase_df,width="stretch",hide_index=True)
        req=assessment["required_power"]
        st.caption(f"TAKEOFF-WEIGHT POWER  ·  Climb {req['climb_propulsive_kW']/1000:.2f} MW propulsive  /  Cruise {req['cruise_propulsive_kW']/1000:.2f} MW propulsive  ·  Engine makes {assessment['available_propulsive_kW']/1000:.2f} MW at sea level")
        status=assessment["status"]
        st.markdown(f'<div class="{ {"green":"good-box","yellow":"warning-box","red":"bad-box"}[status]}"><b>FEASIBILITY · {status.upper()}</b><br>{assessment["message"]}</div>',unsafe_allow_html=True)
    route_ok=route["feasible"] and not route["same_airport"] and fuel>0
    if route["same_airport"]: st.error("Origin and destination are the same airport; choose a different destination.")
    elif fuel<=0: st.error("Load fuel before flying; the aircraft cannot take off with 0 kg of fuel.")
    elif not route_ok: st.error("Route fails the selected aircraft range or climb/descent geometry check.")
    col1,col2=st.columns([1,4])
    if col1.button("✈  FLY!",key="fly_button",width="stretch",disabled=not route_ok):
        result=simulate_flight(route,aircraft,engine,30.,fuel)
        st.session_state.route=route; st.session_state.aircraft=aircraft; st.session_state.flight_result=result
        st.session_state.flight_segments=[result]; st.session_state.flight_saved_design=engine.copy()
        st.session_state.flight_cursor=0; st.session_state.flight_playback_time_s=0.; st.session_state.flight_last_wall_s=monotonic()
        st.session_state.flight_running=True; st.session_state.flight_feedback=None
        st.session_state.screen="flight"; st.rerun()
    if col2.button("BACK TO BRIEFING" if m else "BACK TO MAIN MENU",key="planner_back"):
        st.session_state.screen="briefing" if m else "menu"; st.rerun()


def combine_histories(first: dict, second: dict) -> dict:
    h1,h2=first["history"],second["history"]
    merged={k:list(v) for k,v in h1.items()}
    for k,v in h2.items(): merged[k].extend(v[1:])
    return merged


def apply_new_engine(engine: dict) -> None:
    result=st.session_state.flight_result; h=result["history"]
    i=min(max(int(st.session_state.flight_cursor),0),len(h["time_s"])-1)
    if i>=len(h["time_s"])-1: return
    state={"time_s":h["time_s"][i],"distance_km":h["distance_km"][i],"altitude_m":h["altitude_m"][i],
           "fuel_remaining_kg":h["fuel_remaining_kg"][i],"fuel_initial_kg":result["fuel_load_kg"],
           "power_shortfall":any(h["power_shortfall"][:i+1]),
           "temperature_limit_exceeded":result["temperature_limit_exceeded"],"engine_warning":any(h["engine_warning"][:i+1])}
    seg=simulate_flight(st.session_state.route,st.session_state.aircraft,engine,30.,state["fuel_remaining_kg"],start_state=state)
    prefix={k:v[:i+1] for k,v in h.items()}
    merged={k:list(v) for k,v in prefix.items()}
    for k,v in seg["history"].items(): merged[k].extend(v[1:])
    result.update(history=merged,fuel_remaining_kg=seg["fuel_remaining_kg"],flight_time_s=seg["flight_time_s"],
                  arrived=seg["arrived"],route_feasible=seg["route_feasible"],fuel_exhausted=seg["fuel_exhausted"],
                  power_shortfall=any(merged["power_shortfall"]),temperature_limit_exceeded=any(merged["T3_K"][j]>1400 for j in range(len(merged["T3_K"]))),
                  engine_warning=any(merged["engine_warning"]),total_fuel_burned_kg=result["fuel_load_kg"]-seg["fuel_remaining_kg"],
                  average_BSFC_kg_kWh=(result["fuel_load_kg"]-seg["fuel_remaining_kg"])/max(sum(merged["W_net_kW"][j]*(merged["time_s"][j]-merged["time_s"][j-1])/3600 for j in range(1,len(merged["time_s"]))),1e-12),
                  current_state=seg["current_state"])
    result["mission_success"]=result["arrived"] and result["route_feasible"] and result["fuel_remaining_kg"]>=st.session_state.aircraft["reserve_fraction"]*st.session_state.aircraft["max_fuel_mass_kg"] and not result["power_shortfall"] and not result["temperature_limit_exceeded"] and not result["engine_warning"]
    st.session_state.flight_playback_time_s=merged["time_s"][-1]
    st.session_state.flight_last_wall_s=monotonic()
    st.session_state.flight_result=result; st.session_state.flight_segments.append(seg); st.session_state.flight_saved_design=engine.copy()


def set_flight_timeline() -> None:
    """Keep the real-time playback clock synchronized with a manual timeline seek."""
    result=st.session_state.get("flight_result")
    if result:
        index=int(st.session_state.get("flight_timeline",0))
        st.session_state.flight_cursor=index
        st.session_state.flight_playback_time_s=result["history"]["time_s"][index]
        st.session_state.flight_last_wall_s=monotonic()


def flight_fragment_content() -> None:
    result=st.session_state.flight_result; route=st.session_state.route; aircraft=st.session_state.aircraft
    if not result: st.info("No active flight."); return
    h=result["history"]; n=len(h["time_s"])
    speed=st.select_slider("TIME SCALE",options=[1,10,60,300],value=st.session_state.flight_speed,format_func=lambda x:f"{x}× real-time",key="flight_speed_widget")
    st.session_state.flight_speed=speed
    b1,b2,b3,b4=st.columns([1,1,1,2])
    if b1.button("⏸ PAUSE" if st.session_state.flight_running else "▶ RESUME",key="flight_pause_resume",width="stretch"): st.session_state.flight_running=not st.session_state.flight_running
    if b2.button("↺ RESET",key="flight_reset",width="stretch"):
        st.session_state.flight_cursor=0; st.session_state.flight_playback_time_s=0.
        st.session_state.flight_last_wall_s=monotonic(); st.session_state.flight_running=False
    if b3.button("END / RESULTS",key="flight_end",width="stretch"):
        st.session_state.flight_cursor=n-1; st.session_state.flight_playback_time_s=h["time_s"][-1]
        st.session_state.flight_running=False; st.session_state.screen="feedback"; st.rerun()
    now=monotonic(); previous=st.session_state.get("flight_last_wall_s")
    elapsed_real_s=0. if previous is None else max(0.,now-previous)
    st.session_state.flight_last_wall_s=now
    if st.session_state.flight_running:
        playback=min(st.session_state.get("flight_playback_time_s",h["time_s"][0])+elapsed_real_s*speed,h["time_s"][-1])
        st.session_state.flight_playback_time_s=playback
        st.session_state.flight_cursor=max(0,min(bisect_left(h["time_s"],playback+1e-9)-1,n-1))
        if playback>=h["time_s"][-1]: st.session_state.flight_running=False
    cursor=min(int(st.session_state.flight_cursor),n-1)
    if not st.session_state.flight_running:
        st.session_state.flight_playback_time_s=h["time_s"][cursor]
    playback=st.session_state.flight_playback_time_s
    b4.caption(f"Simulation time {playback/60:.1f} min / {h['time_s'][-1]/60:.1f} min  ·  {speed}× real-time")
    progress=playback/max(h["time_s"][-1],1e-12)
    track_i=round(progress*(len(route["track_latitude_deg"])-1))
    map_col,dash_col=st.columns([1.2,1])
    with map_col: st.plotly_chart(airport_map(route,410,track_i),width="stretch",key="flight_map_live")
    with dash_col:
        phase=str(h["phase"][cursor]).upper()
        st.markdown(f'<span class="status-chip">{phase}</span>',unsafe_allow_html=True)
        t,p=atmosphere(h["altitude_m"][cursor])
        c=st.columns(2); c[0].metric("ALTITUDE",f"{h['altitude_m'][cursor]:,.0f} m"); c[1].metric("DISTANCE FLOWN",f"{h['distance_km'][cursor]:.1f} km")
        c=st.columns(2); c[0].metric("FUEL REMAINING",f"{h['fuel_remaining_kg'][cursor]:.1f} kg"); c[1].metric("AIRCRAFT WEIGHT",f"{h['weight_kg'][cursor]:,.0f} kg")
        c=st.columns(2); c[0].metric("AMBIENT TEMPERATURE",f"{t:.1f} K"); c[1].metric("AMBIENT PRESSURE",f"{p:.2f} kPa")
        st.progress(max(0,min(h["fuel_remaining_kg"][cursor]/max(aircraft["max_fuel_mass_kg"],1),1)),text="FUEL ON BOARD")
        st.markdown("#### LIVE ENGINE PANEL")
        current_engine=st.session_state.flight_saved_design or result["engine_design"]
        cyc=engine_cycle(max(h["mdot_air_sea_level_per_engine_kg_s"][cursor],.001),current_engine["rp"],current_engine["T3"],current_engine["n_c"],h["altitude_m"][cursor])
        st.plotly_chart(cycle_schematic(cyc,"LIVE ENGINE · AMBIENT STATE"),width="stretch",key="flight_schematic")
    # Four live histories: available/required propeller power, fuel, T3, altitude.
    times=[x/60 for x in h["time_s"][:cursor+1]]
    fig=make_subplots(rows=2,cols=2,subplot_titles=("AVAILABLE VS REQUIRED PROPULSIVE POWER","FUEL REMAINING","T3 / MATERIAL LIMIT","ALTITUDE"))
    fig.add_trace(go.Scatter(x=times,y=h["W_available_prop_kW"][:cursor+1],name="Available propulsive",line=dict(color=CYAN)),row=1,col=1)
    fig.add_trace(go.Scatter(x=times,y=h["W_required_prop_kW"][:cursor+1],name="Required propulsive",line=dict(color=AMBER)),row=1,col=1)
    for i in range(1,cursor+1):
        if h["power_shortfall"][i]: fig.add_vrect(x0=h["time_s"][i-1]/60,x1=h["time_s"][i]/60,fillcolor=RED,opacity=.15,line_width=0,row=1,col=1)
    fig.add_trace(go.Scatter(x=times,y=h["fuel_remaining_kg"][:cursor+1],name="Fuel (kg)",line=dict(color=GREEN)),row=1,col=2)
    fig.add_trace(go.Scatter(x=times,y=h["T3_K"][:cursor+1],name="T3 (K)",line=dict(color="#ff9f43")),row=2,col=1)
    fig.add_hline(y=1400,line_dash="dash",line_color=RED,annotation_text="1,400 K limit",row=2,col=1)
    fig.add_trace(go.Scatter(x=times,y=h["altitude_m"][:cursor+1],name="Altitude (m)",line=dict(color="#bd8cff")),row=2,col=2)
    fig.update_xaxes(title_text="Time (min)"); fig.update_yaxes(title_text="Power (kW)",row=1,col=1); fig.update_yaxes(title_text="Fuel (kg)",row=1,col=2); fig.update_yaxes(title_text="T3 (K)",row=2,col=1); fig.update_yaxes(title_text="Altitude (m)",row=2,col=2)
    st.plotly_chart(chart_style(fig,550),width="stretch",key="flight_live_plots")
    warnings=[]
    if h["power_shortfall"][cursor]: warnings.append("Power shortfall in this phase.")
    if h["T3_K"][cursor]>1400: warnings.append("T3 exceeds the 1,400 K material limit.")
    if h["fuel_remaining_kg"][cursor]<.1*aircraft["max_fuel_mass_kg"]: warnings.append("Fuel reserve is below 10% of capacity.")
    if h["fuel_remaining_kg"][cursor] <= 1e-10: warnings.append("Fuel exhausted.")
    for warn in warnings: st.error("FLIGHT WARNING  ·  "+warn)
    if not st.session_state.flight_running and cursor<n-1:
        st.slider("FLIGHT TIMELINE",0,n-1,cursor,1,key="flight_timeline",on_change=set_flight_timeline)
    if cursor>=n-1:
        st.success("DESTINATION REACHED · Flight history complete.")
        if st.button("OPEN PERFORMANCE FEEDBACK",key="flight_to_feedback"): st.session_state.flight_running=False; st.session_state.screen="feedback"; st.rerun()


def render_flight() -> None:
    m=next((x for x in missions() if x["id"]==st.session_state.selected_mission),None) if st.session_state.get("selected_mission") else None
    header("FLIGHT SCREEN",f"{st.session_state.route['origin']['code']} → {st.session_state.route['destination']['code']} · {m['title'] if m else 'LIVE FLIGHT'}")
    if st.session_state.flight_result is None: st.warning("No flight loaded. Return to the planner."); return
    if hasattr(st,"fragment"):
        @st.fragment(run_every=.5)
        def progress_panel(): flight_fragment_content()
        progress_panel()
    else:
        flight_fragment_content()
    st.markdown('<div class="rule"></div>',unsafe_allow_html=True)
    st.markdown("#### APPLY A NEW ENGINE DESIGN FROM THE CURRENT FLIGHT STATE")
    with st.container(border=True):
        base=st.session_state.flight_saved_design or st.session_state.flight_result["engine_design"]
        new=engine_controls("inflight",base)
        if st.button("APPLY FROM NOW ON",key="apply_design"):
            apply_new_engine(new); st.success("New engine settings applied from the selected time and state."); st.rerun()


def render_feedback() -> None:
    m=next((x for x in missions() if x["id"]==st.session_state.selected_mission),None) if st.session_state.get("selected_mission") else None
    header("PERFORMANCE FEEDBACK","ENGINEERING DEBRIEF")
    flight=st.session_state.flight_result
    if not flight: st.info("Complete a flight first."); return
    feedback=score_flight(flight,m,st.session_state.aircraft)
    st.session_state.flight_feedback=feedback
    a,b=st.columns([.8,2.2])
    with a:
        st.markdown(f'<div style="border:2px solid {CYAN};border-radius:14px;padding:2rem;text-align:center;background:linear-gradient(145deg,#18364a,#101925)"><div class="eyebrow">OVERALL GRADE</div><div style="font-size:6rem;font-weight:700;color:{GREEN if feedback["grade"] in "AB" else AMBER if feedback["grade"]=="C" else RED}">{feedback["grade"]}</div><div class="status-chip">{"TARGET PASS" if feedback["pass_"] else "TARGET NOT MET"}</div></div>',unsafe_allow_html=True)
        st.metric("FUEL BURNED",f"{feedback['fuel_burned_kg']:.1f} kg")
        st.metric("FUEL PER DISTANCE",f"{feedback['fuel_per_km_kg_km']:.3f} kg/km")
        st.metric("BSFC",f"{feedback['average_BSFC_kg_kWh']:.3f} kg/(kW·hr)")
    with b:
        st.markdown("### ENGINEERING METRICS")
        metric_rows=[("Target achieved", "PASS" if feedback["pass_"] else "FAIL"),
                     ("Arrival / route / power",f"Arrived {feedback['arrived']} · route {feedback['route_feasible']} · power met {feedback['power_met']}"),
                     ("Fuel vs best feasible route design",f"{feedback['fuel_burned_kg']:.1f} / {feedback['best_possible_fuel_kg']:.1f} kg · {feedback['fuel_ratio_to_best']:.3f}×"),
                     ("BSFC reference range",f"{feedback['average_BSFC_kg_kWh']:.3f} vs {feedback['reference_BSFC_range'][0]:.3f}–{feedback['reference_BSFC_range'][1]:.3f} kg/(kW·hr)"),
                     ("Time-averaged thermal efficiency",f"{feedback['thermal_efficiency_time_average']:.1%}"),
                     ("Cruise excess / unused output",f"{feedback['average_cruise_excess_power_kW']:.1f} kW · {feedback['average_cruise_excess_fraction']:.1%}"),
                     ("Maximum turbine inlet temperature",f"{feedback['maximum_T3_K']:.1f} K (limit 1,400 K)"),
                     ("Energy balance residual",f"{feedback['maximum_energy_residual_kW']:.3e} kW"),
                     ("Fuel reserve",f"{flight['fuel_remaining_kg']:.1f} kg · {'PASS' if feedback['reserve_ok'] else 'FAIL'}"),
                     ("Numerical / warning status",f"valid {feedback['numerical_valid']} · engine warning {feedback['engine_warning']}")]
        st.dataframe(pd.DataFrame(metric_rows,columns=["Engineering metric","Result"]),width="stretch",hide_index=True)
        st.markdown("### ENGINEERING DEBRIEF")
        ratio=feedback["fuel_ratio_to_best"]
        st.write(f"{m['title'] if m else 'Free-Play flight'}: {'target achieved' if feedback['pass_'] else 'target not achieved'}. Fuel use was {feedback['fuel_burned_kg']:.1f} kg versus a best feasible route reference of {feedback['best_possible_fuel_kg']:.1f} kg ({ratio:.2f}×); average thermal efficiency was {feedback['thermal_efficiency_time_average']:.1%}. Cruise excess output averaged {feedback['average_cruise_excess_fraction']:.1%} above demand, and peak T3 was {feedback['maximum_T3_K']:.1f} K. The constant-cp ideal-gas cycle is optimistic relative to real turboprop references.")
    if m and feedback["pass_"] and m["id"] not in st.session_state.completed_missions:
        st.session_state.completed_missions.append(m["id"]); st.success(f"MISSION {m['id']} COMPLETE · Next mission unlocked.")
    x,y=st.columns(2)
    if x.button("FLY AGAIN / RESET",key="again"): st.session_state.screen="planner"; st.rerun()
    if y.button("RETURN TO MENU",key="feedback_home"): st.session_state.screen="menu"; st.session_state.selected_mission=None; st.rerun()


def case_controls(label: str, defaults: dict, suffix: str) -> tuple[dict,dict,str,str,float]:
    st.markdown(f"### CASE {label}")
    c1,c2=st.columns(2)
    origin=c1.selectbox("ORIGIN",AIRPORT_CODES,index=AIRPORT_CODES.index(defaults.get("origin","LAX")),key=f"cmp_{suffix}_origin")
    dest=c2.selectbox("DESTINATION",AIRPORT_CODES,index=AIRPORT_CODES.index(defaults.get("destination","SFO")),key=f"cmp_{suffix}_destination")
    size=st.selectbox("PLANE SIZE",["small","regional"],index=["small","regional"].index(defaults.get("plane_size","regional")),key=f"cmp_{suffix}_size")
    ac=aircraft_params(size)
    fuel_key=f"cmp_{suffix}_fuel"
    if fuel_key in st.session_state and st.session_state[fuel_key] > ac["max_fuel_mass_kg"]:
        st.session_state[fuel_key]=ac["max_fuel_mass_kg"]
    fuel=st.number_input("Fuel loaded (kg)",0.,float(ac["max_fuel_mass_kg"]),
                         float(min(defaults.get("fuel",1500),ac["max_fuel_mass_kg"])),step=25.,key=fuel_key)
    e=defaults.get("engine",DEFAULT_ENGINE)
    design=engine_controls(f"cmp_{suffix}",e)
    return ac,design,origin,dest,fuel


def flight_time_average(flight: dict, key: str) -> float:
    """Trapezoidal time average of a sampled flight-history quantity."""
    history=flight["history"]; times=history["time_s"]; values=history[key]
    duration=times[-1]-times[0] if len(times)>1 else 0.
    if duration<=0: return float(values[0]) if values else math.nan
    area=sum(.5*(values[i-1]+values[i])*(times[i]-times[i-1]) for i in range(1,len(times)))
    return area/duration


def comparison_figure(a: dict,b: dict,title: str,field_a: str,field_b: str,ytitle: str,colors=(CYAN,AMBER)) -> go.Figure:
    fig=go.Figure()
    for flight,name,color,field in [(a,"Case A",colors[0],field_a),(b,"Case B",colors[1],field_b)]:
        h=flight["history"]; fig.add_trace(go.Scatter(x=h["distance_km"],y=h[field],mode="lines",name=name,line=dict(color=color,width=2)))
    fig.update_layout(title=title,xaxis_title="Distance (km)",yaxis_title=ytitle)
    return chart_style(fig,290)


def render_comparison() -> None:
    header("COMPARISON MODE","SIDE-BY-SIDE ENGINEERING STUDY")
    if "cmp_defaults" not in st.session_state:
        st.session_state.cmp_defaults={"A":{"origin":"LAX","destination":"SFO","plane_size":"regional","fuel":1500.,"engine":dict(mdot_air=4.5,rp=10.,T3=1350.,n_c=1.45)},
                                       "B":{"origin":"LAX","destination":"SFO","plane_size":"regional","fuel":1500.,"engine":dict(mdot_air=5.,rp=12.,T3=1380.,n_c=1.42)}}
    def copy_a_to_b():
        for suffix in ["origin","destination","size","fuel","mdot","rp","T3","nc"]:
            akey=f"cmp_A_{suffix}"
            if akey in st.session_state: st.session_state[f"cmp_B_{suffix}"]=st.session_state[akey]
    col_a,col_b=st.columns(2,gap="large")
    with col_a,st.container(border=True): acA,eA,oA,dA,fA=case_controls("A",st.session_state.cmp_defaults["A"],"A")
    with col_b,st.container(border=True): acB,eB,oB,dB,fB=case_controls("B",st.session_state.cmp_defaults["B"],"B")
    c1,c2,c3=st.columns([1,1,4])
    c1.button("COPY A TO B",key="cmp_copy",on_click=copy_a_to_b,width="stretch")
    same_airport_a=oA==dA; same_airport_b=oB==dB
    no_fuel=fA<=0 or fB<=0
    run=c2.button("RUN COMPARISON",key="cmp_run",width="stretch",disabled=same_airport_a or same_airport_b or no_fuel)
    if same_airport_a or same_airport_b: st.error("Each comparison case must have different origin and destination airports.")
    elif no_fuel: st.error("Each comparison case needs more than 0 kg of fuel.")
    if run:
        rA=route_planner(oA,dA,acA); rB=route_planner(oB,dB,acB)
        if rA["same_airport"] or rB["same_airport"]:
            st.error("A same-airport comparison cannot be run."); return
        fAres=simulate_flight(rA,acA,eA,30.,fA); fBres=simulate_flight(rB,acB,eB,30.,fB)
        st.session_state.cmp_results=(rA,acA,eA,fAres,rB,acB,eB,fBres)
    if "cmp_results" not in st.session_state: st.info("Configure both cases, then run the flight comparison."); return
    rA,acA,eA,fAres,rB,acB,eB,fBres=st.session_state.cmp_results
    st.markdown("### OVERLAID FLIGHT HISTORIES")
    p1,p2=st.columns(2)
    # Power chart includes both available and required for each design.
    fig=go.Figure()
    for f,name,color in [(fAres,"A",CYAN),(fBres,"B",AMBER)]:
        h=f["history"]; fig.add_trace(go.Scatter(x=h["distance_km"],y=h["W_available_prop_kW"],name=f"{name} available",line=dict(color=color)))
        fig.add_trace(go.Scatter(x=h["distance_km"],y=h["W_required_prop_kW"],name=f"{name} required",line=dict(color=color,dash="dash")))
    fig.update_layout(title="AVAILABLE VS REQUIRED PROPULSIVE POWER",xaxis_title="Distance (km)",yaxis_title="Power (kW)")
    p1.plotly_chart(chart_style(fig,290),width="stretch",key="cmp_power")
    tempfig=go.Figure()
    for f,name,color in [(fAres,"Case A",CYAN),(fBres,"Case B",AMBER)]:
        h=f["history"]
        tempfig.add_trace(go.Scatter(x=h["distance_km"],y=h["T3_K"],name=f"{name} T3",line=dict(color=color)))
        tempfig.add_trace(go.Scatter(x=h["distance_km"],y=h["T4_K"],name=f"{name} T4",line=dict(color=color,dash="dash")))
    tempfig.add_hline(y=1400,line_dash="dot",line_color=RED,annotation_text="T3 limit")
    tempfig.update_layout(title="T3 / T4 TEMPERATURE",xaxis_title="Distance (km)",yaxis_title="Temperature (K)")
    p2.plotly_chart(chart_style(tempfig,290),width="stretch",key="cmp_t3")
    charts=st.columns(3)
    charts[0].plotly_chart(comparison_figure(fAres,fBres,"FUEL REMAINING","fuel_remaining_kg","fuel_remaining_kg","Fuel (kg)"),width="stretch",key="cmp_fuel")
    charts[1].plotly_chart(comparison_figure(fAres,fBres,"ALTITUDE","altitude_m","altitude_m","Altitude (m)"),width="stretch",key="cmp_alt")
    charts[2].plotly_chart(comparison_figure(fAres,fBres,"AIRFLOW","mdot_air_per_engine_kg_s","mdot_air_per_engine_kg_s","Airflow (kg/s)"),width="stretch",key="cmp_flow")
    scoreA=score_flight(fAres,{},acA); scoreB=score_flight(fBres,{},acB)
    metric_names=["Compressor work","Turbine work","Net power","Heat input","Fuel flow","Thermal efficiency","Total fuel","Flight time","Mission success"]
    def metric_value(f,sc,name):
        if name=="Compressor work": return flight_time_average(f,"W_c_kW")
        if name=="Turbine work": return flight_time_average(f,"W_t_kW")
        if name=="Net power": return flight_time_average(f,"W_net_kW")
        if name=="Heat input": return flight_time_average(f,"Qdot_in_kW")
        if name=="Fuel flow": return flight_time_average(f,"mdot_fuel_kg_s")
        if name=="Thermal efficiency": return sc["thermal_efficiency_time_average"]
        if name=="Total fuel": return f["total_fuel_burned_kg"]
        if name=="Flight time": return f["flight_time_s"]/3600
        return float(f["mission_success"])
    rows=[]
    for name in metric_names:
        av,bv=metric_value(fAres,scoreA,name),metric_value(fBres,scoreB,name)
        diff=bv-av; pct=diff/abs(av)*100 if av else math.nan
        rows.append({"Metric":name,"Case A":av,"Case B":bv,"Absolute difference":abs(diff),"B vs A (%)":pct})
    result_table=pd.DataFrame(rows)
    st.markdown("### COMPARISON TABLE")
    st.dataframe(result_table,width="stretch",hide_index=True)
    bar=go.Figure()
    bar_metrics=["Fuel burned","Flight time","Thermal efficiency","BSFC","Peak T3"]
    vals_a=[fAres["total_fuel_burned_kg"],fAres["flight_time_s"]/3600,scoreA["thermal_efficiency_time_average"],fAres["average_BSFC_kg_kWh"],max(fAres["history"]["T3_K"])]
    vals_b=[fBres["total_fuel_burned_kg"],fBres["flight_time_s"]/3600,scoreB["thermal_efficiency_time_average"],fBres["average_BSFC_kg_kWh"],max(fBres["history"]["T3_K"])]
    changes=[(b-a)/abs(a)*100 if abs(a)>1e-12 else math.nan for a,b in zip(vals_a,vals_b)]
    bar.add_trace(go.Bar(x=bar_metrics,y=changes,name="Case B vs Case A",
        marker_color=[AMBER if math.isfinite(v) and v>0 else CYAN for v in changes],
        text=[f"{v:+.1f}%" if math.isfinite(v) else "undefined" for v in changes],textposition="outside"))
    bar.add_hline(y=0,line_color="#8ca3b1",line_dash="dash")
    bar.update_layout(title="CASE B CHANGE RELATIVE TO CASE A",yaxis_title="B vs A change (%)")
    st.plotly_chart(chart_style(bar,340),width="stretch",key="cmp_bars")
    text=[]
    if eB["rp"]!=eA["rp"]: text.append(f"Case B uses pressure ratio {eB['rp']:.1f} versus {eA['rp']:.1f}, changing average efficiency from {scoreA['thermal_efficiency_time_average']:.1%} to {scoreB['thermal_efficiency_time_average']:.1%}.")
    if eB["T3"]!=eA["T3"]: text.append(f"Case B sets T3 to {eB['T3']:.0f} K, with a recorded peak of {max(fBres['history']['T3_K']):.0f} K.")
    text.append(f"Case B burned {fBres['total_fuel_burned_kg']-fAres['total_fuel_burned_kg']:+.1f} kg relative to Case A; compare power margin and BSFC to judge whether the extra fuel supported useful demanded power.")
    st.info(" ".join(text))
    if st.button("EXPORT PNG + CSV",key="cmp_export"):
        stamp=datetime.now().strftime("%Y%m%d_%H%M%S"); csv_path=RESULTS/f"comparison_{stamp}.csv"
        result_table.to_csv(csv_path,index=False)
        png_path=RESULTS/f"comparison_{stamp}.png"
        chart_grid(png_path,"FLIGHT DESIGN COMPARISON",[
            dict(title="Available / required propulsive power",xlabel="Distance (km)",ylabel="Power (kW)",series=[
                dict(name="A available",x=fAres["history"]["distance_km"],y=fAres["history"]["W_available_prop_kW"],color=CYAN),
                dict(name="A required",x=fAres["history"]["distance_km"],y=fAres["history"]["W_required_prop_kW"],color="#79d9e5"),
                dict(name="B available",x=fBres["history"]["distance_km"],y=fBres["history"]["W_available_prop_kW"],color=AMBER),
                dict(name="B required",x=fBres["history"]["distance_km"],y=fBres["history"]["W_required_prop_kW"],color="#f5d08a")]),
            dict(title="T3 / T4",xlabel="Distance (km)",ylabel="Temperature (K)",series=[
                dict(name="A T3",x=fAres["history"]["distance_km"],y=fAres["history"]["T3_K"],color=CYAN),
                dict(name="A T4",x=fAres["history"]["distance_km"],y=fAres["history"]["T4_K"],color="#79d9e5"),
                dict(name="B T3",x=fBres["history"]["distance_km"],y=fBres["history"]["T3_K"],color=AMBER),
                dict(name="B T4",x=fBres["history"]["distance_km"],y=fBres["history"]["T4_K"],color="#f5d08a")],vlines=[]),
            dict(title="Fuel remaining",xlabel="Distance (km)",ylabel="Fuel (kg)",series=[
                dict(name="Case A",x=fAres["history"]["distance_km"],y=fAres["history"]["fuel_remaining_kg"],color=CYAN),
                dict(name="Case B",x=fBres["history"]["distance_km"],y=fBres["history"]["fuel_remaining_kg"],color=AMBER)]),
            dict(title="Altitude",xlabel="Distance (km)",ylabel="Altitude (m)",series=[
                dict(name="Case A",x=fAres["history"]["distance_km"],y=fAres["history"]["altitude_m"],color=CYAN),
                dict(name="Case B",x=fBres["history"]["distance_km"],y=fBres["history"]["altitude_m"],color=AMBER)]),
            dict(title="Case B change vs A",xlabel="Metric",ylabel="B vs A change (%)",
                 xticklabels=["Fuel","Time","Efficiency","BSFC","Peak T3"],
                 series=[dict(name="Percent change",x=list(range(1,6)),y=changes,color=AMBER)]),
        ],size=(1800,1200),columns=2)
        st.success(f"Saved table and figure to {RESULTS}")
        st.download_button("DOWNLOAD CSV",result_table.to_csv(index=False),file_name=csv_path.name,mime="text/csv")
        if png_path.exists(): st.download_button("DOWNLOAD PNG",png_path.read_bytes(),file_name=png_path.name,mime="image/png")


def render_app() -> None:
    init_state()
    screen=st.session_state.screen
    dispatch={"menu":render_menu,"about":render_about,"tour":render_tour,"freeplay":render_freeplay,
              "missions":render_missions,"briefing":render_briefing,"planner":render_planner,
              "flight":render_flight,"feedback":render_feedback,"comparison":render_comparison}
    dispatch.get(screen,render_menu)()
    st.markdown(f'<div style="text-align:center;color:#53697b;font-size:.72rem;letter-spacing:.14em;margin:2rem 0 1rem">POWER THE FLIGHT · STREAMLIT EDITION · IDEAL-GAS BRAYTON TEACHING MODEL</div>',unsafe_allow_html=True)


render_app()
