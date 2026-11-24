"""Streamlit Dashboard for TU/e SET Digital Twin & Kwartier-Simulator.

Interactive user interface to:
- Inspect Dutch weather profiles (including Dunkelflaute and sunny spring weeks)
- Configure market scenarios (renewable capacity, gas & CO2 prices)
- Configure dwelling archetypes and smart EMS dispatch
- Visualize financial bills and district transformer loading.
"""

from __future__ import annotations

import streamlit as st
import plotly.graph_objects as go
from src.shared.contracts import (
    HouseConfig,
    MarketScenarioConfig,
    TariffConfig,
)
from src.shared.weather_loader import generate_synthetic_weather_profile

st.set_page_config(
    page_title="TU/e SET Digital Twin Simulator",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("⚡ TU/e SET Digital Twin & Kwartier-Simulator")
st.markdown(
    """
    **Integrated 15-minute simulator coupling:**
    1. Future Dutch Electricity Market (EPEX day-ahead, merit-order, renewables, grid BESS)
    2. Physical Residential Digital Twin (2R2C thermal, heat pump COP, PV, battery, EV, 3x25A fuse)
    3. Smart Home Energy Management System (EMS rule-based vs. MPC cost optimization)
    4. Post-2027 Consumer Economics (abolished net metering) & Neighborhood Transformer Loading.
    """
)

# Sidebar controls
st.sidebar.header("Scenario Configuration")
target_year = st.sidebar.number_input("Target Year", min_value=2024, max_value=2050, value=2030)
nl_pv_gw = st.sidebar.slider("Dutch Solar PV Capacity [GW]", 10.0, 50.0, 25.0)
nl_wind_gw = st.sidebar.slider("Dutch Wind Capacity [GW]", 10.0, 45.0, 21.0)
ttf_gas = st.sidebar.slider("TTF Natural Gas Price [EUR/MWh]", 15.0, 120.0, 35.0)
co2_price = st.sidebar.slider("EU ETS CO2 Price [EUR/tCO2]", 40.0, 200.0, 85.0)

# Quick Weather Profile Demonstration
st.subheader("🇳🇱 15-Minute Synthetic Weather & National Load Profile")

@st.cache_data
def load_cached_weather(year: int):
    return generate_synthetic_weather_profile(year=year)

with st.spinner("Generating 35,040 quarters of Dutch weather and load..."):
    weather_df = load_cached_weather(target_year)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Quarters", f"{len(weather_df):,}")
col2.metric("Mean Outdoor Temp", f"{weather_df['temp_out_c'].mean():.1f} °C")
col3.metric("Max GHI Irradiance", f"{weather_df['ghi_w_m2'].max():.0f} W/m²")
col4.metric("Mean National Load", f"{weather_df['nl_load_gw'].mean():.2f} GW")

# Week selector tabs
tab_dunkel, tab_spring, tab_full = st.tabs(["❄️ Dunkelflaute Week (Jan)", "☀️ Sunny Week (May)", "📅 Full Year"])

with tab_dunkel:
    st.markdown("### Dunkelflaute (Jan 15 - Jan 21): Freezing temperatures, calm wind (<2 m/s), low solar (<25 W/m²), high grid demand.")
    df_dunkel = weather_df.iloc[14 * 96 : 21 * 96]
    fig_dunkel = go.Figure()
    fig_dunkel.add_trace(go.Scatter(x=df_dunkel["timestamp"], y=df_dunkel["temp_out_c"], name="Temp Outdoor [°C]", line=dict(color="blue")))
    fig_dunkel.add_trace(go.Scatter(x=df_dunkel["timestamp"], y=df_dunkel["wind_speed_ms"], name="Wind Speed [m/s]", line=dict(color="cyan")))
    fig_dunkel.add_trace(go.Scatter(x=df_dunkel["timestamp"], y=df_dunkel["nl_load_gw"], name="NL Load [GW]", line=dict(color="red", dash="dash"), yaxis="y2"))
    fig_dunkel.update_layout(
        title="Dunkelflaute Weather & Grid Stress",
        yaxis=dict(title="Temp (°C) / Wind (m/s)"),
        yaxis2=dict(title="National Load (GW)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(fig_dunkel, use_container_width=True)

with tab_spring:
    st.markdown("### Sunny Spring Week (May 8 - May 14): High solar irradiance (>750 W/m²), mild temps (15-22 °C), high PV capacity factor.")
    df_spring = weather_df.iloc[127 * 96 : 134 * 96]
    fig_spring = go.Figure()
    fig_spring.add_trace(go.Scatter(x=df_spring["timestamp"], y=df_spring["ghi_w_m2"], name="GHI [W/m²]", line=dict(color="orange")))
    fig_spring.add_trace(go.Scatter(x=df_spring["timestamp"], y=df_spring["temp_out_c"], name="Temp Outdoor [°C]", line=dict(color="red"), yaxis="y2"))
    fig_spring.update_layout(
        title="Sunny Spring Week Profile",
        yaxis=dict(title="GHI (W/m²)"),
        yaxis2=dict(title="Outdoor Temp (°C)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(fig_spring, use_container_width=True)

with tab_full:
    st.markdown("### Annual Temperature and Irradiance Overview")
    st.line_chart(weather_df.set_index("timestamp")[["temp_out_c", "wind_speed_ms"]])
