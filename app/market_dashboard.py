"""Streamlit Dashboard for TU/e SET Digital Twin & Kwartier-Simulator.

Interactive user interface to:
- Inspect Dutch weather profiles (including Dunkelflaute and sunny spring weeks)
- Configure WP1 market scenarios (NL PV/wind, DE wind, grid BESS, TTF gas, CO2, forecast noise)
- Visualize 15-minute EPEX actual vs. forecast prices, residual load, virtual grid battery dispatch,
  and the 3-regime merit-order S-curve.
"""

from __future__ import annotations

from datetime import date
import os
from pathlib import Path
import sys
import tempfile
from typing import Optional

# Ensure repository root is importable when launched via `streamlit run app/dashboard.py`
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.market_engine import (
    MarketEngine,
    PriceModelParams,
    calibrate_price_model,
    compute_epex_actual,
    gather_and_groom_calibration_data,
)
from src.market_engine.calibrator import _FIT_SPEC, _extract_calibration_series
from src.market_engine.data_gatherer import load_local_env
from src.shared.contracts import (
    DT_HOURS,
    MarketOutputColumns,
    MarketScenarioConfig,
    QUARTERS_PER_DAY,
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
    **Geïntegreerde 15-minuten simulator — WP1 Elektriciteitsmarkt Live:**
    1. **WP1: Toekomstige Nederlandse Elektriciteitsmarkt** (EPEX day-ahead, 3-regime S-curve, restvraag, DE-wind, virtuele netbatterij)
    2. **WP2–WP4**: Woning Digital Twin, Slim EMS & Post-2027 Consumenten-/Wijktrafo-analyse
    """
)

# ---------------------------------------------------------------------------
# Sidebar: WP1 Market Scenario Configuration
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Marktscenario (WP1)")
target_year = int(st.sidebar.number_input("Simulatiejaar", min_value=2024, max_value=2050, value=2030))

st.sidebar.subheader("Hernieuwbare Opwek")
nl_pv_gw = st.sidebar.slider("NL Zon-PV [GW]", 5.0, 60.0, 28.0, step=1.0)
nl_wind_gw = st.sidebar.slider("NL Wind (onshore + offshore) [GW]", 5.0, 50.0, 21.0, step=1.0)
de_wind_gw = st.sidebar.slider("DE Wind (interconnectie) [GW]", 20.0, 160.0, 95.0, step=5.0)

st.sidebar.subheader("Virtuele Markt-Batterij (Grid BESS)")
grid_battery_gwh = st.sidebar.slider("Batterijcapaciteit [GWh]", 0.0, 40.0, 10.0, step=1.0)
grid_battery_gw = st.sidebar.slider("Batterijvermogen [GW]", 0.0, 15.0, 3.5, step=0.5)

st.sidebar.subheader("Brandstof, CO₂ & Forecast-onzekerheid")
ttf_gas = st.sidebar.slider("TTF Aardgasprijs [EUR/MWh]", 15.0, 120.0, 35.0, step=1.0)
co2_price = st.sidebar.slider("EU ETS CO₂-prijs [EUR/tCO₂]", 20.0, 200.0, 85.0, step=5.0)
forecast_noise = st.sidebar.slider("Day-Ahead Forecast-ruis schaal", 0.0, 0.25, 0.05, step=0.01)

# Session state for optional calibrated PriceModelParams
if "calibrated_params_json" not in st.session_state:
    st.session_state["calibrated_params_json"] = None
if "calibration_meta" not in st.session_state:
    st.session_state["calibration_meta"] = None
if "use_calibrated" not in st.session_state:
    st.session_state["use_calibrated"] = False

st.sidebar.subheader("🎯 Prijsmodel Parameters")
if st.session_state["calibrated_params_json"] is not None:
    use_calibrated = st.sidebar.checkbox(
        "Gebruik gekalibreerde S-curve",
        value=st.session_state["use_calibrated"],
    )
    st.session_state["use_calibrated"] = use_calibrated
    if st.sidebar.button("Reset naar defaults"):
        st.session_state["calibrated_params_json"] = None
        st.session_state["calibration_meta"] = None
        st.session_state["use_calibrated"] = False
        st.rerun()
else:
    st.sidebar.caption("Actief: standaard S-curve parameters (kalibreer via tabblad 🎯).")

active_params_json: Optional[str] = (
    st.session_state["calibrated_params_json"]
    if st.session_state["use_calibrated"]
    else None
)


# ---------------------------------------------------------------------------
# Cached Weather & WP1 Market Simulation
# ---------------------------------------------------------------------------
@st.cache_data
def load_cached_weather(year: int) -> pd.DataFrame:
    return generate_synthetic_weather_profile(year=year)


@st.cache_data
def run_cached_market(
    year: int,
    nl_pv_gw: float,
    nl_wind_gw: float,
    de_wind_gw: float,
    grid_battery_gwh: float,
    grid_battery_gw: float,
    ttf_gas_eur_mwh: float,
    co2_eur_ton: float,
    forecast_noise_scale: float,
    params_json: Optional[str] = None,
) -> pd.DataFrame:
    weather_df = load_cached_weather(year)
    config = MarketScenarioConfig(
        year=year,
        nl_pv_gw=nl_pv_gw,
        nl_wind_gw=nl_wind_gw,
        de_wind_gw=de_wind_gw,
        grid_battery_gwh=grid_battery_gwh,
        grid_battery_gw=grid_battery_gw,
        ttf_gas_eur_mwh=ttf_gas_eur_mwh,
        co2_eur_ton=co2_eur_ton,
        forecast_noise_scale=forecast_noise_scale,
    )
    params = (
        PriceModelParams.model_validate_json(params_json)
        if params_json is not None
        else None
    )
    engine = MarketEngine(config=config, params=params, seed=42)
    market_df, rl = engine.simulate_detailed(weather_df)

    combined = market_df.copy()
    combined["effective_residual_load_gw"] = np.round(rl.effective_residual_load_gw, 3)
    combined["battery_dispatch_gw"] = np.round(rl.battery_dispatch_gw, 3)
    combined["battery_soc_pct"] = np.round(rl.battery_soc * 100.0, 1)
    combined["pv_gen_gw"] = np.round(rl.pv_gen_gw, 3)
    combined["wind_gen_gw"] = np.round(rl.wind_gen_gw, 3)
    combined["de_wind_effect_gw"] = np.round(rl.de_wind_effect_gw, 3)
    combined["nl_load_gw"] = weather_df["nl_load_gw"].values
    combined["temp_out_c"] = weather_df["temp_out_c"].values
    combined["ghi_w_m2"] = weather_df["ghi_w_m2"].values
    combined["wind_speed_ms"] = weather_df["wind_speed_ms"].values
    return combined


with st.spinner("Simuleren van 35.040 kwartieren (weer, restvraag, netbatterij & EPEX-prijzen)..."):
    df = run_cached_market(
        year=target_year,
        nl_pv_gw=nl_pv_gw,
        nl_wind_gw=nl_wind_gw,
        de_wind_gw=de_wind_gw,
        grid_battery_gwh=grid_battery_gwh,
        grid_battery_gw=grid_battery_gw,
        ttf_gas_eur_mwh=ttf_gas,
        co2_eur_ton=co2_price,
        forecast_noise_scale=forecast_noise,
        params_json=active_params_json,
    )

# ---------------------------------------------------------------------------
# Top-Level Market KPIs
# ---------------------------------------------------------------------------
epex_actual = df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH]
neg_hours = float((epex_actual < 0.0).sum() * DT_HOURS)
daily_spreads = (
    epex_actual.to_numpy().reshape(-1, QUARTERS_PER_DAY).max(axis=1)
    - epex_actual.to_numpy().reshape(-1, QUARTERS_PER_DAY).min(axis=1)
)
mean_daily_spread = float(daily_spreads.mean())
gas_anchor = 2.0 * ttf_gas + 0.4 * co2_price

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Gem. EPEX-prijs", f"€ {epex_actual.mean():.1f} /MWh")
k2.metric("Gas-plateau anker", f"€ {gas_anchor:.1f} /MWh")
k3.metric("Negatieve uren / jaar", f"{neg_hours:.0f} u")
k4.metric("Max EPEX-piek", f"€ {epex_actual.max():.0f} /MWh")
k5.metric("Gem. dag-spread", f"€ {mean_daily_spread:.1f} /MWh")

# ---------------------------------------------------------------------------
# Interactive Visualization Tabs
# ---------------------------------------------------------------------------
tab_dunkel, tab_spring, tab_curve, tab_calibrate, tab_weather = st.tabs(
    [
        "❄️ Dunkelflaute (15–21 jan)",
        "☀️ Zonnige Mei-week (8–14 mei)",
        "📊 Merit-Order S-Curve & Jaaranalyse",
        "🎯 Kalibratie (ENTSO-E CSV)",
        "🇳🇱 Weer & Belasting",
    ]
)


def _plot_week_market(df_week: pd.DataFrame, title_prefix: str) -> None:
    """Renders EPEX price + residual load chart and generation + battery chart for a selected week."""
    fig_price = go.Figure()
    fig_price.add_trace(
        go.Scatter(
            x=df_week["timestamp"],
            y=df_week[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH],
            name="EPEX Actual [EUR/MWh]",
            line=dict(color="#1f77b4", width=2),
        )
    )
    fig_price.add_trace(
        go.Scatter(
            x=df_week["timestamp"],
            y=df_week[MarketOutputColumns.EPEX_FORECAST_EUR_MWH],
            name="EPEX Day-Ahead Forecast [EUR/MWh]",
            line=dict(color="#ff7f0e", width=1.5, dash="dot"),
        )
    )
    fig_price.add_trace(
        go.Scatter(
            x=df_week["timestamp"],
            y=df_week["effective_residual_load_gw"],
            name="Effectieve Restvraag [GW]",
            line=dict(color="#d62728", width=1.5, dash="dash"),
            yaxis="y2",
        )
    )
    fig_price.add_hline(y=0.0, line_dash="solid", line_color="gray", opacity=0.4)
    fig_price.update_layout(
        title=f"{title_prefix} — EPEX Spotprijs vs. Effectieve Restvraag",
        yaxis=dict(title="EPEX Prijs (EUR/MWh)"),
        yaxis2=dict(title="Effectieve Restvraag (GW)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=-0.22),
        hovermode="x unified",
    )
    st.plotly_chart(fig_price, width="stretch")

    fig_bess = go.Figure()
    fig_bess.add_trace(
        go.Scatter(
            x=df_week["timestamp"],
            y=df_week["pv_gen_gw"],
            name="NL Zon-PV [GW]",
            line=dict(color="#f4b400", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(244, 180, 0, 0.15)",
        )
    )
    fig_bess.add_trace(
        go.Scatter(
            x=df_week["timestamp"],
            y=df_week["wind_gen_gw"],
            name="NL Wind [GW]",
            line=dict(color="#00acc1", width=1.5),
        )
    )
    fig_bess.add_trace(
        go.Bar(
            x=df_week["timestamp"],
            y=df_week["battery_dispatch_gw"],
            name="Grid BESS (+laden / -ontladen) [GW]",
            marker_color=np.where(df_week["battery_dispatch_gw"] >= 0, "#2ca02c", "#9467bd"),
            opacity=0.65,
        )
    )
    fig_bess.add_trace(
        go.Scatter(
            x=df_week["timestamp"],
            y=df_week["battery_soc_pct"],
            name="Grid BESS SoC [%]",
            line=dict(color="#333333", width=1.5, dash="dot"),
            yaxis="y2",
        )
    )
    fig_bess.update_layout(
        title=f"{title_prefix} — Hernieuwbare Opwek & Virtuele Markt-Batterij",
        yaxis=dict(title="Vermogen (GW)"),
        yaxis2=dict(title="Batterij SoC (%)", overlaying="y", side="right", range=[0, 105]),
        legend=dict(orientation="h", y=-0.22),
        hovermode="x unified",
    )
    st.plotly_chart(fig_bess, width="stretch")


with tab_dunkel:
    st.markdown(
        "### ❄️ Dunkelflaute (15–21 jan): Vorst, weinig wind (<2 m/s), nauwelijks zon (<25 W/m²), schaarstepieken & avond-ramps."
    )
    df_dunkel = df.iloc[14 * QUARTERS_PER_DAY : 21 * QUARTERS_PER_DAY]
    _plot_week_market(df_dunkel, "Dunkelflaute (15–21 jan)")

with tab_spring:
    st.markdown(
        "### ☀️ Zonnige Mei-week (8–14 mei): Hoge zoninstraling (>750 W/m²), middagoverschotten met negatieve EPEX-prijzen & batterij-arbitrage."
    )
    df_spring = df.iloc[127 * QUARTERS_PER_DAY : 134 * QUARTERS_PER_DAY]
    _plot_week_market(df_spring, "Zonnige Mei-week (8–14 mei)")

with tab_curve:
    col_left, col_right = st.columns(2)

    with col_left:
        # Subsample every 4th quarter (hourly) for responsive interactive scatter
        df_sample = df.iloc[::4].copy()
        df_sample["hour"] = df_sample["timestamp"].dt.hour
        fig_scurve = go.Figure(
            data=go.Scattergl(
                x=df_sample["effective_residual_load_gw"],
                y=df_sample[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH],
                mode="markers",
                marker=dict(
                    size=4,
                    color=df_sample["hour"],
                    colorscale="Twilight",
                    colorbar=dict(title="Uur"),
                    opacity=0.65,
                ),
                text=df_sample["timestamp"].dt.strftime("%Y-%m-%d %H:%M"),
                hovertemplate="<b>%{text}</b><br>L_eff: %{x:.2f} GW<br>EPEX: € %{y:.1f}/MWh<extra></extra>",
            )
        )
        fig_scurve.add_hline(y=0.0, line_dash="dash", line_color="gray", opacity=0.5)
        fig_scurve.add_hline(
            y=gas_anchor,
            line_dash="dot",
            line_color="orange",
            annotation_text=f"Gas-anker (€ {gas_anchor:.0f})",
        )
        fig_scurve.update_layout(
            title="3-Regime Merit-Order S-Curve (kleur = uur van de dag)",
            xaxis_title="Effectieve Restvraag L_eff (GW)",
            yaxis_title="EPEX Actual (EUR/MWh)",
        )
        st.plotly_chart(fig_scurve, width="stretch")

    with col_right:
        sorted_prices = np.sort(epex_actual.to_numpy())[::-1]
        hours_axis = np.arange(len(sorted_prices)) * DT_HOURS
        fig_ldc = go.Figure(
            data=go.Scatter(
                x=hours_axis,
                y=sorted_prices,
                mode="lines",
                line=dict(color="#1f77b4", width=2),
                name="EPEX Prijsduurkromme",
            )
        )
        fig_ldc.add_hline(y=0.0, line_dash="dash", line_color="red", opacity=0.6)
        fig_ldc.update_layout(
            title="EPEX Prijsduurkromme (8.760 uur)",
            xaxis_title="Aantal uren per jaar (h)",
            yaxis_title="EPEX Prijs (EUR/MWh)",
        )
        st.plotly_chart(fig_ldc, width="stretch")

    # Monthly summary bar chart
    df_monthly = (
        df.assign(month=df["timestamp"].dt.month)
        .groupby("month", as_index=False)
        .agg(
            mean_epex=(MarketOutputColumns.EPEX_ACTUAL_EUR_MWH, "mean"),
            neg_hours=(MarketOutputColumns.EPEX_ACTUAL_EUR_MWH, lambda s: float((s < 0).sum() * DT_HOURS)),
        )
    )
    fig_month = go.Figure()
    fig_month.add_trace(
        go.Bar(x=df_monthly["month"], y=df_monthly["mean_epex"], name="Gem. EPEX [EUR/MWh]", marker_color="#1f77b4")
    )
    fig_month.add_trace(
        go.Scatter(
            x=df_monthly["month"],
            y=df_monthly["neg_hours"],
            name="Negatieve uren [h]",
            line=dict(color="#d62728", width=2),
            yaxis="y2",
        )
    )
    fig_month.update_layout(
        title="Maandoverzicht: Gemiddelde EPEX-prijs & Aantal Negatieve Uren",
        xaxis=dict(title="Maand", tickmode="linear", dtick=1),
        yaxis=dict(title="Gem. EPEX (EUR/MWh)"),
        yaxis2=dict(title="Negatieve uren (h)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=-0.22),
    )
    st.plotly_chart(fig_month, width="stretch")

with tab_calibrate:
    load_local_env()
    st.markdown(
        """
        ### 🎯 Kalibratie op Historische Data (NED.nl + ENTSO-E)
        **Waarom hybride?** ENTSO-E mist dak-PV en distributienet-wind (alleen HS-net).
        **NED.nl** levert volledige NL zon-PV + wind (land & zee), terwijl **ENTSO-E** de EPEX Day-Ahead prijzen,
        nationale belasting en Duitse wind levert.
        """
    )

    c_ttf, c_co2 = st.columns(2)
    hist_ttf = c_ttf.number_input("Historische TTF-gasprijs [EUR/MWh]", min_value=5.0, max_value=300.0, value=34.0, step=1.0)
    hist_co2 = c_co2.number_input("Historische EU ETS CO₂-prijs [EUR/tCO₂]", min_value=0.0, max_value=300.0, value=65.0, step=1.0)

    def _run_calibration_on_csv(csv_path: Path) -> None:
        hist_config = MarketScenarioConfig(
            year=2024,
            nl_pv_gw=nl_pv_gw,
            nl_wind_gw=nl_wind_gw,
            de_wind_gw=de_wind_gw,
            grid_battery_gwh=0.0,
            grid_battery_gw=0.0,
            ttf_gas_eur_mwh=float(hist_ttf),
            co2_eur_ton=float(hist_co2),
            forecast_noise_scale=0.0,
        )
        with st.spinner("Bezig met fitten van 9 S-curve parameters (scipy.optimize.least_squares)..."):
            cal_result = calibrate_price_model(csv_path, hist_config)
            raw_df = pd.read_csv(csv_path)
            ts_idx, rl_arr, hist_prices, ttf_arr = _extract_calibration_series(raw_df, hist_config)
            pred_default = compute_epex_actual(
                rl_arr, ts_idx, hist_config, PriceModelParams(), ttf_gas_series_eur_mwh=ttf_arr
            )
            pred_fitted = compute_epex_actual(
                rl_arr, ts_idx, hist_config, cal_result.params, ttf_gas_series_eur_mwh=ttf_arr
            )

        st.session_state["calibrated_params_json"] = cal_result.params.model_dump_json()
        st.session_state["calibration_meta"] = {
            "success": cal_result.success,
            "n_samples": cal_result.n_samples,
            "initial_rmse": cal_result.initial_rmse_eur_mwh,
            "final_rmse": cal_result.rmse_eur_mwh,
            "mae": cal_result.mae_eur_mwh,
            "message": cal_result.message,
            "used_time_varying_ttf": cal_result.used_time_varying_ttf,
        }
        st.session_state["calibration_plot_df"] = pd.DataFrame(
            {
                "timestamp": ts_idx,
                "residual_load_gw": np.round(rl_arr, 3),
                "epex_historical_eur_mwh": np.round(hist_prices, 2),
                "epex_default_eur_mwh": np.round(pred_default, 2),
                "epex_fitted_eur_mwh": np.round(pred_fitted, 2),
            }
        )
        st.session_state["use_calibrated"] = True
        st.rerun()

    source_mode = st.radio(
        "Databron voor kalibratie",
        ["🌐 Live ophalen & groomen (NED.nl + ENTSO-E API)", "📁 Bestaande CSV uploaden"],
        horizontal=True,
    )

    if source_mode.startswith("🌐"):
        d1, d2, d3, d4 = st.columns([1, 1, 1, 1])
        gather_start = d1.date_input("Startdatum (UTC)", value=date(2024, 5, 1))
        gather_end = d2.date_input("Einddatum (UTC, exclusief)", value=date(2024, 6, 1))
        include_de = d3.checkbox("Incl. DE-LU Wind (ENTSO-E)", value=True)
        include_ttf = d4.checkbox("Incl. dagelijkse TTF (TTF=F)", value=True)

        k_col1, k_col2 = st.columns(2)
        ned_key_input = k_col1.text_input(
            "NED.nl API Key (`NED_API_KEY`)",
            value=os.environ.get("NED_API_KEY", ""),
            type="password",
            help="Opgeslagen in .env of handmatig invullen (ned.nl → Mijn account).",
        )
        entsoe_key_input = k_col2.text_input(
            "ENTSO-E API Key (`ENTSOE_API_KEY`)",
            value=os.environ.get("ENTSOE_API_KEY", ""),
            type="password",
            help="Automatisch geladen uit .env indien aanwezig.",
        )

        if st.button("⬇️ Data ophalen, groomen & kalibreren", type="primary"):
            if not ned_key_input or not entsoe_key_input:
                st.error("Vul zowel de NED.nl API key als de ENTSO-E API key in.")
            elif gather_end <= gather_start:
                st.error("Einddatum moet na de startdatum liggen.")
            else:
                status_box = st.empty()
                out_csv = Path(_REPO_ROOT) / "data" / f"calibration_{gather_start}_{gather_end}.csv"
                try:
                    groomed_df, report = gather_and_groom_calibration_data(
                        start=str(gather_start),
                        end=str(gather_end),
                        output_csv=out_csv,
                        ned_api_key=ned_key_input.strip(),
                        entsoe_api_key=entsoe_key_input.strip(),
                        include_de_wind=include_de,
                        include_ttf=include_ttf,
                        progress_callback=lambda msg: status_box.info(msg),
                    )
                    status_box.empty()
                    st.session_state["last_groomed_csv"] = str(out_csv)
                    st.session_state["last_groom_report"] = report
                    _run_calibration_on_csv(out_csv)
                except Exception as exc:
                    status_box.empty()
                    st.error(f"Ophalen/groomen mislukt: {exc}")

        if "last_groom_report" in st.session_state and "last_groomed_csv" in st.session_state:
            rep = st.session_state["last_groom_report"]
            st.markdown("#### 🧹 Grooming Kwaliteitsrapport (NED.nl + ENTSO-E)")
            g1, g2, g3, g4, g5 = st.columns(5)
            g1.metric("Geldige kwartieren", f"{rep.valid_quarters:,}", f"{rep.coverage_pct:.1f}% dekking")
            g2.metric("Gem. Load (ENTSO-E)", f"{rep.mean_load_gw:.2f} GW")
            g3.metric("Gem. Zon-PV (NED)", f"{rep.mean_pv_gw:.2f} GW")
            g4.metric("Gem. Wind (NED)", f"{rep.mean_wind_gw:.2f} GW")
            g5.metric("Negatieve uren", f"{rep.negative_price_hours:.1f} u")
            csv_file = Path(st.session_state["last_groomed_csv"])
            if csv_file.is_file():
                st.download_button(
                    label=f"⬇️ Download gegroomde CSV ({csv_file.name})",
                    data=csv_file.read_bytes(),
                    file_name=csv_file.name,
                    mime="text/csv",
                )
    else:
        # Handy example CSV download so the user can test calibration immediately
        sample_df = df.iloc[::4][
            ["timestamp", MarketOutputColumns.RESIDUAL_LOAD_GW, MarketOutputColumns.EPEX_ACTUAL_EUR_MWH]
        ].head(500)
        st.download_button(
            label="⬇️ Download voorbeeld-CSV (500 uur)",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="example_entsoe_calibration.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Upload ENTSO-E / gegroomde CSV", type=["csv"])
        if uploaded is not None and st.button("🚀 Kalibreer S-curve parameters", type="primary"):
            tmp_path: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = Path(tmp.name)
                _run_calibration_on_csv(tmp_path)
            except Exception as exc:
                st.error(f"Kalibratie mislukt: {exc}")
            finally:
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink()

    if st.session_state["calibration_meta"] is not None and st.session_state["calibrated_params_json"] is not None:
        meta = st.session_state["calibration_meta"]
        fitted = PriceModelParams.model_validate_json(st.session_state["calibrated_params_json"])
        defaults = PriceModelParams()

        ttf_note = (
            "met **dagelijkse TTF-tijdreeks** uit CSV"
            if meta.get("used_time_varying_ttf")
            else f"met **constante TTF = € {hist_ttf:.0f}/MWh**"
        )
        if meta["success"]:
            st.success(f"Kalibratie geslaagd op {meta['n_samples']:,} datapunten ({ttf_note})! ({meta['message']})")
        else:
            st.warning(f"Kalibratie afgerond ({ttf_note}) zonder volledige convergentie ({meta['message']}).")

        m1, m2, m3 = st.columns(3)
        m1.metric("Start-RMSE", f"€ {meta['initial_rmse']:.2f} /MWh")
        m2.metric(
            "Gefitte RMSE",
            f"€ {meta['final_rmse']:.2f} /MWh",
            delta=f"{meta['final_rmse'] - meta['initial_rmse']:.2f} EUR/MWh",
            delta_color="inverse",
        )
        m3.metric("Gefitte MAE", f"€ {meta['mae']:.2f} /MWh")

        rows = [
            {
                "Parameter": name,
                "Default": getattr(defaults, name),
                "Gekalibreerd": round(float(getattr(fitted, name)), 4),
                "Ondergrens": lo,
                "Bovengrens": hi,
            }
            for name, lo, hi in _FIT_SPEC
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        if "calibration_plot_df" in st.session_state and st.session_state["calibration_plot_df"] is not None:
            cal_df = st.session_state["calibration_plot_df"]
            st.markdown("#### 📈 Historische EPEX-prijs vs. Model")

            v1, v2, v3 = st.columns([2, 2, 1])
            view_mode = v1.radio(
                "Weergave tijdreeks",
                ["Hele periode (uurgemiddeld)", "Zoom 7 dagen (kwartierbasis)"],
                horizontal=True,
                key="cal_view_mode",
            )
            show_default = v3.checkbox("Toon ook ongekalibreerd model", value=False, key="cal_show_default")

            if view_mode.startswith("Zoom"):
                min_d = cal_df["timestamp"].min().date()
                max_d = cal_df["timestamp"].max().date()
                zoom_start = v2.date_input(
                    "Startdatum 7-daagse zoom",
                    value=min_d,
                    min_value=min_d,
                    max_value=max_d,
                    key="cal_zoom_start",
                )
                zoom_ts = pd.Timestamp(zoom_start, tz=cal_df["timestamp"].dt.tz)
                plot_df = cal_df[
                    (cal_df["timestamp"] >= zoom_ts)
                    & (cal_df["timestamp"] < zoom_ts + pd.Timedelta(days=7))
                ]
            else:
                plot_df = (
                    cal_df.set_index("timestamp")[
                        ["epex_historical_eur_mwh", "epex_fitted_eur_mwh", "epex_default_eur_mwh"]
                    ]
                    .resample("1h")
                    .mean()
                    .dropna()
                    .reset_index()
                )

            fig_ts = go.Figure()
            fig_ts.add_trace(
                go.Scatter(
                    x=plot_df["timestamp"],
                    y=plot_df["epex_historical_eur_mwh"],
                    name="Historisch EPEX [EUR/MWh]",
                    line=dict(color="#1f77b4", width=1.8),
                )
            )
            fig_ts.add_trace(
                go.Scatter(
                    x=plot_df["timestamp"],
                    y=plot_df["epex_fitted_eur_mwh"],
                    name="Gekalibreerd Model [EUR/MWh]",
                    line=dict(color="#ff7f0e", width=1.6),
                )
            )
            if show_default:
                fig_ts.add_trace(
                    go.Scatter(
                        x=plot_df["timestamp"],
                        y=plot_df["epex_default_eur_mwh"],
                        name="Default Model [EUR/MWh]",
                        line=dict(color="#7f7f7f", width=1.2, dash="dot"),
                    )
                )
            fig_ts.add_hline(y=0.0, line_dash="dash", line_color="gray", opacity=0.45)
            fig_ts.update_layout(
                title="Historische EPEX-spotprijs vs. Modelvoorspelling",
                yaxis_title="EPEX Prijs (EUR/MWh)",
                legend=dict(orientation="h", y=-0.22),
                hovermode="x unified",
            )
            st.plotly_chart(fig_ts, width="stretch")

            # Scatter: Historical vs Fitted Model against Residual Load
            step = max(1, len(cal_df) // 4000)
            sc_df = cal_df.iloc[::step]
            fig_fit = go.Figure()
            fig_fit.add_trace(
                go.Scattergl(
                    x=sc_df["residual_load_gw"],
                    y=sc_df["epex_historical_eur_mwh"],
                    mode="markers",
                    name="Historisch EPEX",
                    marker=dict(size=4, color="#1f77b4", opacity=0.35),
                )
            )
            fig_fit.add_trace(
                go.Scattergl(
                    x=sc_df["residual_load_gw"],
                    y=sc_df["epex_fitted_eur_mwh"],
                    mode="markers",
                    name="Gekalibreerd Model",
                    marker=dict(size=4, color="#ff7f0e", opacity=0.65),
                )
            )
            fig_fit.add_hline(y=0.0, line_dash="dash", line_color="gray", opacity=0.45)
            fig_fit.update_layout(
                title="S-Curve Fit: Historisch EPEX vs. Gekalibreerd Model t.o.v. Restvraag",
                xaxis_title="Restvraag (GW)",
                yaxis_title="EPEX Prijs (EUR/MWh)",
                legend=dict(orientation="h", y=-0.22),
            )
            st.plotly_chart(fig_fit, width="stretch")

with tab_weather:
    st.markdown("### 🇳🇱 Synthetisch Jaarprofiel Weer & Nationale Belasting")
    w1, w2, w3, w4 = st.columns(4)
    w1.metric("Totaal Kwartieren", f"{len(df):,}")
    w2.metric("Gem. Buitentemperatuur", f"{df['temp_out_c'].mean():.1f} °C")
    w3.metric("Max GHI", f"{df['ghi_w_m2'].max():.0f} W/m²")
    w4.metric("Gem. NL Belasting", f"{df['nl_load_gw'].mean():.2f} GW")
    st.line_chart(df.set_index("timestamp")[["temp_out_c", "wind_speed_ms", "nl_load_gw"]])
