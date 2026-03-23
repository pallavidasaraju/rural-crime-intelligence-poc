"""
Rural Crime Intelligence Platform
Demonstrates: NLP/LLM text classification for crime intelligence extraction, geospatial
risk modelling, data pipeline design, and stakeholder analytics for rural crime prevention.
"""
import streamlit as st
import pandas as pd
import plotly.express as px
from sample_data import generate_crime_incidents, generate_social_media_signals, generate_spatial_risk_grid

st.set_page_config(page_title="Rural Crime Intelligence Platform", layout="wide", page_icon="🌾")

@st.cache_data
def load_data():
    incidents = generate_crime_incidents(300)
    signals = generate_social_media_signals(200)
    risk_grid = generate_spatial_risk_grid(incidents)
    return pd.DataFrame(incidents), pd.DataFrame(signals), pd.DataFrame(risk_grid)

inc_df, sig_df, risk_df = load_data()

st.title("🌾 Rural Crime Intelligence Platform")
st.caption("Harper Adams University / Optimal Risk — KTP Associate POC")
st.markdown("Demonstrates NLP/LLM pipeline for rural crime intelligence extraction from social media, geospatial spatial risk modelling, and data analytics for farmers, insurers, and rural stakeholders.")
st.divider()

tab1, tab2, tab3 = st.tabs(["📊 Intelligence Overview", "🗺️ Spatial Risk Model", "🤖 NLP Signal Analysis"])

with tab1:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Incidents", f"{len(inc_df):,}")
    col2.metric("Social Media Signals", f"{len(sig_df):,}")
    col3.metric("Counties Monitored", str(inc_df["county"].nunique()))
    col4.metric("Avg Reported Value", f"£{inc_df['reported_value_gbp'].mean():,.0f}")

    crime_counts = inc_df["crime_type"].value_counts().reset_index()
    crime_counts.columns = ["Crime Type", "Incidents"]
    fig = px.bar(crime_counts, x="Crime Type", y="Incidents",
                 title="Rural Crime Incidents by Type", color="Crime Type")
    st.plotly_chart(fig, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        monthly = inc_df.groupby("month")["incident_id"].count().reset_index()
        monthly.columns = ["Month", "Incidents"]
        fig2 = px.line(monthly, x="Month", y="Incidents", title="Monthly Incident Trend", markers=True)
        st.plotly_chart(fig2, use_container_width=True)
    with col_b:
        ins_counts = inc_df["insurance_category"].value_counts().reset_index()
        ins_counts.columns = ["Insurance Category", "Count"]
        fig3 = px.pie(ins_counts, names="Insurance Category", values="Count",
                      title="Incidents by Insurance Category",
                      color_discrete_sequence=px.colors.qualitative.Safe)
        st.plotly_chart(fig3, use_container_width=True)

with tab2:
    st.subheader("Spatial Risk Model — County-Level Analysis")
    st.info("Spatial risk scores computed from incident density, value, and risk level — applied to geospatial grid cells for insurer decision support.")

    fig4 = px.bar(risk_df, x="county", y="spatial_risk_score",
                  color="risk_band", title="Spatial Risk Score by County",
                  color_discrete_map={"LOW": "#27ae60", "MEDIUM": "#f39c12", "HIGH": "#e74c3c"})
    st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Geospatial Incident Map (Simulated)")
    fig5 = px.scatter_geo(inc_df, lat="latitude", lon="longitude",
                          color="crime_type", hover_data=["county", "reported_value_gbp"],
                          title="Rural Crime Incidents — UK Geospatial Distribution",
                          scope="europe")
    fig5.update_geos(lataxis_range=[49, 60], lonaxis_range=[-6, 3])
    st.plotly_chart(fig5, use_container_width=True)

    st.dataframe(risk_df, use_container_width=True)

with tab3:
    st.subheader("NLP / LLM Social Media Signal Processing")
    st.info("Simulates LLM-based text classification and entity extraction applied to rural crime social media posts.")

    col1, col2 = st.columns(2)
    avg_confidence = round(sig_df["confidence_score"].mean() * 100, 1)
    verified_pct = round(sig_df["verified"].mean() * 100, 1)
    col1.metric("Avg LLM Confidence Score", f"{avg_confidence}%")
    col2.metric("Verified Signals", f"{verified_pct}%")

    platform_counts = sig_df["platform"].value_counts().reset_index()
    platform_counts.columns = ["Platform", "Signals"]
    fig6 = px.pie(platform_counts, names="Platform", values="Signals",
                  title="Signal Sources by Platform")
    st.plotly_chart(fig6, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        label_counts = sig_df["sentiment_label"].value_counts().reset_index()
        label_counts.columns = ["NLP Label", "Count"]
        fig7 = px.bar(label_counts, x="NLP Label", y="Count",
                      title="NLP Classification Labels", color="NLP Label")
        st.plotly_chart(fig7, use_container_width=True)
    with col_b:
        entity_count = sig_df.groupby("entity_count")["signal_id"].count().reset_index()
        entity_count.columns = ["Entity Count", "Signals"]
        fig8 = px.bar(entity_count, x="Entity Count", y="Signals",
                      title="Entities Extracted per Signal (LLM NER)", color="Entity Count",
                      color_continuous_scale="Purples")
        st.plotly_chart(fig8, use_container_width=True)

    with st.expander("View High-Confidence Signals"):
        high_conf = sig_df[sig_df["confidence_score"] > 0.85].sort_values("confidence_score", ascending=False)
        st.dataframe(high_conf[["signal_id", "platform", "sentiment_label", "crime_type_predicted", "county", "confidence_score", "verified"]].head(20), use_container_width=True)
