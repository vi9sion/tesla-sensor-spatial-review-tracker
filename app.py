import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


REQUIRED_COLUMNS = [
    "review_id",
    "review_date",
    "reviewer",
    "city",
    "route",
    "session_id",
    "sensor_modality",
    "anomaly_type",
    "severity",
    "point_density_score",
    "sync_quality_score",
    "occlusion_pct",
    "labeling_required",
    "status",
    "follow_up_action",
    "notes",
]

VALID_SENSOR_MODALITIES = {"LiDAR", "Camera", "Radar", "Multi-Sensor"}
VALID_SEVERITIES = {"Low", "Medium", "High", "Critical"}
VALID_STATUSES = {"New", "Under Review", "Approved", "Needs Recollection", "Escalated", "Closed"}
DEFAULT_DATA_PATH = "data/sensor_spatial_reviews.csv"


@st.cache_data
def generate_sample_data(rows: int = 180, seed: int = 42) -> pd.DataFrame:
    """Create realistic sample data for sensor and spatial review workflows."""
    rng = np.random.default_rng(seed)

    reviewers = ["A. Green", "B. Rivera", "C. Patel", "D. Kim"]
    cities = ["New York", "Los Angeles", "Austin", "Phoenix", "Miami"]
    routes = [
        "Harlem Uptown Loop",
        "Midtown Dense Traffic",
        "Queens Night Route",
        "Brooklyn Construction Route",
        "Airport Pickup Loop",
        "Sunset Blvd Mixed Traffic",
    ]
    sensor_modalities = ["LiDAR", "Camera", "Radar", "Multi-Sensor"]
    anomaly_types = [
        "Point cloud sparsity",
        "Sensor misalignment",
        "Frame sync drift",
        "Heavy occlusion",
        "Motion blur",
        "Ghost object artifact",
        "Low-light degradation",
        "Rain interference",
        "Calibration mismatch",
    ]
    severities = ["Low", "Medium", "High", "Critical"]
    statuses = ["New", "Under Review", "Approved", "Needs Recollection", "Escalated", "Closed"]
    follow_ups = [
        "Repeat route capture",
        "Escalate to calibration team",
        "Review with labeling team",
        "Check sensor mounting",
        "No action needed",
        "Re-run sync validation",
    ]

    start_date = datetime.now() - timedelta(days=50)
    records = []

    for i in range(rows):
        review_date = start_date + timedelta(days=int(rng.integers(0, 51)))
        modality = rng.choice(sensor_modalities, p=[0.3, 0.32, 0.12, 0.26])
        anomaly = rng.choice(anomaly_types)
        severity = rng.choice(severities, p=[0.22, 0.42, 0.26, 0.10])
        status = rng.choice(statuses, p=[0.18, 0.24, 0.2, 0.14, 0.1, 0.14])

        point_density_score = round(float(rng.uniform(45, 100)), 1)
        sync_quality_score = round(float(rng.uniform(50, 100)), 1)
        occlusion_pct = round(float(rng.uniform(0, 65)), 1)

        if anomaly in {"Point cloud sparsity", "Calibration mismatch"}:
            point_density_score = round(float(rng.uniform(25, 72)), 1)
        if anomaly in {"Frame sync drift", "Sensor misalignment"}:
            sync_quality_score = round(float(rng.uniform(30, 74)), 1)
        if anomaly in {"Heavy occlusion", "Rain interference"}:
            occlusion_pct = round(float(rng.uniform(35, 90)), 1)

        labeling_required = bool(rng.choice([True, False], p=[0.36, 0.64]))

        records.append(
            {
                "review_id": f"SSR-{7000 + i}",
                "review_date": review_date.date().isoformat(),
                "reviewer": rng.choice(reviewers),
                "city": rng.choice(cities),
                "route": rng.choice(routes),
                "session_id": f"SES-{9000 + int(rng.integers(0, 250))}",
                "sensor_modality": modality,
                "anomaly_type": anomaly,
                "severity": severity,
                "point_density_score": point_density_score,
                "sync_quality_score": sync_quality_score,
                "occlusion_pct": occlusion_pct,
                "labeling_required": labeling_required,
                "status": status,
                "follow_up_action": rng.choice(follow_ups),
                "notes": f"Reviewed {modality.lower()} capture for {anomaly.lower()} findings.",
            }
        )

    return pd.DataFrame(records)


def validate_columns(df: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def coerce_and_validate(df: pd.DataFrame) -> pd.DataFrame:
    validate_columns(df)
    cleaned = df.copy()

    cleaned["review_date"] = pd.to_datetime(cleaned["review_date"], errors="coerce")
    if cleaned["review_date"].isna().any():
        raise ValueError("Invalid review_date values found.")

    for column in ["point_density_score", "sync_quality_score", "occlusion_pct"]:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
        if cleaned[column].isna().any():
            raise ValueError(f"Invalid numeric values found in {column}.")

    cleaned["labeling_required"] = cleaned["labeling_required"].astype(str).str.lower().map(
        {"true": True, "false": False}
    )
    if cleaned["labeling_required"].isna().any():
        raise ValueError("Invalid labeling_required values found.")

    invalid_modalities = set(cleaned["sensor_modality"].astype(str)) - VALID_SENSOR_MODALITIES
    if invalid_modalities:
        raise ValueError("Invalid sensor_modality values found: " + ", ".join(sorted(invalid_modalities)))

    invalid_severities = set(cleaned["severity"].astype(str)) - VALID_SEVERITIES
    if invalid_severities:
        raise ValueError("Invalid severity values found: " + ", ".join(sorted(invalid_severities)))

    invalid_statuses = set(cleaned["status"].astype(str)) - VALID_STATUSES
    if invalid_statuses:
        raise ValueError("Invalid status values found: " + ", ".join(sorted(invalid_statuses)))

    if ((cleaned["point_density_score"] < 0) | (cleaned["point_density_score"] > 100)).any():
        raise ValueError("point_density_score must be between 0 and 100.")
    if ((cleaned["sync_quality_score"] < 0) | (cleaned["sync_quality_score"] > 100)).any():
        raise ValueError("sync_quality_score must be between 0 and 100.")
    if ((cleaned["occlusion_pct"] < 0) | (cleaned["occlusion_pct"] > 100)).any():
        raise ValueError("occlusion_pct must be between 0 and 100.")

    return cleaned


@st.cache_data
def load_data_from_path(csv_path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = generate_sample_data()
    return coerce_and_validate(df)


def load_uploaded_data(uploaded_file) -> pd.DataFrame:
    df = pd.read_csv(uploaded_file)
    return coerce_and_validate(df)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def filter_data(
    df: pd.DataFrame,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    cities: Optional[List[str]] = None,
    routes: Optional[List[str]] = None,
    modalities: Optional[List[str]] = None,
    severities: Optional[List[str]] = None,
    statuses: Optional[List[str]] = None,
    reviewers: Optional[List[str]] = None,
) -> pd.DataFrame:
    filtered = df.copy()
    if start_date is not None:
        filtered = filtered[filtered["review_date"] >= pd.to_datetime(start_date)]
    if end_date is not None:
        filtered = filtered[filtered["review_date"] <= pd.to_datetime(end_date)]
    if cities:
        filtered = filtered[filtered["city"].isin(cities)]
    if routes:
        filtered = filtered[filtered["route"].isin(routes)]
    if modalities:
        filtered = filtered[filtered["sensor_modality"].isin(modalities)]
    if severities:
        filtered = filtered[filtered["severity"].isin(severities)]
    if statuses:
        filtered = filtered[filtered["status"].isin(statuses)]
    if reviewers:
        filtered = filtered[filtered["reviewer"].isin(reviewers)]
    return filtered.copy()


def build_summary(df: pd.DataFrame) -> Dict[str, float]:
    if df.empty:
        return {
            "reviews": 0,
            "critical_reviews": 0,
            "recollection_count": 0,
            "avg_point_density": 0.0,
            "avg_sync_quality": 0.0,
            "avg_occlusion": 0.0,
            "labeling_count": 0,
        }

    return {
        "reviews": int(len(df)),
        "critical_reviews": int((df["severity"] == "Critical").sum()),
        "recollection_count": int((df["status"] == "Needs Recollection").sum()),
        "avg_point_density": float(df["point_density_score"].mean()),
        "avg_sync_quality": float(df["sync_quality_score"].mean()),
        "avg_occlusion": float(df["occlusion_pct"].mean()),
        "labeling_count": int(df["labeling_required"].sum()),
    }


def build_anomaly_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["anomaly_type", "count"])
    return (
        df.groupby("anomaly_type")
        .agg(count=("review_id", "count"))
        .reset_index()
        .sort_values("count", ascending=False)
    )


def build_modality_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["sensor_modality", "count", "avg_point_density", "avg_sync_quality", "avg_occlusion"])
    return (
        df.groupby("sensor_modality")
        .agg(
            count=("review_id", "count"),
            avg_point_density=("point_density_score", "mean"),
            avg_sync_quality=("sync_quality_score", "mean"),
            avg_occlusion=("occlusion_pct", "mean"),
        )
        .reset_index()
        .sort_values("count", ascending=False)
    )


def build_route_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["route", "reviews", "critical_reviews", "avg_occlusion"])
    return (
        df.groupby("route")
        .agg(
            reviews=("review_id", "count"),
            critical_reviews=("severity", lambda x: (x == "Critical").sum()),
            avg_occlusion=("occlusion_pct", "mean"),
        )
        .reset_index()
        .sort_values(["critical_reviews", "reviews"], ascending=[False, False])
    )


def build_recommended_actions(df: pd.DataFrame) -> List[str]:
    if df.empty:
        return ["No sensor review records match the current filters."]

    summary = build_summary(df)
    anomaly_summary = build_anomaly_summary(df)
    actions: List[str] = []
    if summary["avg_point_density"] < 70:
        actions.append("Point-density quality is trending low. Review LiDAR capture conditions and route-specific sensor health.")
    if summary["avg_sync_quality"] < 75:
        actions.append("Sync quality is below target. Re-run time alignment checks and camera-LiDAR validation steps.")
    if summary["recollection_count"] > 8:
        actions.append("Recollection demand is elevated. Prioritize repeat runs for the most affected routes and modalities.")
    if summary["labeling_count"] > 15:
        actions.append("Labeling demand is high. Coordinate with labeling operations to avoid review backlog.")
    if not anomaly_summary.empty:
        actions.append(f"Most common anomaly in view: {anomaly_summary.iloc[0]['anomaly_type']}.")
    if not actions:
        actions.append("Sensor review performance is stable. Continue monitoring anomaly mix and route-specific degradation.")
    return actions


def run_tests() -> None:
    sample = generate_sample_data(rows=12, seed=1)
    assert len(sample) == 12
    assert list(sample.columns) == REQUIRED_COLUMNS

    cleaned = coerce_and_validate(sample)
    assert pd.api.types.is_datetime64_any_dtype(cleaned["review_date"])

    filtered = filter_data(cleaned, cities=[cleaned["city"].iloc[0]])
    assert not filtered.empty

    bad = sample.copy()
    bad.loc[0, "sensor_modality"] = "Broken"
    try:
        coerce_and_validate(bad)
        raise AssertionError("Expected invalid sensor_modality to raise ValueError")
    except ValueError:
        pass

    bad_range = sample.copy()
    bad_range.loc[0, "occlusion_pct"] = 140
    try:
        coerce_and_validate(bad_range)
        raise AssertionError("Expected occlusion_pct validation to raise ValueError")
    except ValueError:
        pass


def main() -> None:
    run_tests()

    st.set_page_config(page_title="Sensor and Spatial Review Tracker", layout="wide")
    st.title("Sensor and Spatial Review Tracker")
    st.caption(
        "Supervisor workflow for reviewing LiDAR, camera, radar, and fused captures to track spatial anomalies and recollection needs."
    )

    with st.sidebar:
        st.header("Data Source")
        uploaded_file = st.file_uploader("Upload sensor review CSV", type=["csv"])
        use_sample = st.checkbox("Use generated sample data", value=uploaded_file is None)

    try:
        if uploaded_file is not None and not use_sample:
            base_df = load_uploaded_data(uploaded_file)
            source_label = f"Uploaded file: {uploaded_file.name}"
        elif os.path.exists(DEFAULT_DATA_PATH) and not use_sample:
            base_df = load_data_from_path(DEFAULT_DATA_PATH)
            source_label = f"Local file: {DEFAULT_DATA_PATH}"
        else:
            base_df = coerce_and_validate(generate_sample_data())
            source_label = "Generated sample data"
    except Exception as exc:
        st.error(f"Could not load data: {exc}")
        st.stop()

    if "sensor_review_data" not in st.session_state:
        st.session_state.sensor_review_data = base_df.copy()
    elif source_label.startswith("Uploaded file") or source_label.startswith("Local file"):
        st.session_state.sensor_review_data = base_df.copy()

    df = st.session_state.sensor_review_data.copy()
    st.info(f"Current data source: {source_label}")

    st.subheader("Log a sensor review")
    with st.form("sensor_review_form"):
        form_col1, form_col2, form_col3 = st.columns(3)
        with form_col1:
            review_date = st.date_input("Review Date", value=df["review_date"].max().date())
            reviewer = st.selectbox("Reviewer", sorted(df["reviewer"].unique()))
            city = st.selectbox("City", sorted(df["city"].unique()))
            route = st.selectbox("Route", sorted(df["route"].unique()))
        with form_col2:
            session_id = st.text_input("Session ID", value=f"SES-{10000 + len(df)}")
            sensor_modality = st.selectbox("Sensor Modality", ["LiDAR", "Camera", "Radar", "Multi-Sensor"])
            anomaly_type = st.selectbox("Anomaly Type", sorted(df["anomaly_type"].unique()))
            severity = st.selectbox("Severity", ["Low", "Medium", "High", "Critical"])
        with form_col3:
            point_density_score = st.number_input("Point Density Score", min_value=0.0, max_value=100.0, value=80.0, step=1.0)
            sync_quality_score = st.number_input("Sync Quality Score", min_value=0.0, max_value=100.0, value=82.0, step=1.0)
            occlusion_pct = st.number_input("Occlusion %", min_value=0.0, max_value=100.0, value=15.0, step=1.0)
            labeling_required = st.selectbox("Labeling Required", [False, True])
            status = st.selectbox("Status", ["New", "Under Review", "Approved", "Needs Recollection", "Escalated", "Closed"])
        follow_up_action = st.selectbox(
            "Follow-Up Action",
            [
                "Repeat route capture",
                "Escalate to calibration team",
                "Review with labeling team",
                "Check sensor mounting",
                "No action needed",
                "Re-run sync validation",
            ],
        )
        notes = st.text_area("Notes", value="Add observations about sensor quality, spatial artifacts, or recollection needs.")
        submitted = st.form_submit_button("Add review")

    if submitted:
        new_row = pd.DataFrame(
            [
                {
                    "review_id": f"SSR-{7000 + len(df)}",
                    "review_date": pd.to_datetime(review_date),
                    "reviewer": reviewer,
                    "city": city,
                    "route": route,
                    "session_id": session_id,
                    "sensor_modality": sensor_modality,
                    "anomaly_type": anomaly_type,
                    "severity": severity,
                    "point_density_score": float(point_density_score),
                    "sync_quality_score": float(sync_quality_score),
                    "occlusion_pct": float(occlusion_pct),
                    "labeling_required": labeling_required,
                    "status": status,
                    "follow_up_action": follow_up_action,
                    "notes": notes,
                }
            ]
        )
        try:
            combined = pd.concat([df, new_row], ignore_index=True)
            combined = coerce_and_validate(combined)
            st.session_state.sensor_review_data = combined
            df = st.session_state.sensor_review_data.copy()
            st.success("Sensor review added to the current session.")
        except Exception as exc:
            st.error(f"Could not add review: {exc}")

    min_date = df["review_date"].min().date()
    max_date = df["review_date"].max().date()

    with st.sidebar:
        st.header("Filters")
        date_range = st.date_input("Review date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
        city_filter = st.multiselect("City", sorted(df["city"].unique()), default=list(sorted(df["city"].unique())))
        route_filter = st.multiselect("Route", sorted(df["route"].unique()), default=list(sorted(df["route"].unique())))
        modality_filter = st.multiselect("Modality", sorted(df["sensor_modality"].unique()), default=list(sorted(df["sensor_modality"].unique())))
        severity_filter = st.multiselect("Severity", sorted(df["severity"].unique()), default=list(sorted(df["severity"].unique())))
        status_filter = st.multiselect("Status", sorted(df["status"].unique()), default=list(sorted(df["status"].unique())))
        reviewer_filter = st.multiselect("Reviewer", sorted(df["reviewer"].unique()), default=list(sorted(df["reviewer"].unique())))

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = min_date, max_date

    filtered = filter_data(
        df,
        start_date=start_date,
        end_date=end_date,
        cities=city_filter,
        routes=route_filter,
        modalities=modality_filter,
        severities=severity_filter,
        statuses=status_filter,
        reviewers=reviewer_filter,
    )

    if filtered.empty:
        st.warning("No sensor reviews match the current filters.")
        st.stop()

    summary = build_summary(filtered)
    m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
    m1.metric("Reviews", f"{summary['reviews']}")
    m2.metric("Critical", f"{summary['critical_reviews']}")
    m3.metric("Needs Recollection", f"{summary['recollection_count']}")
    m4.metric("Avg Point Density", f"{summary['avg_point_density']:.1f}")
    m5.metric("Avg Sync Quality", f"{summary['avg_sync_quality']:.1f}")
    m6.metric("Avg Occlusion", f"{summary['avg_occlusion']:.1f}%")
    m7.metric("Labeling Required", f"{summary['labeling_count']}")

    st.divider()

    download_col1, download_col2 = st.columns(2)
    with download_col1:
        st.download_button(
            label="Download filtered sensor reviews CSV",
            data=to_csv_bytes(filtered.sort_values("review_date", ascending=False)),
            file_name="filtered_sensor_spatial_reviews.csv",
            mime="text/csv",
        )
    with download_col2:
        st.download_button(
            label="Download sample sensor_spatial_reviews.csv",
            data=to_csv_bytes(generate_sample_data(rows=90, seed=99)),
            file_name="sensor_spatial_reviews.csv",
            mime="text/csv",
        )

    left, right = st.columns((1.15, 1))

    with left:
        daily = (
            filtered.assign(review_date=filtered["review_date"].dt.date)
            .groupby("review_date")
            .agg(reviews=("review_id", "count"))
            .reset_index()
        )
        daily["review_date"] = pd.to_datetime(daily["review_date"])
        daily_chart = (
            alt.Chart(daily)
            .mark_line(point=True)
            .encode(
                x=alt.X("review_date:T", title="Date"),
                y=alt.Y("reviews:Q", title="Reviews"),
                tooltip=["review_date:T", "reviews:Q"],
            )
            .properties(title="Daily Sensor Review Volume", height=320)
        )
        st.altair_chart(daily_chart, use_container_width=True)

    with right:
        severity_counts = filtered["severity"].value_counts().reset_index()
        severity_counts.columns = ["severity", "count"]
        severity_chart = (
            alt.Chart(severity_counts)
            .mark_arc(innerRadius=60)
            .encode(
                theta="count:Q",
                color="severity:N",
                tooltip=["severity:N", "count:Q"],
            )
            .properties(title="Severity Breakdown", height=320)
        )
        st.altair_chart(severity_chart, use_container_width=True)

    left2, right2 = st.columns(2)

    with left2:
        anomaly_summary = build_anomaly_summary(filtered)
        anomaly_chart = (
            alt.Chart(anomaly_summary)
            .mark_bar()
            .encode(
                x=alt.X("count:Q", title="Count"),
                y=alt.Y("anomaly_type:N", sort="-x", title="Anomaly Type"),
                tooltip=["anomaly_type:N", "count:Q"],
            )
            .properties(title="Top Spatial / Sensor Anomalies", height=340)
        )
        st.altair_chart(anomaly_chart, use_container_width=True)

    with right2:
        modality_summary = build_modality_summary(filtered)
        modality_chart = (
            alt.Chart(modality_summary)
            .mark_bar()
            .encode(
                x=alt.X("sensor_modality:N", sort="-y", title="Sensor Modality"),
                y=alt.Y("count:Q", title="Reviews"),
                tooltip=[
                    "sensor_modality",
                    "count",
                    alt.Tooltip("avg_point_density", format=".1f"),
                    alt.Tooltip("avg_sync_quality", format=".1f"),
                    alt.Tooltip("avg_occlusion", format=".1f"),
                ],
            )
            .properties(title="Modality Review Load", height=340)
        )
        st.altair_chart(modality_chart, use_container_width=True)

    tab1, tab2 = st.tabs(["Priority Queue", "Route Summary"])

    with tab1:
        priority_only = st.toggle("Show only high / critical, escalated, or recollection-needed reviews", value=True)
        review_df = filtered.copy()
        if priority_only:
            review_df = review_df[
                (review_df["severity"].isin(["High", "Critical"]))
                | (review_df["status"].isin(["Escalated", "Needs Recollection"]))
            ]
        st.dataframe(review_df.sort_values(["review_date", "severity"], ascending=[False, True]), use_container_width=True, hide_index=True)

    with tab2:
        st.dataframe(build_route_summary(filtered), use_container_width=True, hide_index=True)

    st.subheader("Recommended actions")
    for action in build_recommended_actions(filtered):
        st.write(f"- {action}")

    st.caption("Tip: save your real dataset as data/sensor_spatial_reviews.csv or upload it from the sidebar.")


if __name__ == "__main__":
    main()
