import csv
import html
import io
import math
from datetime import datetime
from pathlib import Path

import folium
import streamlit as st
from streamlit_folium import st_folium

from src.alerts import generate_alert
from src.prediction import predict_risk, train_model
from src.thermal import calculate_indices
from src.weather import get_weather_data, search_locations

STYLES_PATH = Path(__file__).resolve().parent / "assets" / "styles.css"

RISK_LEVELS = ["Low", "Moderate", "High", "Very High"]

DEFAULT_SEEDS = [
    {
        "name": "Hyderabad",
        "district": "Hyderabad",
        "state": "Telangana",
        "country": "India",
        "latitude": 17.3850,
        "longitude": 78.4867,
    },
    {
        "name": "New Delhi",
        "district": "New Delhi",
        "state": "Delhi",
        "country": "India",
        "latitude": 28.6139,
        "longitude": 77.2090,
    },
    {
        "name": "Bengaluru",
        "district": "Bengaluru Urban",
        "state": "Karnataka",
        "country": "India",
        "latitude": 12.9716,
        "longitude": 77.5946,
    },
]


@st.cache_resource
def ensure_model_loaded():
    """Train the heat-risk model once per Streamlit server session."""
    return train_model()


def load_styles():
    """Inject editorial design system CSS into Streamlit."""
    if STYLES_PATH.exists():
        css = STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def build_location_entry(place):
    """Fetch live weather, compute thermal indices, and predict ML heat risk."""
    weather = get_weather_data(place)
    thermal = calculate_indices(weather)
    features = {
        "temperature": weather["temperature"],
        "humidity": weather["humidity"],
        "wind_speed": weather["wind_speed"],
        "solar_radiation": (
            weather["solar_radiation"]
            if weather["solar_radiation"] is not None
            else 0.0
        ),
        "heat_index": thermal["heat_index"],
    }
    prediction = predict_risk(features)
    now = datetime.now()
    return {
        "id": f"{weather['latitude']:.4f},{weather['longitude']:.4f}",
        "place": place,
        "weather": weather,
        "thermal": thermal,
        "prediction": prediction,
        "updated_at": now.strftime("%H:%M"),
        "updated_full": now.strftime("%d %b %Y · %H:%M"),
    }


def upsert_location_entry(entry):
    """Insert or update a checked location and make it active."""
    items = st.session_state["checked_locations"]
    items = [item for item in items if item["id"] != entry["id"]]
    items.insert(0, entry)
    st.session_state["checked_locations"] = items[:8]
    st.session_state["active_id"] = entry["id"]


def init_session_state():
    """Initialize state and seed initial live locations once per session."""
    st.session_state.setdefault("checked_locations", [])
    st.session_state.setdefault("active_id", None)
    st.session_state.setdefault("active_view", "All")
    st.session_state.setdefault("risk_filter", "All")
    st.session_state.setdefault("map_zoom", 12)
    st.session_state.setdefault("search_matches", [])
    st.session_state.setdefault("show_quick_add", False)

    if not st.session_state.get("seeded"):
        st.session_state["seeded"] = True
        for seed in DEFAULT_SEEDS:
            try:
                entry = build_location_entry(seed)
                st.session_state["checked_locations"].append(entry)
            except Exception:
                continue
        if st.session_state["checked_locations"]:
            st.session_state["active_id"] = st.session_state["checked_locations"][0]["id"]


def export_csv_bytes(entries):
    """Serialize checked locations and predictions as CSV bytes."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "City",
        "District",
        "State",
        "Country",
        "Latitude",
        "Longitude",
        "Temperature_C",
        "Humidity_Pct",
        "Wind_Speed_kmh",
        "Solar_Radiation_Wm2",
        "Heat_Index_C",
        "Thermal_Risk",
        "ML_Predicted_Risk",
        "ML_Score_Pct",
        "Updated",
    ])
    for item in entries:
        w = item["weather"]
        t = item["thermal"]
        p = item["prediction"]
        writer.writerow([
            w["city"],
            w["district"],
            w["state"],
            w["country"],
            w["latitude"],
            w["longitude"],
            w["temperature"],
            w["humidity"],
            w["wind_speed"],
            w["solar_radiation"] if w["solar_radiation"] is not None else "",
            t["heat_index"],
            t["heat_risk"],
            p["predicted_risk"],
            p["model_score_percent"],
            item["updated_full"],
        ])
    return buf.getvalue().encode("utf-8")


def dot_class_for_risk(risk):
    """Map risk tier name to CSS status dot class."""
    return {
        "Low": "hs-dot-low",
        "Moderate": "hs-dot-moderate",
        "High": "hs-dot-high",
        "Very High": "hs-dot-very-high",
    }.get(risk, "hs-dot-moderate")


def semi_gauge_svg(score_percent, risk_label):
    """Render an inline SVG semi-circular arc gauge."""
    clamped = max(0.0, min(100.0, float(score_percent)))
    radius = 84
    arc_len = math.pi * radius
    dash_offset = arc_len * (1.0 - clamped / 100.0)
    safe_risk = html.escape(str(risk_label))

    return (
        f'<svg viewBox="0 0 220 128" width="100%" style="max-width:250px;margin:0 auto;display:block;" '
        f'role="img" aria-label="AI Heat Risk Gauge {clamped:.1f}% {safe_risk} Risk">'
        f'<path d="M 26 106 A {radius} {radius} 0 0 1 194 106" '
        f'fill="none" stroke="#1E2022" stroke-width="18" stroke-linecap="round" />'
        f'<path d="M 26 106 A {radius} {radius} 0 0 1 194 106" '
        f'fill="none" stroke="#FFD44D" stroke-width="18" stroke-linecap="round" '
        f'stroke-dasharray="{arc_len:.2f}" stroke-dashoffset="{dash_offset:.2f}" />'
        f'<text x="110" y="88" text-anchor="middle" fill="#1A1C1E" '
        f'font-size="28" font-weight="600" letter-spacing="-0.02em">{clamped:.1f}%</text>'
        f'<text x="110" y="109" text-anchor="middle" fill="#787B80" '
        f'font-size="12" font-weight="500">{safe_risk} Risk</text>'
        f"</svg>"
    )


def render_locations_panel(entries, active_entry):
    """Render Panel 1: Locations heading, 4-segment summary strip, and cards."""
    st.markdown('<h2 class="hs-panel-title">Locations</h2>', unsafe_allow_html=True)

    total = len(entries) or 1
    counts = {lvl: 0 for lvl in RISK_LEVELS}
    for item in entries:
        risk = item["prediction"]["predicted_risk"]
        if risk in counts:
            counts[risk] += 1

    pcts = {lvl: round((counts[lvl] / total) * 100) for lvl in RISK_LEVELS}

    st.markdown(
        f'<div class="hs-strip">'
        f'<div class="hs-seg hs-seg-low"><span class="hs-seg-val">{pcts["Low"]}%</span><span class="hs-seg-lbl">Low</span></div>'
        f'<div class="hs-seg hs-seg-mod"><span class="hs-seg-val">{pcts["Moderate"]}%</span><span class="hs-seg-lbl">Moderate</span></div>'
        f'<div class="hs-seg hs-seg-high"><span class="hs-seg-val">{pcts["High"]}%</span><span class="hs-seg-lbl">High</span></div>'
        f'<div class="hs-seg hs-seg-vhigh"><span class="hs-seg-val">{pcts["Very High"]}%</span><span class="hs-seg-lbl">Very High</span></div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    risk_filter = st.session_state["risk_filter"]
    visible = (
        entries
        if risk_filter == "All"
        else [e for e in entries if e["prediction"]["predicted_risk"] == risk_filter]
    )

    if not visible:
        st.info(f"No locations match filter: {risk_filter}. Click Filter to cycle.")
        return

    pin_svg = (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s-8-4.5-8-11.8A8 8 0 0 1 12 2a8 8 0 0 1 8 8.2c0 7.3-8 11.8-8 11.8z"/>'
        '<circle cx="12" cy="10" r="3"/></svg>'
    )

    for idx, item in enumerate(visible):
        w = item["weather"]
        t = item["thermal"]
        risk = item["prediction"]["predicted_risk"]
        is_active = active_entry is not None and item["id"] == active_entry["id"]

        city_safe = html.escape(w["city"] or "Unknown")
        sub_parts = [p for p in [w["district"], w["state"], w["country"]] if p]
        sub_safe = html.escape(", ".join(sub_parts[:2]) or "Coordinates")
        risk_safe = html.escape(risk)
        dot_cls = dot_class_for_risk(risk)
        card_cls = "hs-loc-card active" if is_active else "hs-loc-card"
        check_char = "&#10003;" if is_active else ""

        card_html = (
            f'<div class="{card_cls}">'
            f'<div class="hs-loc-top">'
            f'<div class="hs-loc-id">'
            f'<span class="hs-loc-icon">{pin_svg}</span>'
            f'<div style="min-width:0">'
            f'<div class="hs-loc-name">{city_safe}</div>'
            f'<div class="hs-loc-sub">{sub_safe}</div>'
            f"</div></div>"
            f'<span class="hs-status-badge"><span class="hs-dot {dot_cls}"></span>{risk_safe}</span>'
            f"</div>"
            f'<div class="hs-loc-metrics">'
            f'<div><div class="hs-m-lbl">Heat Index</div><div class="hs-m-val">{t["heat_index"]} °C</div></div>'
            f'<div><div class="hs-m-lbl">Humidity</div><div class="hs-m-val">{w["humidity"]}%</div></div>'
            f'<div><div class="hs-m-lbl">Wind Speed</div><div class="hs-m-val">{w["wind_speed"]} km/h</div></div>'
            f"</div>"
            f'<div class="hs-loc-foot">'
            f'<span>Updated {html.escape(item["updated_at"])}</span>'
            f'<span class="hs-check-box">{check_char}</span>'
            f"</div></div>"
        )
        st.markdown(card_html, unsafe_allow_html=True)

        btn_label = "Selected Location" if is_active else f"View {w['city']}"
        if st.button(
            btn_label,
            key=f"loc_select_{item['id']}_{idx}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_id"] = item["id"]
            st.rerun()


def render_thermal_map_panel(active_entry):
    """Render Panel 2: Live weather metric cards, minimalist map, and pinned strip."""
    st.markdown('<h2 class="hs-panel-title">Thermal Map</h2>', unsafe_allow_html=True)

    if active_entry is None:
        st.info("Search and add a location above to view live weather and thermal map.")
        return

    w = active_entry["weather"]
    t = active_entry["thermal"]
    rad_str = "Unavailable" if w["solar_radiation"] is None else f"{w['solar_radiation']} W/m²"

    thermo_svg = (
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M14 4v10.54a4 4 0 1 1-4 0V4a2 2 0 0 1 4 0Z"/></svg>'
    )
    sun_svg = (
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="4"/>'
        '<path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2"/></svg>'
    )

    st.markdown(
        f'<div class="hs-metric-pair">'
        f'<div class="hs-compact-card">'
        f'<div class="hs-cc-head"><span class="hs-cc-icon">{thermo_svg}</span>'
        f'<span class="hs-cc-title">Temperature</span></div>'
        f'<div class="hs-cc-main">{w["temperature"]} °C</div>'
        f'<div class="hs-cc-sub">Heat Index: {t["heat_index"]} °C</div>'
        f"</div>"
        f'<div class="hs-compact-card">'
        f'<div class="hs-cc-head"><span class="hs-cc-icon">{sun_svg}</span>'
        f'<span class="hs-cc-title">Solar &amp; Wind</span></div>'
        f'<div class="hs-cc-main">{rad_str}</div>'
        f'<div class="hs-cc-sub">Wind: {w["wind_speed"]} km/h</div>'
        f"</div></div>",
        unsafe_allow_html=True,
    )

    # Map session header + zoom controls
    mh_col, zm_col, zp_col = st.columns([3.8, 0.65, 0.65])
    with mh_col:
        st.markdown(
            f'<div class="hs-map-header"><span>Map &bull; 2 km Radius</span>'
            f'<span>{st.session_state["map_zoom"]}x</span></div>',
            unsafe_allow_html=True,
        )
    with zm_col:
        if st.button("−", key="zoom_out", use_container_width=True):
            st.session_state["map_zoom"] = max(4, st.session_state["map_zoom"] - 1)
            st.rerun()
    with zp_col:
        if st.button("+", key="zoom_in", use_container_width=True):
            st.session_state["map_zoom"] = min(17, st.session_state["map_zoom"] + 1)
            st.rerun()

    lat = w["latitude"]
    lon = w["longitude"]
    heat_map = folium.Map(
        location=[lat, lon],
        zoom_start=st.session_state["map_zoom"],
        tiles="OpenStreetMap",
        zoom_control=False,
    )

    folium.Circle(
        [lat, lon],
        radius=2000,
        color="#EA580C",
        weight=2,
        fill=True,
        fill_color="#FFD44D",
        fill_opacity=0.28,
        tooltip="2 km surrounding area",
    ).add_to(heat_map)

    pin_html = (
        '<div style="width:28px;height:28px;border-radius:9999px;'
        'background:#1E2022;color:#FFD44D;border:2px solid #FFFFFF;'
        'display:flex;align-items:center;justify-content:center;'
        'font-weight:700;font-size:12px;box-shadow:0 4px 10px rgba(0,0,0,0.25);">'
        "1</div>"
    )
    folium.Marker(
        [lat, lon],
        popup=f"{w['city']}, {w['country']}",
        tooltip=w["city"],
        icon=folium.DivIcon(
            html=pin_html,
            icon_size=(28, 28),
            icon_anchor=(14, 14),
        ),
    ).add_to(heat_map)

    st_folium(
        heat_map,
        height=310,
        use_container_width=True,
        key=f"map_{active_entry['id']}_{st.session_state['map_zoom']}",
    )

    city_safe = html.escape(w["city"] or "Unknown")
    region_parts = [p for p in [w["state"], w["country"]] if p]
    region_safe = html.escape(", ".join(region_parts) or "Location")
    coords_safe = f"{lat:.4f}, {lon:.4f}"
    ts_safe = html.escape(active_entry["updated_full"])

    st.markdown(
        f'<div class="hs-map-strip">'
        f'<div class="hs-map-strip-top">'
        f'<div class="hs-map-strip-left">'
        f'<span class="hs-map-pin-badge">1</span>'
        f'<div style="min-width:0">'
        f'<div class="hs-loc-name">{city_safe}</div>'
        f'<div class="hs-loc-sub">{coords_safe}</div>'
        f"</div></div>"
        f'<span style="color:#787B80;font-weight:700;font-size:1rem;">&#8942;</span>'
        f"</div>"
        f'<div class="hs-dotted-div"></div>'
        f'<div class="hs-map-strip-foot">'
        f"<span>{region_safe}</span><span>{ts_safe}</span>"
        f"</div></div>",
        unsafe_allow_html=True,
    )


def render_risk_advisory_panel(entries, active_entry):
    """Render Panel 3: Semi-circular arc gauge + dark charcoal advisory/history drawer."""
    st.markdown('<h2 class="hs-panel-title">Risk Status</h2>', unsafe_allow_html=True)

    if active_entry is None:
        st.info("Select or search a location to view AI Heat Risk Status.")
        return

    pred = active_entry["prediction"]
    risk = pred["predicted_risk"]
    score = pred["model_score_percent"]

    st.markdown(
        f'<div class="hs-gauge-card">'
        f'<h3 class="hs-gauge-title">Heat Risk Status</h3>'
        f"{semi_gauge_svg(score, risk)}"
        f'<p class="hs-gauge-caption">'
        f"Experimental synthetic-data ML score &bull; WBGT and UTCI pending"
        f"</p></div>",
        unsafe_allow_html=True,
    )

    advisory = html.escape(generate_alert(risk))
    is_severe = risk in ("High", "Very High")
    adv_cls = "hs-advisory-box severe" if is_severe else "hs-advisory-box"

    thermo_dark_svg = (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M14 4v10.54a4 4 0 1 1-4 0V4a2 2 0 0 1 4 0Z"/></svg>'
    )

    history_rows = []
    for item in entries[:5]:
        iw = item["weather"]
        irisk = html.escape(item["prediction"]["predicted_risk"])
        icity = html.escape(iw["city"] or "Unknown")
        iregion = html.escape(", ".join(p for p in [iw["state"], iw["country"]] if p) or "Region")
        itime = html.escape(item["updated_at"])
        history_rows.append(
            f'<div class="hs-hist-item">'
            f'<div class="hs-hist-left">'
            f'<span class="hs-hist-icon">{thermo_dark_svg}</span>'
            f'<div style="min-width:0">'
            f'<div class="hs-hist-city">{icity}</div>'
            f'<div class="hs-hist-time">Updated {itime}</div>'
            f"</div></div>"
            f'<div class="hs-hist-right">'
            f'<div class="hs-hist-risk">{irisk}</div>'
            f'<div class="hs-hist-region">{iregion}</div>'
            f"</div></div>"
        )

    st.markdown(
        f'<div class="hs-dark-drawer">'
        f'<div class="hs-dark-head">'
        f'<span class="hs-dark-title">Advisory &amp; History</span>'
        f'<span class="hs-dark-count">{len(entries)}/8</span>'
        f"</div>"
        f'<div class="{adv_cls}">'
        f'<div class="hs-advisory-lbl">Public Safety Advisory &bull; {html.escape(risk)}</div>'
        f'<div class="hs-advisory-txt">{advisory}</div>'
        f"</div>"
        f'{"".join(history_rows)}'
        f"</div>",
        unsafe_allow_html=True,
    )


# ---- App Boot ----
st.set_page_config(
    page_title="HeatShield AI",
    page_icon="🌡️",
    layout="wide",
)

load_styles()
ensure_model_loaded()
init_session_state()

entries = st.session_state["checked_locations"]
active_id = st.session_state["active_id"]
active_entry = next((e for e in entries if e["id"] == active_id), entries[0] if entries else None)

# Top Brand & Live Indicator Pill
st.markdown(
    '<div class="hs-topbar-wrap">'
    '<div class="hs-brand-group">'
    '<span class="hs-brand-mark">HS</span>'
    '<span class="hs-brand-name">HeatShield AI</span>'
    "</div>"
    '<span class="hs-live-pill"><span class="hs-live-dot"></span>'
    "Live Weather &bull; Experimental Synthetic-Data ML</span>"
    "</div>",
    unsafe_allow_html=True,
)

# Top Utility Controls Bar (Row 1: Search & Actions, Row 2: View Tabs & Export)
search_cols = st.columns([0.48, 3.3, 0.95, 0.48, 1.15])

with search_cols[0]:
    if st.button("←", key="nav_reset", help="Reset view & filters", use_container_width=True):
        st.session_state["active_view"] = "All"
        st.session_state["risk_filter"] = "All"
        st.session_state["search_matches"] = []
        st.session_state["show_quick_add"] = False
        st.rerun()

with search_cols[1]:
    query = st.text_input(
        "Search city, state, district, town or village",
        placeholder="Search city, state, district, town or village...",
        label_visibility="collapsed",
        key="location_query",
    )

with search_cols[2]:
    if st.button("Search", key="btn_search", type="primary", use_container_width=True):
        if len(query.strip()) < 2:
            st.warning("Enter at least 2 characters to search.")
        else:
            try:
                matches = search_locations(query.strip())
                st.session_state["search_matches"] = matches
                st.session_state["show_quick_add"] = True
                if not matches:
                    st.warning("No matching geographic locations found.")
            except Exception as err:
                st.error(f"Location search failed: {err}")

with search_cols[3]:
    if st.button("+", key="btn_plus", help="Quick add location", use_container_width=True):
        st.session_state["show_quick_add"] = not st.session_state["show_quick_add"]
        st.rerun()

with search_cols[4]:
    filter_cycle = ["All"] + RISK_LEVELS
    curr_f = st.session_state["risk_filter"]
    filter_btn_label = "Filter" if curr_f == "All" else f"Filter: {curr_f}"
    if st.button(filter_btn_label, key="btn_filter", use_container_width=True):
        next_idx = (filter_cycle.index(curr_f) + 1) % len(filter_cycle)
        st.session_state["risk_filter"] = filter_cycle[next_idx]
        st.rerun()

tab_cols = st.columns([1.05, 1.05, 1.05, 1.05, 1.8])
view_defs = [
    ("All Panels", "All", tab_cols[0]),
    ("Locations", "Locations", tab_cols[1]),
    ("Thermal Map", "Thermal Map", tab_cols[2]),
    ("AI Advisory", "AI Advisory", tab_cols[3]),
]
for btn_label, view_key, col in view_defs:
    with col:
        is_tab_active = st.session_state["active_view"] == view_key
        if st.button(
            btn_label,
            key=f"tab_{view_key}",
            type="primary" if is_tab_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_view"] = view_key
            st.rerun()

with tab_cols[4]:
    exp_spacer, exp_btn = st.columns([1.0, 1.1])
    with exp_btn:
        st.download_button(
            "Export CSV",
            data=export_csv_bytes(entries),
            file_name="heatshield_locations.csv",
            mime="text/csv",
            use_container_width=True,
        )

# Search Results Picker (when search triggered or + toggled)
matches = st.session_state.get("search_matches", [])
if st.session_state.get("show_quick_add"):
    if matches:
        opts = [
            (
                f"{p['name']}, "
                f"{p['district'] + ', ' if p['district'] else ''}"
                f"{p['state'] + ', ' if p['state'] else ''}"
                f"{p['country']} ({p['latitude']:.4f}, {p['longitude']:.4f})"
            )
            for p in matches
        ]
        sc1, sc2 = st.columns([4, 1.2])
        with sc1:
            sel_idx = st.selectbox(
                "Select geographic match",
                range(len(opts)),
                format_func=lambda i: opts[i],
                label_visibility="collapsed",
            )
        with sc2:
            if st.button("Add Location", key="btn_add_match", type="primary", use_container_width=True):
                try:
                    new_entry = build_location_entry(matches[sel_idx])
                    upsert_location_entry(new_entry)
                    st.session_state["show_quick_add"] = False
                    st.rerun()
                except Exception as err:
                    st.error(f"Weather retrieval failed: {err}")
    else:
        st.info("Type a city, state, district, town or village in the search bar and click Search.")

# 3-Panel Bento Grid (or focused single-panel view via top pill tabs)
active_view = st.session_state["active_view"]

if active_view == "All":
    col_left, col_mid, col_right = st.columns([1.05, 1.12, 1.0], gap="medium")
    with col_left:
        render_locations_panel(entries, active_entry)
    with col_mid:
        render_thermal_map_panel(active_entry)
    with col_right:
        render_risk_advisory_panel(entries, active_entry)
elif active_view == "Locations":
    render_locations_panel(entries, active_entry)
elif active_view == "Thermal Map":
    render_thermal_map_panel(active_entry)
else:
    render_risk_advisory_panel(entries, active_entry)

st.markdown(
    '<div class="hs-footer">HeatShield AI &bull; Hackathon Prototype 2026 &bull; '
    "Experimental synthetic-data model score, not a real-world health-risk probability.</div>",
    unsafe_allow_html=True,
)
