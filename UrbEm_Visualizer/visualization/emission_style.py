from __future__ import annotations

EPS = 0.01

BACKGROUND_THRESHOLD = {
    "NOx": 1.0,
    "NMVOC": 0.5,
    "CO": 1.0,
    "SO2": 0.1,
    "NH3": 0.2,
    "PM10": 0.3,
    "PM25": 0.2,
}

COLORMAP = {
    "NOx": "YlOrRd",
    "NMVOC": "YlGn",
    "CO": "Oranges",
    "SO2": "PuRd",
    "NH3": "BuGn",
    "PM10": "Greys",
    "PM25": "RdPu",
}


# Classed scheme: fixed brackets expressed in tonnes/yr/cell, last class open-ended.
KG_PER_TONNE = 1000.0
CLASS_EDGES_T = [5.0, 10.0, 15.0, 20.0, 30.0, 50.0]
CLASS_LABELS = ["0-5", "5-10", "10-15", "15-20", "20-30", "30-50", "50+"]

CLASS_COLORS = {
    "NOx": ["#fff3b0", "#fdbe6f", "#f4726b", "#ea77b5", "#9b4bb5", "#4a1361", "#000000"],
    "NMVOC": ["#f2f7b0", "#b8e08a", "#5cb85c", "#1f8a70", "#14615c", "#0b2f4a", "#000000"],
    "CO": ["#fff0d6", "#ffcf8f", "#ff9f40", "#e2711d", "#96451a", "#4d2411", "#000000"],
    "SO2": ["#fde0ef", "#f9a8d4", "#e23fa0", "#a4249c", "#6a1163", "#33063a", "#000000"],
    "NH3": ["#d9f5e6", "#8fdcc4", "#34a894", "#1c7466", "#0d4a47", "#062622", "#000000"],
    "PM10": ["#f0f0f0", "#d0d0d0", "#a8a8a8", "#7d7d7d", "#555555", "#2e2e2e", "#000000"],
    "PM25": ["#fde7ef", "#fbb4c4", "#f2658f", "#cd2a72", "#8c1a6b", "#4a0d47", "#000000"],
}


def pollutant_key(pollutant: str) -> str:
    p = str(pollutant).strip()
    if p in ("PM2.5", "PM2_5", "pm2_5"):
        return "PM25"
    return p


def threshold_for(pollutant: str) -> float:
    return float(BACKGROUND_THRESHOLD[pollutant_key(pollutant)])


def default_threshold(pollutant: str) -> float:
    return threshold_for(pollutant)


def colormap_for(pollutant: str) -> str:
    return COLORMAP[pollutant_key(pollutant)]


def class_colors_for(pollutant: str) -> list[str]:
    return CLASS_COLORS[pollutant_key(pollutant)]
