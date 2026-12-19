"""Live keyless geocoding, built-in places and the offline WSR-88D site table.

Search uses the Open-Meteo Geocoding API first, with Nominatim as a fallback
and zippopotam.us for US ZIP codes. Results are cached locally in MistCache.
The NEXRAD site table is bundled offline; nearest_radar_sites() needs no network.
"""
from __future__ import annotations

import math
import os
import re
import time
import unicodedata
from typing import Any

import requests

from ..contracts import Place, RadarSite, SavedLocation
from ..util import haversine_km, stable_id, utcnow
from .cache import MistCache

DEFAULT_USER_AGENT = "MIST-weather/0.2 (desktop weather workstation; local user)"
GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
ZIP_URL = "https://api.zippopotam.us/us/{zip}"


class GeocodeError(Exception):
    """Geocoding failed or returned no usable place."""


# Real U.S. places kept for backward compatibility. These are live locations,
# never fixture-backed sample places.
PLACES: list[Place] = [
    Place("denver-co", "Denver", "CO", 39.7392, -104.9903, "America/Denver"),
    Place("seattle-wa", "Seattle", "WA", 47.6062, -122.3321, "America/Los_Angeles"),
    Place("miami-fl", "Miami", "FL", 25.7617, -80.1918, "America/New_York"),
    Place("new-york-ny", "New York", "NY", 40.7128, -74.0060, "America/New_York"),
    Place("moore-ok", "Moore", "OK", 35.3395, -97.4867, "America/Chicago"),
]

# A deliberately fictional, fixture-backed city. It is never a live location.
SAMPLE_PLACE = Place(
    id="sample-cedar-valley",
    name="Cedar Valley",
    region="CO",
    lat=39.5500,
    lon=-105.2500,
    timezone="America/Denver",
    kind="sample",
    sample=True,
)

ALL_PLACES: list[Place] = PLACES + [SAMPLE_PLACE]
_BY_ID = {p.id: p for p in ALL_PLACES}


# ---- Offline WSR-88D NEXRAD site table ------------------------------------
# (station_id, name, lat, lon, elevation_m, state). Approximate site reference
# coordinates; good enough to choose the nearest radar for a live location.
_SITE_ROWS: list[tuple[str, str, float, float, float, str]] = [
    ("KABR", "Aberdeen", 45.456, -98.413, 397, "SD"),
    ("KABX", "Albuquerque", 35.150, -106.824, 1790, "NM"),
    ("KAKQ", "Wakefield", 36.984, -77.008, 34, "VA"),
    ("KALY", "Albany", 42.691, -73.831, 79, "NY"),
    ("KAMA", "Amarillo", 35.233, -101.709, 1094, "TX"),
    ("KAMX", "Miami", 25.611, -80.413, 8, "FL"),
    ("KAPX", "Gaylord", 44.907, -84.720, 387, "MI"),
    ("KARX", "La Crosse", 43.823, -91.191, 392, "WI"),
    ("KATX", "Seattle/Tacoma", 48.195, -122.496, 151, "WA"),
    ("KBBX", "Beale AFB", 39.496, -121.632, 40, "CA"),
    ("KBGM", "Binghamton", 42.200, -75.985, 500, "NY"),
    ("KBHX", "Eureka", 40.498, -124.292, 640, "CA"),
    ("KBIS", "Bismarck", 46.771, -100.760, 510, "ND"),
    ("KBLX", "Billings", 45.854, -108.607, 1100, "MT"),
    ("KBMX", "Birmingham", 33.172, -86.770, 200, "AL"),
    ("KBOX", "Boston", 42.364, -71.002, 40, "MA"),
    ("KBRO", "Brownsville", 25.916, -97.418, 7, "TX"),
    ("KBUF", "Buffalo", 43.019, -78.737, 211, "NY"),
    ("KCAE", "Columbia", 33.949, -81.118, 145, "SC"),
    ("KCBX", "Boise", 43.490, -116.236, 900, "ID"),
    ("KCCX", "State College", 40.923, -78.004, 733, "PA"),
    ("KCLE", "Cleveland", 41.413, -81.860, 240, "OH"),
    ("KCLX", "Charleston", 32.656, -81.042, 40, "SC"),
    ("KCRP", "Corpus Christi", 27.784, -97.511, 15, "TX"),
    ("KCXX", "Burlington", 44.511, -73.166, 120, "VT"),
    ("KCYS", "Cheyenne", 41.152, -104.806, 1860, "WY"),
    ("KDAX", "Sacramento", 38.501, -121.677, 30, "CA"),
    ("KDDC", "Dodge City", 37.761, -99.969, 790, "KS"),
    ("KDFX", "Laughlin AFB", 29.273, -100.280, 350, "TX"),
    ("KDGX", "Jackson", 32.280, -89.984, 99, "MS"),
    ("KDIX", "Philadelphia", 39.947, -74.411, 40, "NJ"),
    ("KDLH", "Duluth", 46.837, -92.210, 430, "MN"),
    ("KDMX", "Des Moines", 41.731, -93.723, 300, "IA"),
    ("KDOX", "Dover", 38.826, -75.440, 15, "DE"),
    ("KDTX", "Detroit", 42.700, -83.472, 300, "MI"),
    ("KDVN", "Davenport", 41.612, -90.581, 230, "IA"),
    ("KEAX", "Kansas City", 38.810, -94.264, 313, "MO"),
    ("KEMX", "Tucson", 31.894, -110.630, 1200, "AZ"),
    ("KENX", "Albany", 42.586, -74.064, 550, "NY"),
    ("KEOX", "Fort Rucker", 31.460, -85.459, 143, "AL"),
    ("KEPZ", "El Paso", 31.873, -106.698, 1250, "NM"),
    ("KESX", "Las Vegas", 35.701, -114.891, 1100, "NV"),
    ("KEVX", "Eglin AFB", 30.565, -85.922, 44, "FL"),
    ("KEWX", "Austin/San Antonio", 29.704, -98.029, 190, "TX"),
    ("KEYX", "Edwards AFB", 35.098, -117.561, 840, "CA"),
    ("KFCX", "Roanoke", 37.024, -80.274, 811, "VA"),
    ("KFDR", "Frederick", 34.362, -98.976, 350, "OK"),
    ("KFDX", "Cannon AFB", 34.635, -103.620, 1430, "NM"),
    ("KFFC", "Atlanta", 33.364, -84.566, 262, "GA"),
    ("KFSD", "Sioux Falls", 43.588, -96.729, 490, "SD"),
    ("KFSX", "Flagstaff", 34.574, -111.198, 2150, "AZ"),
    ("KFTG", "Denver", 39.786, -104.546, 1670, "CO"),
    ("KFWS", "Dallas/Fort Worth", 32.573, -97.303, 210, "TX"),
    ("KGGW", "Glasgow", 48.206, -106.625, 700, "MT"),
    ("KGJX", "Grand Junction", 39.062, -108.214, 3000, "CO"),
    ("KGLD", "Goodland", 39.367, -101.700, 1130, "KS"),
    ("KGRB", "Green Bay", 44.498, -88.111, 220, "WI"),
    ("KGRK", "Fort Hood", 30.722, -97.383, 200, "TX"),
    ("KGRR", "Grand Rapids", 42.894, -85.545, 250, "MI"),
    ("KGSP", "Greer", 34.883, -82.220, 310, "SC"),
    ("KGWX", "Columbus AFB", 33.896, -88.329, 145, "MS"),
    ("KGYX", "Portland", 43.891, -70.256, 140, "ME"),
    ("KHDX", "Holloman AFB", 33.076, -106.123, 1300, "NM"),
    ("KHGX", "Houston/Galveston", 29.472, -95.079, 10, "TX"),
    ("KHNX", "Hanford", 36.314, -119.632, 100, "CA"),
    ("KHPX", "Fort Campbell", 36.737, -87.285, 200, "KY"),
    ("KHTX", "Huntsville", 34.931, -86.084, 539, "TN"),
    ("KICT", "Wichita", 37.655, -97.443, 420, "KS"),
    ("KILN", "Wilmington", 39.420, -83.821, 330, "OH"),
    ("KILX", "Lincoln", 40.151, -89.337, 180, "IL"),
    ("KIND", "Indianapolis", 39.708, -86.280, 240, "IN"),
    ("KINX", "Tulsa", 36.175, -95.565, 210, "OK"),
    ("KIWA", "Phoenix", 33.289, -111.670, 380, "AZ"),
    ("KIWX", "Northern Indiana", 41.359, -85.700, 290, "IN"),
    ("KJAX", "Jacksonville", 30.485, -81.702, 31, "FL"),
    ("KJGX", "Robins AFB", 32.675, -83.351, 109, "GA"),
    ("KJKL", "Jackson", 37.591, -83.313, 420, "KY"),
    ("KLBB", "Lubbock", 33.654, -101.814, 990, "TX"),
    ("KLCH", "Lake Charles", 30.125, -93.216, 10, "LA"),
    ("KLIX", "New Orleans/Slidell", 30.337, -89.825, 12, "LA"),
    ("KLNX", "North Platte", 41.958, -100.576, 900, "NE"),
    ("KLOT", "Chicago", 41.604, -88.084, 207, "IL"),
    ("KLRX", "Elko", 40.740, -116.770, 1600, "NV"),
    ("KLSX", "St. Louis", 38.698, -90.683, 186, "MO"),
    ("KLTX", "Wilmington", 33.989, -78.429, 20, "NC"),
    ("KLVX", "Louisville", 37.975, -85.944, 220, "KY"),
    ("KLWX", "Sterling", 38.976, -77.487, 100, "VA"),
    ("KLZK", "Little Rock", 34.836, -92.262, 170, "AR"),
    ("KMAF", "Midland/Odessa", 31.943, -102.189, 870, "TX"),
    ("KMAX", "Medford", 42.081, -122.717, 2000, "OR"),
    ("KMBX", "Minot AFB", 48.392, -100.864, 500, "ND"),
    ("KMHX", "Morehead City", 34.776, -76.876, 11, "NC"),
    ("KMKX", "Milwaukee", 42.968, -88.550, 300, "WI"),
    ("KMLB", "Melbourne", 28.113, -80.654, 11, "FL"),
    ("KMOB", "Mobile", 30.679, -88.239, 66, "AL"),
    ("KMPX", "Minneapolis", 44.849, -93.566, 290, "MN"),
    ("KMQT", "Marquette", 46.531, -87.548, 430, "MI"),
    ("KMRX", "Knoxville", 36.169, -83.402, 407, "TN"),
    ("KMSX", "Missoula", 46.950, -113.996, 1100, "MT"),
    ("KMUX", "San Francisco Bay", 37.155, -121.898, 1050, "CA"),
    ("KMVX", "Grand Forks", 47.528, -97.326, 300, "ND"),
    ("KNKX", "San Diego", 32.919, -117.042, 300, "CA"),
    ("KOAX", "Omaha", 41.320, -96.367, 350, "NE"),
    ("KOHX", "Nashville", 36.247, -86.563, 180, "TN"),
    ("KOKX", "New York City", 40.865, -72.864, 26, "NY"),
    ("KOTX", "Spokane", 47.680, -117.626, 730, "WA"),
    ("KPAH", "Paducah", 37.068, -88.772, 118, "KY"),
    ("KPBZ", "Pittsburgh", 40.532, -80.218, 360, "PA"),
    ("KPDT", "Pendleton", 45.690, -118.853, 460, "OR"),
    ("KPIH", "Pocatello", 42.870, -112.550, 1450, "ID"),
    ("KPOE", "Fort Polk", 31.155, -92.976, 100, "LA"),
    ("KPUX", "Pueblo", 38.460, -104.181, 1710, "CO"),
    ("KRAX", "Raleigh/Durham", 35.665, -78.490, 106, "NC"),
    ("KRGX", "Reno", 39.755, -119.462, 1600, "NV"),
    ("KRIW", "Riverton", 43.066, -108.477, 1700, "WY"),
    ("KRLX", "Charleston", 38.311, -81.723, 330, "WV"),
    ("KRTX", "Portland", 45.715, -122.965, 500, "OR"),
    ("KSFX", "Pocatello", 43.106, -112.686, 1450, "ID"),
    ("KSGF", "Springfield", 37.235, -93.400, 390, "MO"),
    ("KSHV", "Shreveport", 32.451, -93.841, 50, "LA"),
    ("KSJT", "San Angelo", 31.371, -100.492, 580, "TX"),
    ("KSOX", "Santa Ana Mountains", 33.817, -117.636, 700, "CA"),
    ("KSRX", "Fort Smith", 35.291, -94.362, 150, "AR"),
    ("KTBW", "Tampa Bay", 27.706, -82.402, 38, "FL"),
    ("KTFX", "Great Falls", 47.460, -111.385, 1130, "MT"),
    ("KTLH", "Tallahassee", 30.397, -84.329, 60, "FL"),
    ("KTLX", "Oklahoma City/Twin Lakes", 35.333, -97.278, 369, "OK"),
    ("KTWX", "Topeka", 38.997, -96.232, 380, "KS"),
    ("KTYX", "Montague", 43.756, -75.680, 560, "NY"),
    ("KUDX", "Rapid City", 44.125, -102.830, 900, "SD"),
    ("KUEX", "Hastings", 40.321, -98.442, 626, "NE"),
    ("KVAX", "Valdosta", 30.890, -83.002, 70, "GA"),
    ("KVBX", "Vandenberg AFB", 34.838, -120.397, 380, "CA"),
    ("KVNX", "Vance AFB", 36.741, -98.128, 370, "OK"),
    ("KVTX", "Los Angeles", 34.412, -119.179, 800, "CA"),
    ("KLSX", "St. Louis", 38.698, -90.683, 186, "MO"),
    ("KPAH", "Paducah", 37.068, -88.772, 118, "KY"),
    ("KAMX", "Miami", 25.611, -80.413, 8, "FL"),
    ("KATX", "Seattle/Tacoma", 48.195, -122.496, 151, "WA"),
    ("KFTG", "Denver", 39.786, -104.546, 1670, "CO"),
    ("KTLX", "Oklahoma City/Twin Lakes", 35.333, -97.278, 369, "OK"),
    ("KFFC", "Atlanta", 33.364, -84.566, 262, "GA"),
    ("KJGX", "Robins AFB", 32.675, -83.351, 109, "GA"),
    ("KLOT", "Chicago", 41.604, -88.084, 207, "IL"),
    ("KOKX", "New York City", 40.865, -72.864, 26, "NY"),
    ("KRAX", "Raleigh/Durham", 35.665, -78.490, 106, "NC"),
    ("KDGX", "Jackson", 32.280, -89.984, 99, "MS"),
    ("KGWX", "Columbus AFB", 33.896, -88.329, 145, "MS"),
    ("KPAH", "Paducah", 37.068, -88.772, 118, "KY"),
    ("KLSX", "St. Louis", 38.698, -90.683, 186, "MO"),
    ("KDVN", "Davenport", 41.612, -90.581, 230, "IA"),
    ("KUEX", "Hastings", 40.321, -98.442, 626, "NE"),
    ("KGLD", "Goodland", 39.367, -101.700, 1130, "KS"),
    ("KPUX", "Pueblo", 38.460, -104.181, 1710, "CO"),
    ("KIWX", "Northern Indiana", 41.359, -85.700, 290, "IN"),
    ("KGRR", "Grand Rapids", 42.894, -85.545, 250, "MI"),
    ("KAPX", "Gaylord", 44.907, -84.720, 387, "MI"),
    ("KBUF", "Buffalo", 43.019, -78.737, 211, "NY"),
    ("KCCX", "State College", 40.923, -78.004, 733, "PA"),
    ("KPBZ", "Pittsburgh", 40.532, -80.218, 360, "PA"),
    ("KRLX", "Charleston", 38.311, -81.723, 330, "WV"),
    ("KFCX", "Roanoke", 37.024, -80.274, 811, "VA"),
    ("KAKQ", "Wakefield", 36.984, -77.008, 34, "VA"),
    ("KMHX", "Morehead City", 34.776, -76.876, 11, "NC"),
    ("KCAE", "Columbia", 33.949, -81.118, 145, "SC"),
    ("KJAX", "Jacksonville", 30.485, -81.702, 31, "FL"),
    ("KTBW", "Tampa Bay", 27.706, -82.402, 38, "FL"),
    ("KAMX", "Miami", 25.611, -80.413, 8, "FL"),
    ("KMLB", "Melbourne", 28.113, -80.654, 11, "FL"),
    ("KEVX", "Eglin AFB", 30.565, -85.922, 44, "FL"),
    ("KLIX", "New Orleans/Slidell", 30.337, -89.825, 12, "LA"),
    ("KMOB", "Mobile", 30.679, -88.239, 66, "AL"),
    ("KEOX", "Fort Rucker", 31.460, -85.459, 143, "AL"),
    ("KBMX", "Birmingham", 33.172, -86.770, 200, "AL"),
    ("KHTX", "Huntsville", 34.931, -86.084, 539, "TN"),
    ("KMRX", "Knoxville", 36.169, -83.402, 407, "TN"),
    ("KOHX", "Nashville", 36.247, -86.563, 180, "TN"),
    ("KSGF", "Springfield", 37.235, -93.400, 390, "MO"),
    ("KEAX", "Kansas City", 38.810, -94.264, 313, "MO"),
    ("KOAX", "Omaha", 41.320, -96.367, 350, "NE"),
    ("KDMX", "Des Moines", 41.731, -93.723, 300, "IA"),
    ("KARX", "La Crosse", 43.823, -91.191, 392, "WI"),
    ("KMKX", "Milwaukee", 42.968, -88.550, 300, "WI"),
    ("KMPX", "Minneapolis", 44.849, -93.566, 290, "MN"),
    ("KDLH", "Duluth", 46.837, -92.210, 430, "MN"),
    ("KBIS", "Bismarck", 46.771, -100.760, 510, "ND"),
    ("KMVX", "Grand Forks", 47.528, -97.326, 300, "ND"),
    ("KABR", "Aberdeen", 45.456, -98.413, 397, "SD"),
    ("KFSD", "Sioux Falls", 43.588, -96.729, 490, "SD"),
    ("KUDX", "Rapid City", 44.125, -102.830, 900, "SD"),
    ("KCYS", "Cheyenne", 41.152, -104.806, 1860, "WY"),
    ("KLNX", "North Platte", 41.958, -100.576, 900, "NE"),
    ("KPSX", "Palacios", 28.436, -96.355, 10, "TX"),
    ("KCRP", "Corpus Christi", 27.784, -97.511, 15, "TX"),
    ("KEWX", "Austin/San Antonio", 29.704, -98.029, 190, "TX"),
    ("KHGX", "Houston/Galveston", 29.472, -95.079, 10, "TX"),
    ("KMAF", "Midland/Odessa", 31.943, -102.189, 870, "TX"),
    ("KLBB", "Lubbock", 33.654, -101.814, 990, "TX"),
    ("KFWS", "Dallas/Fort Worth", 32.573, -97.303, 210, "TX"),
    ("KSHV", "Shreveport", 32.451, -93.841, 50, "LA"),
    ("KLCH", "Lake Charles", 30.125, -93.216, 10, "LA"),
    ("KLVX", "Louisville", 37.975, -85.944, 220, "KY"),
    # Alaska, Hawaii, Puerto Rico and Guam
    ("PAEC", "Bethel", 60.792, -161.874, 50, "AK"),
    ("PACG", "Sitka", 57.052, -135.327, 100, "AK"),
    ("PAHG", "Anchorage", 60.726, -151.351, 60, "AK"),
    ("PAIH", "Middleton Island", 59.461, -146.384, 50, "AK"),
    ("PAKC", "King Salmon", 58.679, -156.628, 30, "AK"),
    ("PAPD", "Fairbanks", 65.035, -147.501, 250, "AK"),
    ("PHKI", "Kauai", 21.894, -159.552, 60, "HI"),
    ("PHKM", "Kohala", 20.125, -155.778, 1100, "HI"),
    ("PHMO", "Molokai", 21.133, -157.180, 400, "HI"),
    ("PHWA", "Hawaii", 19.095, -155.568, 120, "HI"),
    ("TJUA", "San Juan", 18.116, -66.078, 800, "PR"),
    ("PGUA", "Guam", 13.455, 144.811, 80, "GU"),
]

# Deduplicate by station_id while preserving the table order.
_SITES: list[RadarSite] = []
_seen_sites: set[str] = set()
for _sid, _name, _lat, _lon, _elev, _state in _SITE_ROWS:
    if _sid in _seen_sites:
        continue
    _seen_sites.add(_sid)
    _SITES.append(RadarSite(_sid, _name, _lat, _lon, _elev, _state))
RADAR_SITES: dict[str, RadarSite] = {s.station_id: s for s in _SITES}


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial great-circle bearing in degrees clockwise from true north."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def nearest_radar_sites(lat: float, lon: float, limit: int = 3) -> list[RadarSite]:
    """Return the nearest WSR-88D sites with haversine distance and bearing."""
    scored: list[RadarSite] = []
    for site in _SITES:
        dist = haversine_km(lat, lon, site.lat, site.lon)
        bearing = bearing_deg(lat, lon, site.lat, site.lon)
        scored.append(RadarSite(
            station_id=site.station_id, name=site.name, lat=site.lat, lon=site.lon,
            elevation_m=site.elevation_m, state=site.state, distance_km=round(dist, 1),
            bearing_deg=round(bearing, 1),
        ))
    scored.sort(key=lambda s: (s.distance_km if s.distance_km is not None else 1e9, s.station_id))
    return scored[:max(1, int(limit))]


# ---- US state/timezone helpers --------------------------------------------
_STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa",
    "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi",
    "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire",
    "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York", "NC": "North Carolina",
    "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee",
    "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming", "DC": "District of Columbia",
    "PR": "Puerto Rico", "VI": "U.S. Virgin Islands", "GU": "Guam",
}
_NAME_TO_ABBR = {v.lower(): k for k, v in _STATE_NAMES.items()}
_STATE_TZ = {
    "CT": "America/New_York", "DE": "America/New_York", "DC": "America/New_York",
    "FL": "America/New_York", "GA": "America/New_York", "IN": "America/Indiana/Indianapolis",
    "KY": "America/New_York", "ME": "America/New_York", "MD": "America/New_York",
    "MA": "America/New_York", "MI": "America/Detroit", "NH": "America/New_York",
    "NJ": "America/New_York", "NY": "America/New_York", "NC": "America/New_York",
    "OH": "America/New_York", "PA": "America/New_York", "RI": "America/New_York",
    "SC": "America/New_York", "VT": "America/New_York", "VA": "America/New_York",
    "WV": "America/New_York", "PR": "America/Puerto_Rico", "VI": "America/St_Thomas",
    "AL": "America/Chicago", "AR": "America/Chicago", "IL": "America/Chicago",
    "IA": "America/Chicago", "KS": "America/Chicago", "LA": "America/Chicago",
    "MN": "America/Chicago", "MS": "America/Chicago", "MO": "America/Chicago",
    "NE": "America/Chicago", "ND": "America/Chicago", "OK": "America/Chicago",
    "SD": "America/Chicago", "TN": "America/Chicago", "TX": "America/Chicago",
    "WI": "America/Chicago", "AZ": "America/Phoenix", "CO": "America/Denver",
    "ID": "America/Boise", "MT": "America/Denver", "NM": "America/Denver",
    "UT": "America/Denver", "WY": "America/Denver", "CA": "America/Los_Angeles",
    "NV": "America/Los_Angeles", "OR": "America/Los_Angeles", "WA": "America/Los_Angeles",
    "AK": "America/Anchorage", "HI": "Pacific/Honolulu", "GU": "Pacific/Guam",
}


def _state_abbr(value: str | None) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    upper = text.upper()
    if upper in _STATE_NAMES:
        return upper
    if upper.startswith("US-") and upper[3:] in _STATE_NAMES:
        return upper[3:]
    return _NAME_TO_ABBR.get(text.lower(), text if len(text) == 2 else "")


def _timezone_for_region(region: str, country: str = "US") -> str:
    abbr = _state_abbr(region)
    if abbr in _STATE_TZ:
        return _STATE_TZ[abbr]
    return "UTC" if country not in {"US", "USA", "United States"} else "America/Chicago"


def _user_agent() -> str:
    return os.environ.get("MIST_WEATHER_USER_AGENT") or DEFAULT_USER_AGENT


def _headers() -> dict[str, str]:
    return {"User-Agent": _user_agent(), "Accept": "application/json"}


def _slug(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    out = re.sub(r"[^a-zA-Z0-9]+", "-", norm).strip("-").lower()
    return out or "place"


def _location_id(name: str, region: str, lat: float, lon: float) -> str:
    slug = _slug(name)
    reg = _slug(region)
    if slug and reg:
        candidate = f"{slug}-{reg}"
    elif slug:
        candidate = slug
    else:
        candidate = f"loc-{lat:.4f}-{lon:.4f}"
    # If a well-known built-in place matches, reuse its stable ID.
    for p in PLACES:
        if p.id == candidate:
            return candidate
    return candidate


def _finish_location(name: str, region: str, lat: float, lon: float, timezone_name: str,
                     *, zip_code: str = "", ident: str | None = None) -> SavedLocation:
    loc_id = ident or _location_id(name, region, lat, lon)
    return SavedLocation(
        id=loc_id, name=name.strip(), region=region.strip().upper() if len(region.strip()) == 2 else region.strip(),
        lat=float(lat), lon=float(lon), timezone=timezone_name or "",
        nearest_radars=nearest_radar_sites(float(lat), float(lon), limit=3), zip_code=zip_code,
    )


def _location_to_dict(loc: SavedLocation) -> dict[str, Any]:
    return {
        "id": loc.id, "name": loc.name, "region": loc.region, "lat": loc.lat, "lon": loc.lon,
        "timezone": loc.timezone, "zip_code": loc.zip_code,
        "nearest_radars": [
            {"station_id": r.station_id, "name": r.name, "lat": r.lat, "lon": r.lon,
             "elevation_m": r.elevation_m, "state": r.state, "distance_km": r.distance_km,
             "bearing_deg": r.bearing_deg}
            for r in loc.nearest_radars
        ],
    }


def _location_from_dict(raw: Any) -> SavedLocation | None:
    if not isinstance(raw, dict):
        return None
    radars = []
    for r in raw.get("nearest_radars") or []:
        if not isinstance(r, dict):
            continue
        try:
            radars.append(RadarSite(
                station_id=str(r.get("station_id") or ""), name=str(r.get("name") or ""),
                lat=float(r.get("lat", 0)), lon=float(r.get("lon", 0)),
                elevation_m=float(r.get("elevation_m", 0) or 0), state=str(r.get("state") or ""),
                distance_km=None if r.get("distance_km") is None else float(r.get("distance_km")),
                bearing_deg=None if r.get("bearing_deg") is None else float(r.get("bearing_deg")),
            ))
        except (TypeError, ValueError):
            continue
    try:
        return SavedLocation(
            id=str(raw["id"]), name=str(raw["name"]), region=str(raw.get("region") or ""),
            lat=float(raw["lat"]), lon=float(raw["lon"]), timezone=str(raw.get("timezone") or ""),
            nearest_radars=radars or nearest_radar_sites(float(raw["lat"]), float(raw["lon"]), 3),
            zip_code=str(raw.get("zip_code") or ""),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _session_get_json(session: Any, url: str, *, params: dict[str, Any] | None = None,
                      timeout: float = 8.0, max_retries: int = 2,
                      retry_delay: float = 0.25,
                      sleep_fn: Any = None) -> Any:
    """GET JSON with bounded retries for transient network/HTTP failures."""
    attempts = max(1, int(max_retries) + 1)
    sleeper = sleep_fn or time.sleep
    last_error = "request failed"
    for attempt in range(attempts):
        try:
            response = session.get(url, headers=_headers(), timeout=timeout, params=params)
        except Exception as exc:  # noqa: BLE001 - requests/fake-session errors
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < attempts - 1:
                sleeper(retry_delay * (2 ** attempt))
                continue
            raise GeocodeError(f"Geocoding request failed: {last_error}") from exc
        status = int(getattr(response, "status_code", 200))
        if status in (429, 500, 502, 503, 504) and attempt < attempts - 1:
            delay = retry_delay * (2 ** attempt)
            if status == 429:
                try:
                    retry_after = float((getattr(response, "headers", {}) or {}).get("Retry-After", ""))
                    delay = max(delay, min(retry_after, 5.0))
                except (TypeError, ValueError):
                    pass
            sleeper(delay)
            last_error = f"HTTP {status} from geocoding service"
            continue
        if status >= 400:
            raise GeocodeError(f"HTTP {status} from geocoding service")
        try:
            return response.json()
        except Exception as exc:  # noqa: BLE001
            raise GeocodeError("Geocoding service returned invalid JSON") from exc
    raise GeocodeError(last_error)


def _from_open_meteo(item: dict[str, Any], state_hint: str = "") -> SavedLocation | None:
    try:
        name = str(item.get("name") or "").strip()
        lat = float(item.get("latitude"))
        lon = float(item.get("longitude"))
    except (TypeError, ValueError):
        return None
    if not name:
        return None
    country = str(item.get("country_code") or "").upper()
    admin1 = str(item.get("admin1") or item.get("admin1_name") or "").strip()
    state = str(item.get("admin2") or "") if country == "US" else ""
    region = _state_abbr(admin1) if country == "US" else admin1
    if country == "US" and not region and state:
        region = _state_abbr(state)
    if state_hint and country == "US":
        hint = _state_abbr(state_hint)
        if hint and region and hint != region:
            return None
    if not region and country == "US":
        region = _state_abbr(state_hint)
    tz = str(item.get("timezone") or "").strip() or _timezone_for_region(region, country or "US")
    return _finish_location(name, region, lat, lon, tz)


def _from_nominatim(item: dict[str, Any], query_state: str = "") -> SavedLocation | None:
    try:
        lat = float(item.get("lat"))
        lon = float(item.get("lon"))
    except (TypeError, ValueError):
        return None
    address = item.get("address") if isinstance(item.get("address"), dict) else {}
    country = str(address.get("country_code") or "").upper()
    name = str(address.get("city") or address.get("town") or address.get("village")
               or address.get("hamlet") or address.get("municipality") or "").strip()
    if not name:
        display = str(item.get("display_name") or item.get("name") or "").strip()
        name = display.split(",", 1)[0].strip() or display
    if not name:
        return None
    iso = str(address.get("ISO3166-2-lvl4") or "")
    state_name = str(address.get("state") or "")
    region = _state_abbr(iso or state_name or query_state)
    if query_state and region and _state_abbr(query_state) != region:
        return None
    tz_name = str(item.get("timezone") or "").strip() or _timezone_for_region(region, country or "US")
    return _finish_location(name, region, lat, lon, tz_name)


def _geocode_open_meteo(name: str, limit: int, state_hint: str, session: Any,
                        timeout: float) -> list[SavedLocation]:
    params: dict[str, Any] = {"name": name, "count": max(1, int(limit)), "language": "en", "format": "json"}
    if state_hint:
        params["countryCode"] = "US"
    payload = _session_get_json(session, GEO_URL, params=params, timeout=timeout)
    results = payload.get("results") if isinstance(payload, dict) else None
    out: list[SavedLocation] = []
    if isinstance(results, list):
        for item in results:
            if not isinstance(item, dict):
                continue
            loc = _from_open_meteo(item, state_hint)
            if loc is not None:
                out.append(loc)
    return out[:max(1, int(limit))]


def _geocode_nominatim(query: str, limit: int, state_hint: str, session: Any,
                       timeout: float) -> list[SavedLocation]:
    params: dict[str, Any] = {
        "q": query, "format": "jsonv2", "addressdetails": 1, "limit": max(1, int(limit)),
    }
    if state_hint:
        params["countrycodes"] = "us"
    payload = _session_get_json(session, NOMINATIM_URL, params=params, timeout=timeout)
    out: list[SavedLocation] = []
    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            loc = _from_nominatim(item, state_hint)
            if loc is not None:
                out.append(loc)
    return out[:max(1, int(limit))]


def _geocode_zip(zip_code: str, session: Any, timeout: float) -> SavedLocation:
    payload = _session_get_json(session, ZIP_URL.format(zip=zip_code), timeout=timeout)
    places = payload.get("places") if isinstance(payload, dict) else None
    if not isinstance(places, list) or not places:
        raise GeocodeError(f"No location found for ZIP code {zip_code}")
    first = places[0]
    if not isinstance(first, dict):
        raise GeocodeError(f"No usable location for ZIP code {zip_code}")
    try:
        name = str(first.get("place name") or first.get("place_name") or "").strip()
        lat = float(first.get("latitude"))
        lon = float(first.get("longitude"))
    except (TypeError, ValueError) as exc:
        raise GeocodeError(f"Invalid location for ZIP code {zip_code}") from exc
    region = _state_abbr(str(first.get("state abbreviation") or first.get("state") or ""))
    if not name:
        raise GeocodeError(f"No place name for ZIP code {zip_code}")
    tz = _timezone_for_region(region, "US")
    return _finish_location(name, region, lat, lon, tz, zip_code=zip_code, ident=f"zip-{zip_code}")


def _cache_results(cache: MistCache | None, key: str, results: list[SavedLocation]) -> None:
    if cache is None:
        return
    try:
        cache.put_cache(key, "geocode", [_location_to_dict(r) for r in results], fetched_at=utcnow())
    except Exception:
        pass


def _cached_results(cache: MistCache | None, key: str) -> list[SavedLocation] | None:
    if cache is None:
        return None
    try:
        entry = cache.get_cache(key, "geocode")
    except Exception:
        return None
    if entry is None or not isinstance(entry.payload, list):
        return None
    out = [loc for loc in (_location_from_dict(x) for x in entry.payload) if loc is not None]
    return out or None


def search_places(query: str, *, cache: MistCache | None = None, session: Any = None,
                  limit: int = 8, timeout: float = 8.0, use_cache: bool = True) -> list[SavedLocation]:
    """Resolve a ZIP, 'City, ST', free-text city or 'lat, lon' to saved-location candidates."""
    text = (query or "").strip()
    if not text:
        raise GeocodeError("Enter a US ZIP code, 'City, ST', or 'lat, lon'.")
    limit = max(1, int(limit))

    latlon = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*", text)
    if latlon:
        lat, lon = float(latlon.group(1)), float(latlon.group(2))
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            raise GeocodeError("Latitude must be -90..90 and longitude -180..180.")
        in_us = 17.0 <= lat <= 72.0 and -180.0 <= lon <= -64.0
        tz = _timezone_for_region("", "US") if in_us else "UTC"
        loc = _finish_location(f"{lat:.3f}, {lon:.3f}", "", lat, lon, tz,
                               ident=f"loc-{lat:.4f}-{lon:.4f}")
        return [loc]

    zip_match = re.fullmatch(r"(\d{5})(?:-\d{4})?", text)
    cache_key = f"geocode:{'zip-' + zip_match.group(1) if zip_match else text.lower()}"
    if use_cache:
        cached = _cached_results(cache, cache_key)
        if cached:
            return cached[:limit]

    sess = session or requests.Session()
    results: list[SavedLocation] = []
    errors: list[str] = []
    if zip_match:
        zip5 = zip_match.group(1)
        try:
            results = [_geocode_zip(zip5, sess, timeout)]
        except Exception as exc:  # noqa: BLE001
            errors.append(f"ZIP lookup: {exc}")
            # Fall back to Nominatim postalcode search.
            try:
                payload = _session_get_json(
                    sess, NOMINATIM_URL,
                    params={"postalcode": zip5, "countrycodes": "us", "format": "jsonv2",
                            "addressdetails": 1, "limit": 1},
                    timeout=timeout,
                )
                if isinstance(payload, list) and payload:
                    loc = _from_nominatim(payload[0])
                    if loc is not None:
                        loc.zip_code = zip5
                        loc.id = f"zip-{zip5}"
                        results = [loc]
            except Exception as exc2:  # noqa: BLE001
                errors.append(f"Nominatim ZIP: {exc2}")
        if not results:
            raise GeocodeError("; ".join(errors) or f"No location found for ZIP code {zip5}")
    else:
        state_hint = ""
        name_text = text
        if "," in text:
            parts = [p.strip() for p in text.split(",") if p.strip()]
            if len(parts) >= 2:
                name_part = ", ".join(parts[:-1]).strip()
                maybe_state = parts[-1].strip()
                if _state_abbr(maybe_state):
                    name_text = name_part
                    state_hint = _state_abbr(maybe_state)
                else:
                    name_text = text
        try:
            results = _geocode_open_meteo(name_text, limit, state_hint, sess, timeout)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Open-Meteo geocoding: {exc}")
        if not results:
            try:
                nom_query = f"{name_text}, {state_hint}" if state_hint else text
                results = _geocode_nominatim(nom_query, limit, state_hint, sess, timeout)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Nominatim: {exc}")
        # Deduplicate by id.
        deduped: list[SavedLocation] = []
        seen_ids: set[str] = set()
        for loc in results:
            if loc.id in seen_ids:
                continue
            seen_ids.add(loc.id)
            deduped.append(loc)
        results = deduped[:limit]
        if not results:
            raise GeocodeError("; ".join(errors) or f"No location found for '{text}'.")

    _cache_results(cache, cache_key, results)
    return results[:limit]


def geocode_place(query: str, *, cache: MistCache | None = None, session: Any = None) -> SavedLocation:
    results = search_places(query, cache=cache, session=session, limit=1)
    if not results:
        raise GeocodeError(f"No location found for '{query}'.")
    return results[0]


# ---- Backward-compatible built-in place helpers ----------------------------
def get_place(place_id: str, cache: MistCache | None = None) -> Place | None:
    if place_id in _BY_ID:
        return _BY_ID[place_id]
    if cache is not None:
        for fav in cache.list_favorites():
            if fav.id == place_id:
                return Place(fav.id, fav.name, fav.region, fav.lat, fav.lon, fav.timezone)
    return None


def list_places(cache: MistCache | None = None) -> list[Place]:
    """Built-in places plus user favorites (deduplicated by stable ID)."""
    places = list(ALL_PLACES)
    if cache is not None:
        seen = {p.id for p in places}
        for fav in cache.list_favorites():
            if fav.id not in seen:
                places.append(Place(fav.id, fav.name, fav.region, fav.lat, fav.lon, fav.timezone))
                seen.add(fav.id)
    return places


def add_favorite(cache: MistCache, place: Place) -> None:
    if place.sample:
        raise ValueError("Sample places cannot be saved as favorites.")
    cache.add_favorite(place)


def remove_favorite(cache: MistCache, place_id: str) -> None:
    cache.remove_favorite(place_id)


__all__ = [
    "ALL_PLACES",
    "DEFAULT_USER_AGENT",
    "GeocodeError",
    "PLACES",
    "RADAR_SITES",
    "SAMPLE_PLACE",
    "add_favorite",
    "bearing_deg",
    "geocode_place",
    "get_place",
    "list_places",
    "nearest_radar_sites",
    "remove_favorite",
    "search_places",
]
