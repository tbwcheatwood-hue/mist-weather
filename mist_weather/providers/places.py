"""Built-in places and local favorites helpers."""
from __future__ import annotations

from ..contracts import Place
from .cache import MistCache

# Real U.S. places. Coordinates are approximate city centres; the NWS point
# lookup resolves the actual forecast grid and observation stations.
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


def get_place(place_id: str) -> Place | None:
    return _BY_ID.get(place_id)


def list_places(cache: MistCache | None = None) -> list[Place]:
    """Built-in places plus user favorites (deduplicated by stable ID)."""
    places = list(ALL_PLACES)
    if cache is not None:
        seen = {p.id for p in places}
        for fav in cache.list_favorites():
            if fav.id not in seen:
                fav = Place(fav.id, fav.name, fav.region, fav.lat, fav.lon, fav.timezone)
                places.append(fav)
                seen.add(fav.id)
    return places


def add_favorite(cache: MistCache, place: Place) -> None:
    if place.sample:
        raise ValueError("Sample places cannot be saved as favorites.")
    cache.add_favorite(place)


def remove_favorite(cache: MistCache, place_id: str) -> None:
    cache.remove_favorite(place_id)
