"""Road network and route geometry from OpenStreetMap (osmnx, pyproj, shapely).

The network comes from the Overpass API through ``osmnx`` (cached in ``cache_folder``), or
from a local file (OSM XML or GraphML) for offline use. The graph is not simplified, so
every OSM node stays a node. Waypoints snap to a node within a few metres, and nodes tagged
``traffic_signals``, ``stop`` or ``give_way`` are available as stops, except those that
OSM tags for the opposite direction of travel on a two-way road. The graph is
projected to a metric CRS (EPSG:27700).
Routes run through the waypoints in order with ``osmnx.routing.shortest_path`` on edge
length. This module needs the ``routes`` extra.
"""

from __future__ import annotations

import itertools
import math
import re
from pathlib import Path

import numpy as np
import osmnx as ox
import pyproj
import yaml

from .config import RouteConfig
from .profile import MPH, PathData

_SPEED = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(mph|km/h|kmh|kph)?\s*$", re.IGNORECASE)
REQUIRED_KEYS = ("id", "site", "name", "waypoints")
# Way tag values that the "drive" filter of osmnx excludes from a download, as the regular
# expressions of osmnx._overpass._get_network_filter("drive") and ox.settings.default_access.
# A local OSM XML file is filtered with the same values.
NOT_DRIVABLE = {
    "area": "yes",
    "access": "private",
    "highway": "abandoned|bridleway|bus_guideway|construction|corridor|cycleway|elevator"
    "|escalator|footway|no|path|pedestrian|planned|platform|proposed|raceway|razed"
    "|rest_area|service|services|steps|track",
    "motor_vehicle": "no",
    "motorcar": "no",
    "service": "alley|driveway|emergency_access|parking|parking_aisle|private",
}
CONTROL_TAGS = ("traffic_signals", "stop", "give_way")
# node tags that name the travel direction, along the way, that a signal or sign controls
DIRECTION_TAGS = ("traffic_signals:direction", "direction")


def read_candidate(path: str | Path) -> dict:
    """Read one candidate route YAML and check its required fields."""
    with open(path, encoding="utf-8") as fh:
        cand = yaml.safe_load(fh)
    missing = [k for k in REQUIRED_KEYS if k not in cand]
    if missing:
        raise ValueError(f"{path}: missing keys {missing}")
    if len(cand["waypoints"]) < 2:
        raise ValueError(f"{path}: a route needs at least two waypoints")
    return cand


def parse_maxspeed(value) -> float:
    """Speed in m/s from an OSM ``maxspeed`` value ("20 mph", "50"), NaN if not numeric.

    A list of values (merged edges) gives the lowest speed.
    """
    if isinstance(value, (list, tuple)):
        speeds = [parse_maxspeed(v) for v in value]
        speeds = [s for s in speeds if np.isfinite(s)]
        return min(speeds) if speeds else float("nan")
    match = _SPEED.match(str(value))
    if not match:
        return float("nan")
    number, unit = float(match.group(1)), (match.group(2) or "km/h").lower()
    return number * MPH if unit == "mph" else number / 3.6


def _first(value) -> str | None:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    return value if isinstance(value, str) else None


def configure(cfg: RouteConfig) -> None:
    """Point osmnx at the cache folder and keep the tags that the routes need."""
    ox.settings.useful_tags_way = list(dict.fromkeys([*ox.settings.useful_tags_way, *NOT_DRIVABLE]))
    ox.settings.use_cache = True
    ox.settings.cache_folder = cfg.osm["cache_folder"]
    ox.settings.log_console = False
    ox.settings.useful_tags_node = list(
        dict.fromkeys([*ox.settings.useful_tags_node, *DIRECTION_TAGS])
    )


def _drivable(way: dict) -> bool:
    """Whether the "drive" filter of osmnx keeps a way with these tags."""
    return "highway" in way and not any(
        key in way and re.search(pattern, str(way[key])) for key, pattern in NOT_DRIVABLE.items()
    )


def load_graph(waypoints: list[dict], cfg: RouteConfig, offline: str | Path | None = None):
    """Drivable network around the waypoints, projected to the metric CRS.

    With ``offline`` the network is read from an OSM XML or GraphML file, otherwise it is
    downloaded from Overpass (cached). Ways of an XML file that are not drivable are
    dropped. A GraphML file is used as it is.
    """
    configure(cfg)
    crs = cfg.osm["crs"]
    if offline is not None:
        offline = Path(offline)
        if offline.suffix.lower() == ".graphml":
            graph = ox.load_graphml(offline)
        else:
            # keep every component until the ways that are not drivable are gone
            graph = ox.graph_from_xml(offline, simplify=False, retain_all=True)
            graph.remove_edges_from(
                [
                    (u, v, k)
                    for u, v, k, way in graph.edges(keys=True, data=True)
                    if not _drivable(way)
                ]
            )
        if graph.graph.get("simplified"):
            raise ValueError(
                f"{offline} holds a simplified graph, which has lost the signals and stop signs "
                "inside its ways; save the graph with simplify=False"
            )
    else:
        to_m = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        to_ll = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        x, y = to_m.transform([w["lon"] for w in waypoints], [w["lat"] for w in waypoints])
        pad = cfg.osm["bbox_pad_m"]
        x0, x1, y0, y1 = min(x) - pad, max(x) + pad, min(y) - pad, max(y) + pad
        lons, lats = to_ll.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
        bbox = (min(lons), min(lats), max(lons), max(lats))
        # retain_all skips a component search that the one below repeats
        graph = ox.graph_from_bbox(
            bbox, network_type=cfg.osm["network_type"], simplify=False, retain_all=True
        )
    graph = ox.truncate.largest_component(graph, strongly=True)
    return ox.projection.project_graph(graph, to_crs=crs)


def _bearing(geometry, point) -> float:
    """Compass bearing in degrees of an edge near ``point``."""
    d = geometry.project(point)
    p1 = geometry.interpolate(max(d - 5.0, 0.0))
    p2 = geometry.interpolate(min(d + 5.0, geometry.length))
    return math.degrees(math.atan2(p2.x - p1.x, p2.y - p1.y)) % 360.0


def snap_waypoint(graph, waypoint: dict, cfg: RouteConfig, edges=None, node=None) -> int:
    """Network node for a waypoint.

    Without a bearing this is the nearest node. With an OSRM style ``bearing`` ("180,60":
    heading and tolerance in degrees) it is the end node of the nearest edge that runs in
    that direction, which picks the carriageway. A waypoint farther than ``snap_max_m``
    from the network, or with no edge in the direction within that distance, raises a
    ``ValueError``.
    """
    import shapely

    to_m = pyproj.Transformer.from_crs("EPSG:4326", graph.graph["crs"], always_xy=True)
    x, y = to_m.transform(waypoint["lon"], waypoint["lat"])
    if node is None:
        node = int(ox.distance.nearest_nodes(graph, x, y))
    limit = cfg.osm["snap_max_m"]
    too_far = f"waypoint {waypoint['name']!r} is more than {limit:g} m from the network"
    if "bearing" not in waypoint:
        nx_, ny_ = graph.nodes[node]["x"], graph.nodes[node]["y"]
        if math.hypot(nx_ - x, ny_ - y) > limit:
            raise ValueError(too_far)
        return node
    parts = str(waypoint["bearing"]).split(",")
    target = float(parts[0])
    tol = float(parts[1]) if len(parts) > 1 else cfg.osm["bearing_tolerance_deg"]
    pt = shapely.Point(x, y)
    if edges is None:
        edges = ox.convert.graph_to_gdfs(graph, nodes=False)
    near = edges[edges.geometry.distance(pt) <= limit]
    near = near.assign(_d=near.geometry.distance(pt)).sort_values("_d")
    if near.empty:
        raise ValueError(too_far)
    for (_u, v, _k), row in near.iterrows():
        diff = abs((_bearing(row.geometry, pt) - target + 180.0) % 360.0 - 180.0)
        if diff <= tol:
            return int(v)
    raise ValueError(
        f"waypoint {waypoint['name']!r}: no edge within {limit:g} m runs in the bearing "
        f"{waypoint['bearing']}"
    )


def _edge_coords(graph, u: int, v: int) -> tuple[np.ndarray, dict]:
    """Coordinates of the shortest edge u to v, oriented from u, and its attributes."""
    data = min(graph[u][v].values(), key=lambda d: d.get("length", math.inf))
    if "geometry" in data:
        xy = np.asarray(data["geometry"].coords)[:, :2]
    else:
        xy = np.array(
            [[graph.nodes[u]["x"], graph.nodes[u]["y"]], [graph.nodes[v]["x"], graph.nodes[v]["y"]]]
        )
    start = np.array([graph.nodes[u]["x"], graph.nodes[u]["y"]])
    if np.hypot(*(xy[0] - start)) > np.hypot(*(xy[-1] - start)):
        xy = xy[::-1]
    return xy, data


def route_nodes(graph, waypoints: list[dict], cfg: RouteConfig) -> list[int]:
    """Node sequence of the shortest path through the waypoints in order."""
    # one edge table and one nearest node search for all waypoints, both are slow to set up
    edges = None
    if any("bearing" in w for w in waypoints):
        edges = ox.convert.graph_to_gdfs(graph, nodes=False)
    to_m = pyproj.Transformer.from_crs("EPSG:4326", graph.graph["crs"], always_xy=True)
    x, y = to_m.transform([w["lon"] for w in waypoints], [w["lat"] for w in waypoints])
    nearest = ox.distance.nearest_nodes(graph, x, y)
    snapped = [
        snap_waypoint(graph, w, cfg, edges, int(n)) for w, n in zip(waypoints, nearest, strict=True)
    ]
    nodes: list[int] = [snapped[0]]
    for i, (a, b) in enumerate(itertools.pairwise(snapped)):
        if a == b:
            continue
        leg = ox.routing.shortest_path(graph, a, b, weight="length")
        if leg is None:
            raise ValueError(
                f"no path from {waypoints[i]['name']!r} to {waypoints[i + 1]['name']!r}"
            )
        nodes.extend(leg[1:])
    return nodes


def _faces_oncoming(node: dict, edges: tuple[dict, dict]) -> bool:
    """Whether a tagged node on a two-way road controls only the opposite direction.

    ``edges`` are the route edges that end and start at the node. The edge attribute
    ``reversed`` is true for travel against the direction of the OSM way.
    """
    facing = next((node[t] for t in DIRECTION_TAGS if node.get(t)), None)
    if facing not in ("forward", "backward") or any(e.get("oneway") for e in edges):
        return False
    return all(facing != ("backward" if e.get("reversed") else "forward") for e in edges)


def path_from_nodes(graph, nodes: list[int]) -> PathData:
    """Join the edge geometries of a node sequence into one polyline with attributes."""
    coords: list[np.ndarray] = []
    highway, maxspeed, names, edges = [], [], [], []
    for k, (u, v) in enumerate(itertools.pairwise(nodes)):
        xy, data = _edge_coords(graph, u, v)
        edges.append(data)
        coords.append(xy if k == 0 else xy[1:])  # the first vertex is the previous end
        highway.append(_first(data.get("highway")) or "")
        names.append(_first(data.get("name")) or "")
        maxspeed.append(parse_maxspeed(data.get("maxspeed")))
    xy = np.vstack(coords)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    node_idx = [0, *(np.cumsum([len(c) for c in coords]) - 1).tolist()]
    edge_s = np.append(cum[node_idx[:-1]], cum[-1])
    node_tag = [_first(graph.nodes[n].get("highway")) for n in nodes]
    n_opposite = 0
    for i in range(1, len(nodes) - 1):
        if node_tag[i] in CONTROL_TAGS and _faces_oncoming(
            graph.nodes[nodes[i]], (edges[i - 1], edges[i])
        ):
            node_tag[i] = None
            n_opposite += 1
    return PathData(
        xy=xy,
        edge_s=edge_s,
        edge_highway=highway,
        edge_name=names,
        edge_maxspeed_mps=np.asarray(maxspeed, dtype=float),
        node_s=cum[node_idx],
        node_tag=node_tag,
        n_opposite_control=n_opposite,
        node_ids=list(nodes),
    )


def build_path(graph, candidate: dict, cfg: RouteConfig) -> PathData:
    """Route of a candidate through its waypoints on ``graph``."""
    return path_from_nodes(graph, route_nodes(graph, candidate["waypoints"], cfg))
