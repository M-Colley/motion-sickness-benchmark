"""Write ``mini.osm``, a synthetic road network in OSM XML for the route tests.

The network is not OpenStreetMap data, so the ODbL does not apply to it. It is a calm
straight road, a slalom road and a residential road in a row, with a traffic signal and a
stop sign. Coordinates are local metres converted to latitude and longitude near
51.5247 N, 0.1338 W. Run ``python tests/data/make_mini_osm.py`` to regenerate the file.
"""

from __future__ import annotations

import math
from pathlib import Path

LAT0, LON0 = 51.5247, -0.1338
M_LAT = 111_320.0
M_LON = M_LAT * math.cos(math.radians(LAT0))

CALM_END, SLALOM_END, TOTAL = 1500.0, 3000.0, 4500.0
WAVELENGTH, AMPLITUDE = 120.0, 15.0


def slalom_y(x: float) -> float:
    return round(AMPLITUDE * math.sin(2 * math.pi * (x - CALM_END) / WAVELENGTH), 6)


def main() -> None:
    nodes: list[tuple[int, float, float, dict[str, str]]] = []
    ways: list[tuple[int, list[int], dict[str, str]]] = []

    def add_road(xs, ys, tags, node_tags=None):
        ids = []
        for x, y in zip(xs, ys, strict=True):
            nid = len(nodes) + 1
            if ids == [] and nodes and (nodes[-1][1], nodes[-1][2]) == (x, y):
                ids.append(nodes[-1][0])  # shared end node
                continue
            nodes.append((nid, x, y, (node_tags or {}).get(round(x), {})))
            ids.append(nid)
        ways.append((len(ways) + 1, ids, tags))

    calm_x = [float(x) for x in range(0, int(CALM_END) + 1, 100)]
    add_road(
        calm_x,
        [0.0] * len(calm_x),
        {"highway": "primary", "name": "Calm Road", "maxspeed": "30 mph"},
        {700: {"highway": "traffic_signals"}},
    )
    slalom_x = [CALM_END + 5.0 * k for k in range(1, int((SLALOM_END - CALM_END) / 5) + 1)]
    slalom_x = [CALM_END, *slalom_x]
    add_road(
        slalom_x,
        [slalom_y(x) for x in slalom_x],
        {"highway": "tertiary", "name": "Slalom Lane", "maxspeed": "30 mph"},
    )
    res_x = [float(x) for x in range(int(SLALOM_END), int(TOTAL) + 1, 100)]
    add_road(
        res_x,
        [0.0] * len(res_x),
        {"highway": "residential", "name": "Quiet Street"},
        {3600: {"highway": "stop"}},
    )

    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<osm version="0.6" generator="make_mini_osm">',
    ]
    for nid, x, y, tags in nodes:
        lat, lon = LAT0 + y / M_LAT, LON0 + x / M_LON
        head = f'  <node id="{nid}" visible="true" version="1" lat="{lat:.7f}" lon="{lon:.7f}"'
        if tags:
            body = "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
            out.append(f"{head}>{body}</node>")
        else:
            out.append(f"{head}/>")
    for wid, ids, tags in ways:
        refs = "".join(f'<nd ref="{i}"/>' for i in ids)
        body = "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
        out.append(f'  <way id="{wid}" visible="true" version="1">{refs}{body}</way>')
    out.append("</osm>")
    (Path(__file__).parent / "mini.osm").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
