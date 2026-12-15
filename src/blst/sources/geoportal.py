"""Berlin geoportal (gdi.berlin.de) downloads per dataset and vintage, dl-de/zero-2.0."""

import json
import math
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from affine import Affine
from rasterio.windows import Window
from shapely import STRtree
from shapely.geometry import Polygon
from shapely.ops import unary_union

from blst.narrate import step
from blst.sources.cache import fetch, patient

if TYPE_CHECKING:
    from blst.settings import Settings


def boundary(cfg: "Settings") -> Path:
    """State boundary of Berlin (vector), the area mask of every stage."""
    # ALKIS state boundary as GeoJSON in EPSG:25833 from the geoportal's WFS.
    url = (
        "https://gdi.berlin.de/services/wfs/alkis_land?service=WFS&version=2.0.0"
        "&request=GetFeature&typeNames=alkis_land:landesgrenze"
        "&outputFormat=application/json&srsName=EPSG:25833"
    )
    return fetch(cfg, "geoportal/berlin_boundary.geojson", lambda target: _download(url, target))


# Everything below is cut to the area: rasters to its window, tiles and WFS features to those
# that intersect it. The surface sources (buildings, vegetation, terrain) are cut to the area
# plus the horizon radius, so that sky view and horizon at the edge of the area see their
# surroundings.

GDI = "https://gdi.berlin.de"
LOD2_FEED = f"{GDI}/data/a_lod2/atom/0.atom"  # the current stock only
DGM1_FEED = f"{GDI}/data/dgm1/atom/0.atom"
# Earlier LoD releases the geoportal no longer serves (supplied on request by the Senate
# Department for Urban Development, dl-de/zero-2-0), placed by hand in provided/.
LOD_ARCHIVES = {2017: "LoD1_2017.zip", 2021: "LoD2_BE_1_33_2021.zip", 2022: "LoD2_2022.zip"}
VEGETATION = {2020: f"{GDI}/data/ua_vegetationshoehen_2020/atom/veghoehe_2020.zip"}
IMPERVIOUSNESS = {
    2016: f"{GDI}/data/ua_versiegelung_2016/atom/Versiegelung_Raster_2016.zip",
    2021: f"{GDI}/data/ua_versiegelung_2021/atom/Versiegelung_Raster_2021.zip",
}
STREETS = (f"{GDI}/services/wfs/ua_versiegelung_2021", "ua_versiegelung_2021:versieg2021_str")
URBAN_STRUCTURE = {
    2020: (
        f"{GDI}/services/wfs/ua_stadtstruktur_2020",
        "ua_stadtstruktur_2020:ua_stadtstruktur_diff_2020",
    ),
    **{
        v: (
            f"{GDI}/services/wfs/ua_stadtstruktur",
            f"ua_stadtstruktur:b_stadtstruktur_differenziert_{v}",
        )
        for v in (2021, 2022, 2023, 2024)
    },
}
GML = "{http://www.opengis.net/gml}"
TILE = re.compile(r"_(\d{3})_(\d{4})[_.]")  # km easting and northing of a tile's lower-left corner


def surface_bounds(cfg: "Settings") -> tuple[float, float, float, float]:
    """Area bounds widened by the horizon radius, rounded up to whole 10 m pixels."""
    res = cfg.grid.fine_m
    pad = math.ceil(max(cfg.static.horizon_radius_m, cfg.static.svf_radius_m) / res) * res
    west, south, east, north = cfg.area.bounds
    return west - pad, south - pad, east + pad, north + pad


def buildings(cfg: "Settings", vintage: int) -> Path:
    """Building units (footprint, height in m) of a vintage as GeoParquet, from LoD2 CityGML.

    2017 exists only as LoD1: it is the 2021 stock filtered to the units that stand on the
    2017 footprints (at least static.lod1_min_overlap of their area), with 2021 heights.
    """

    def download(target: Path) -> None:
        if vintage == 2017:
            units = gpd.read_parquet(buildings(cfg, 2021))
            footprints = [fp for data in _lod_tiles(cfg, vintage) for fp in _lod1_footprints(data)]
            units = units[
                _covered(units.geometry.values, footprints) >= cfg.static.lod1_min_overlap
            ]
        else:
            rows = [u for data in _lod_tiles(cfg, vintage) for u in _lod2_units(data)]
            units = gpd.GeoDataFrame(
                {"height": [h for _, h in rows]}, geometry=[g for g, _ in rows], crs=cfg.grid.crs
            )
        units.to_parquet(target)

    return fetch(cfg, f"geoportal/buildings_{vintage}.parquet", download)


def vegetation_height(cfg: "Settings", vintage: int) -> Path:
    """Vegetation height raster (1 m, uint16 decimetres, 65535 where no vegetation)."""
    return fetch(
        cfg,
        f"geoportal/vegetation_height_{vintage}.tif",
        lambda target: _cut_zipped_raster(cfg, VEGETATION[vintage], target, surface_bounds(cfg)),
    )


def imperviousness(cfg: "Settings", vintage: int) -> Path:
    """Umweltatlas imperviousness class raster (2.5 m, uint8 class codes) of a vintage."""
    return fetch(
        cfg,
        f"geoportal/imperviousness_{vintage}.tif",
        lambda target: _cut_zipped_raster(cfg, IMPERVIOUSNESS[vintage], target, cfg.area.bounds),
    )


def streets(cfg: "Settings") -> Path:
    """Umweltatlas street land with its sealing `vg` (percent), the 2021 edition."""
    return fetch(
        cfg,
        "geoportal/streets_2021.geojson",
        lambda target: _write_json(target, _wfs(*STREETS, cfg.area.bounds)),
    )


def terrain(cfg: "Settings", vintage: int) -> Path:
    """Digital terrain model (DGM1) as one 1 m float32 GeoTIFF, NaN where no tile."""
    if vintage not in cfg.static.vintages["terrain"]:
        raise ValueError(f"terrain {vintage} is not a configured vintage")

    def download(target: Path) -> None:
        west, south, east, north = surface_bounds(cfg)
        width, height = round(east - west), round(north - south)
        profile = _profile(width, height, Affine(1, 0, west, 0, -1, north), cfg.grid.crs)
        profile.update(dtype="float32", nodata=np.nan, predictor=3)
        urls = _feed_tiles(DGM1_FEED, surface_bounds(cfg), 2000)
        # North to south, so that GDAL completes compressed blocks in order.
        urls.sort(key=lambda u: -int(TILE.search(u.rsplit("/", 1)[-1]).group(2)))
        with rasterio.Env(GDAL_CACHEMAX=2048), rasterio.open(target, "w", **profile) as dst:
            for url in urls:
                x, y, z = _xyz_tile(url)
                cols, rows = np.floor(x - west).astype(int), np.floor(north - y).astype(int)
                inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
                cols, rows, z = cols[inside], rows[inside], z[inside]
                if not z.size:
                    continue
                c0, r0 = cols.min(), rows.min()
                block = np.full((rows.max() - r0 + 1, cols.max() - c0 + 1), np.nan, "float32")
                block[rows - r0, cols - c0] = z
                dst.write(block, 1, window=Window(c0, r0, block.shape[1], block.shape[0]))
                step(f"  terrain tile {url.rsplit('/', 1)[-1]}")

    return fetch(cfg, f"geoportal/terrain_{vintage}.tif", download)


def urban_structure(cfg: "Settings", vintage: int) -> Path:
    """Urban structure block map (Umweltatlas, WFS) of a vintage, GeoJSON in the grid CRS."""
    return fetch(
        cfg,
        f"geoportal/urban_structure_{vintage}.geojson",
        lambda target: _write_json(target, _wfs(*URBAN_STRUCTURE[vintage], cfg.area.bounds)),
    )


# --- network helpers ---


def _download(url: str, target: Path) -> None:
    def download() -> None:
        request = Request(url, headers={"User-Agent": "blst"})
        with urlopen(request, timeout=600) as response, open(target, "wb") as file:
            shutil.copyfileobj(response, file, 1 << 20)

    patient(download)


def _read(url: str) -> bytes:
    def read() -> bytes:
        with urlopen(url, timeout=300) as response:
            return response.read()

    return patient(read)


def _feed_tiles(feed: str, bounds: tuple[float, ...], size_m: int) -> list[str]:
    """Download links of an ATOM feed whose tiles intersect the bounds."""
    root = ET.fromstring(_read(feed))
    links = [link.get("href", "") for link in root.iter("{http://www.w3.org/2005/Atom}link")]
    urls = [u for u in links if u.endswith(".zip") and _intersects(u, bounds, size_m)]
    if not urls:
        raise RuntimeError(f"{feed}: no tile intersects {bounds}")
    return urls


def _intersects(name: str, bounds: tuple[float, ...], size_m: int) -> bool:
    match = TILE.search(name.rsplit("/", 1)[-1])
    if not match:
        return False
    x, y = int(match.group(1)) * 1000, int(match.group(2)) * 1000
    west, south, east, north = bounds
    return x < east and x + size_m > west and y < north and y + size_m > south


def _wfs(service: str, type_name: str, bounds: tuple[float, ...]) -> dict:
    """All features of a WFS layer that intersect the bounds, paged, as a FeatureCollection."""
    features: list[dict] = []
    while True:
        query = urlencode(
            {
                "service": "WFS",
                "version": "2.0.0",
                "request": "GetFeature",
                "typeNames": type_name,
                "outputFormat": "application/json",
                "srsName": "EPSG:25833",
                "bbox": ",".join(map(str, bounds)) + ",EPSG:25833",
                "count": 1000,
                "startIndex": len(features),
            }
        )
        page = json.loads(_read(f"{service}?{query}"))
        features += page["features"]
        if not page["features"] or len(features) >= page["numberMatched"]:
            break
    if not features or len(features) != page["numberMatched"]:
        raise RuntimeError(f"{type_name}: {len(features)} features of {page['numberMatched']}")
    crs = {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::25833"}}
    return {"type": "FeatureCollection", "crs": crs, "features": features}


def _write_json(target: Path, data: dict) -> None:
    target.write_text(json.dumps(data))


def _profile(width: int, height: int, transform: Affine, crs: str) -> dict:
    return {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": 1,
        "transform": transform,
        "crs": crs,
        "compress": "deflate",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "BIGTIFF": "IF_SAFER",
    }


def _cut_zipped_raster(cfg: "Settings", url: str, target: Path, bounds: tuple) -> None:
    """Download a zipped GeoTIFF and keep its window over the bounds, pixels unchanged."""
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp) / "source.zip"
        _download(url, archive)
        with zipfile.ZipFile(archive) as z:
            (member,) = [m for m in z.namelist() if m.lower().endswith(".tif")]
            tif = z.extract(member, tmp)
        archive.unlink()
        with rasterio.open(tif) as src:
            t = src.transform
            west, south, east, north = bounds
            c0, c1 = (
                max(0, math.floor((west - t.c) / t.a)),
                min(src.width, math.ceil((east - t.c) / t.a)),
            )
            r0, r1 = (
                max(0, math.floor((t.f - north) / -t.e)),
                min(src.height, math.ceil((t.f - south) / -t.e)),
            )
            window = Window(c0, r0, c1 - c0, r1 - r0)
            # The 2016 class raster names UTM 33N on another datum without an EPSG code; its
            # coordinates are the grid's (earlier pipeline, imperviousness._is_utm33n).
            if "UTM" not in src.crs.to_wkt() and src.crs.to_string() != cfg.grid.crs:
                raise ValueError(f"{url}: unexpected CRS {src.crs}")
            profile = _profile(c1 - c0, r1 - r0, src.window_transform(window), cfg.grid.crs)
            profile.update(dtype=src.dtypes[0], nodata=src.nodata)
            with rasterio.open(target, "w", **profile) as dst:
                for row in range(0, window.height, 4096):
                    part = Window(c0, r0 + row, window.width, min(4096, window.height - row))
                    dst.write(
                        src.read(1, window=part), 1, window=Window(0, row, part.width, part.height)
                    )


def _xyz_tile(url: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixel-centre coordinates and heights of one zipped DGM1 XYZ tile."""
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "tile.zip"
        _download(url, archive)
        with zipfile.ZipFile(archive) as z:
            (member,) = [m for m in z.namelist() if m.endswith(".xyz")]
            with z.open(member) as file:
                xyz = pd.read_csv(file, sep=r"\s+", header=None, dtype="float64").to_numpy()
    return xyz[:, 0], xyz[:, 1], xyz[:, 2].astype("float32")


# --- CityGML ---


def _lod_tiles(cfg: "Settings", vintage: int) -> Iterator[bytes]:
    """CityGML documents of the tiles over the surface bounds: archive or current feed."""
    bounds = surface_bounds(cfg)
    if vintage in LOD_ARCHIVES:
        archive = cfg.paths.provided / LOD_ARCHIVES[vintage]
        if not archive.exists():
            raise FileNotFoundError(f"{archive}: place the LoD archive of {vintage} there by hand")
        with zipfile.ZipFile(archive) as z:
            for name in sorted(n for n in z.namelist() if _intersects(n, bounds, 1000)):
                step(f"  {name}")
                yield z.read(name)
        return
    if vintage != max(cfg.static.vintages["buildings"]):
        raise ValueError(f"buildings {vintage}: neither an archive nor the current feed")
    for url in _feed_tiles(LOD2_FEED, bounds, 1000):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "tile.zip"
            _download(url, archive)
            with zipfile.ZipFile(archive) as z:
                for name in z.namelist():
                    step(f"  {name}")
                    yield z.read(name)


def _ns(data: bytes) -> str:
    version = "2.0" if b"citygml/building/2.0" in data else "1.0"
    return f"{{http://www.opengis.net/citygml/building/{version}}}"


def _own(elem: ET.Element, part_tag: str) -> Iterator[ET.Element]:
    """Descendants of an element that do not belong to one of its building parts."""
    stack = list(elem)
    while stack:
        node = stack.pop()
        if node.tag != part_tag:
            yield node
            stack.extend(node)


def _coords(pos_list: ET.Element) -> np.ndarray:
    # Berlin files often omit srsDimension; every coordinate is 3D.
    dim = int(pos_list.get("srsDimension", 3))
    return np.asarray(pos_list.text.split(), dtype="float64").reshape(-1, dim)


def _polygon(elem: ET.Element) -> Polygon | None:
    exterior = elem.find(f"{GML}exterior//{GML}posList")
    if exterior is None or not exterior.text:
        return None
    holes = [
        _coords(p)[:, :2] for i in elem.findall(f"{GML}interior") for p in i.iter(f"{GML}posList")
    ]
    shell = _coords(exterior)[:, :2]
    if len(shell) < 4:
        return None
    poly = Polygon(shell, [h for h in holes if len(h) >= 4])
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly if isinstance(poly, Polygon) and not poly.is_empty else None


def _measured(elem: ET.Element, bldg: str) -> float | None:
    node = elem.find(f"{bldg}measuredHeight")
    try:
        height = float(node.text)
    except (AttributeError, TypeError, ValueError):
        return None
    return height if math.isfinite(height) and height > 0 else None


def _z_span(elem: ET.Element, part_tag: str) -> float | None:
    z = [_coords(p)[:, 2] for p in _own(elem, part_tag) if p.tag == f"{GML}posList" and p.text]
    if not z:
        return None
    span = float(np.ptp(np.concatenate(z)))
    return span if span > 1e-3 else None


def _units(elem: ET.Element, bldg: str, parent_height: float | None) -> list[tuple]:
    """(footprint, height) of a building's parts, or of the building itself.

    Height: the unit's own measuredHeight, else the vertical span of its own coordinates, else
    (parts only) the parent's measuredHeight; a unit without height is dropped, never 0 m.
    Footprint: the union of the unit's own GroundSurface polygons (earlier citygml.py).
    """
    part = f"{bldg}BuildingPart"
    own = _measured(elem, bldg)
    parts = [p for c in elem.findall(f"{bldg}consistsOfBuildingPart") for p in c.findall(part)]
    units = [u for p in parts for u in _units(p, bldg, own or parent_height)]
    if units:
        return units
    height = own or _z_span(elem, part) or parent_height
    grounds = [n for n in _own(elem, part) if n.tag == f"{bldg}GroundSurface"]
    polys = [p for g in grounds for p in map(_polygon, g.iter(f"{GML}Polygon")) if p is not None]
    if height is None or not polys:
        return []
    footprint = unary_union(polys)
    return [(footprint, height)] if not footprint.is_empty else []


def _lod2_units(data: bytes) -> list[tuple]:
    bldg = _ns(data)
    root = ET.fromstring(data)
    return [u for b in root.iter(f"{bldg}Building") for u in _units(b, bldg, None)]


def _lod1_footprints(data: bytes) -> list:
    """Footprint of each LoD1 block: its lowest horizontal faces (LoD1 has no GroundSurface)."""
    bldg = _ns(data)
    out = []
    for building in ET.fromstring(data).iter(f"{bldg}Building"):
        faces = []
        for solid in building.iter(f"{bldg}lod1Solid"):
            for poly in solid.iter(f"{GML}Polygon"):
                z = np.concatenate([_coords(p)[:, 2] for p in poly.iter(f"{GML}posList")])
                if np.ptp(z) <= 1e-3 and (shape := _polygon(poly)) is not None:
                    faces.append((z.min(), shape))
        if faces:
            base = min(z for z, _ in faces)
            out.append(unary_union([p for z, p in faces if z - base <= 1e-3]))
    return out


def _covered(units: np.ndarray, footprints: list) -> np.ndarray:
    """Share of each unit's area covered by the footprints (overlaps summed)."""
    footprints = np.asarray(footprints, dtype=object)
    i, j = STRtree(footprints).query(units, predicate="intersects")
    overlap = shapely.area(shapely.intersection(units[i], footprints[j]))
    return np.bincount(i, weights=overlap, minlength=len(units)) / shapely.area(units)
