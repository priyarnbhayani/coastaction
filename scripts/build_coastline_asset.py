"""Build an offline Nordic coastline from the Natural Earth polyline ZIP.

The script uses only the standard library. It retains the original geographic
coordinates, rounded to five decimal places, in overlapping short segments.
"""
import argparse
import hashlib
import json
import struct
import zipfile
from pathlib import Path

SOURCE_URL = "https://naciscdn.org/naturalearth/10m/physical/ne_10m_coastline.zip"
EXTENT = (8.0, 54.0, 32.0, 66.0)  # west, south, east, north


def intersects(a, b):
    return a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]


def read_lines(data):
    if len(data) < 100 or struct.unpack_from(">i", data, 0)[0] != 9994:
        raise ValueError("Invalid shapefile header")
    if struct.unpack_from("<i", data, 28)[0] != 1000 or struct.unpack_from("<i", data, 32)[0] != 3:
        raise ValueError("Expected a version 1000 PolyLine shapefile")
    if struct.unpack_from(">i", data, 24)[0] * 2 != len(data):
        raise ValueError("Shapefile length does not match its header")
    offset = 100
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError("Incomplete shapefile record header")
        _, length = struct.unpack_from(">ii", data, offset)
        offset += 8
        end = offset + length * 2
        if end > len(data) or end - offset < 4:
            raise ValueError("Incomplete shapefile record")
        shape_type = struct.unpack_from("<i", data, offset)[0]
        if shape_type == 0:
            offset = end
            continue
        if shape_type != 3 or end - offset < 44:
            raise ValueError("Expected PolyLine records")
        count_parts, count_points = struct.unpack_from("<ii", data, offset + 36)
        if count_parts < 1 or count_points < 2 or offset + 44 + 4 * count_parts + 16 * count_points > end:
            raise ValueError("Invalid PolyLine record lengths")
        indices = list(struct.unpack_from(f"<{count_parts}i", data, offset + 44)) + [count_points]
        if indices[0] != 0 or any(a >= b for a, b in zip(indices, indices[1:])):
            raise ValueError("Invalid PolyLine part offsets")
        points_at = offset + 44 + 4 * count_parts
        points = list(struct.iter_unpack("<dd", data[points_at:points_at + 16 * count_points]))
        for start, stop in zip(indices, indices[1:]):
            yield points[start:stop]
        offset = end


def build(source, destination):
    raw = source.read_bytes()
    with zipfile.ZipFile(source) as archive:
        data = archive.read("ne_10m_coastline.shp")
        version = archive.read("ne_10m_coastline.VERSION.txt").decode().strip()
    segments = []
    for line in read_lines(data):
        # Adjacent chunks share their endpoint, so long coastlines do not break.
        for start in range(0, max(0, len(line) - 1), 95):
            chunk = line[start:start + 96]
            if len(chunk) < 2:
                continue
            bbox = [min(p[0] for p in chunk), min(p[1] for p in chunk),
                    max(p[0] for p in chunk), max(p[1] for p in chunk)]
            if intersects(bbox, EXTENT):
                segments.append({"bbox": [round(x, 5) for x in bbox],
                                 "points": [[round(x, 5), round(y, 5)] for x, y in chunk]})
    if not segments:
        raise ValueError("No coastlines were found inside the Nordic extent")
    output = {"source": "Natural Earth 1:10m coastline", "source_url": SOURCE_URL,
              "source_version": version, "source_sha256": hashlib.sha256(raw).hexdigest(),
              "crs": "EPSG:4326", "extent": EXTENT, "segments": segments}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n", newline="\n")
    print(f"Wrote {len(segments)} coastline segments to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.source, args.destination)
