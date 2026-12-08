"""Render a benchmark traversal log with PyVista (install with pip install pyvista)."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np

NODE = np.dtype([("bounds", "<f4", (2, 3)), ("first", "<i4"), ("tri_count", "<i4")])
RAY = np.dtype([("origin", "<f4", (3,)), ("direction", "<f4", (3,))])
INTERSECTION = np.dtype([("distance", "<f4"), ("position", "<f4", (3,)),
                         ("triangle", "<i4"), ("normal", "<f4", (3,))])
PASS_HEADER = struct.Struct("<q4Q")


def index_passes(log):
    # Pass payloads are pages, swaps, active bytes, candidates, then stacks.
    size = log.seek(0, 2)
    log.seek(0)
    passes = []
    while log.tell() < size:
        header = log.read(PASS_HEADER.size)
        if len(header) != PASS_HEADER.size:
            raise ValueError("Incomplete traversal pass header.")
        _, _, pages, candidates, stacks = PASS_HEADER.unpack(header)
        passes.append((log.tell(), pages, candidates, stacks))
        end = log.seek(16 * pages + 8 * candidates + 13 * stacks, 1)
        if end > size:
            raise ValueError("Incomplete traversal pass data.")
    return passes


def read_pass(log, entry):
    offset, pages, candidates, stacks = entry
    log.seek(offset)
    page_table = np.fromfile(log, dtype="<i4", count=2 * pages).reshape(-1, 2)
    log.seek(offset + 16 * pages)
    active = np.fromfile(log, dtype="u1", count=stacks).astype(bool)
    log.seek(offset + 16 * pages + stacks + 8 * candidates)
    stack_data = np.fromfile(log, dtype="<u4", count=3 * stacks).reshape(-1, 3)
    return page_table, np.unique(stack_data[active, 0])


def overview_nodes(nodes, root):
    indices = []
    pending = [(root, 0)] if len(nodes) else []
    while pending:
        idx, depth = pending.pop()
        indices.append(idx)
        node = nodes[idx]
        first_child = int(node["first"])
        if node["tri_count"] < 0 and depth < 4:
            pending.append((first_child + 1, depth + 1))
            pending.append((first_child, depth + 1))
    return np.asarray(indices, dtype=np.intp)


def box_edges(pv, boxes):
    # Corner order around each face, then the four edges connecting the faces.
    corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6],
                      [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]])
    bounds = np.asarray(boxes, dtype=float)
    origins = bounds[:, :1, :]
    points = origins + corners * (bounds[:, 1:, :] - origins)
    endpoints = edges + 8 * np.arange(len(boxes))[:, None, None]
    connections = np.column_stack((np.full(12 * len(boxes), 2), endpoints.reshape(-1, 2)))
    return pv.PolyData(points.reshape(-1, 3), lines=connections.ravel())


def add_pass_slider(pv, plotter, log, passes, nodes, root, rays, hits=None):
    bounds = nodes["bounds"]
    overview = overview_nodes(nodes, root)
    if len(nodes):
        lower, upper = bounds[root]
        center = (lower + upper) / 2
        diagonal = np.linalg.norm(upper - lower)
    last_pass = None

    def show_pass(value):
        nonlocal last_pass
        pass_number = round(value)
        if pass_number == last_pass:
            return
        last_pass = pass_number

        resident = np.zeros(len(bounds), dtype=bool)
        active_rays = np.empty(0, dtype=np.intp)
        if pass_number:
            pages, active_rays = read_pass(log, passes[pass_number - 1])
            for start, end in pages:
                resident[start:end] = True

        for name, boxes, color, width in [
            ("bvh-overview", bounds[overview[~resident[overview]]], "steelblue", 1),
            ("bvh-resident", bounds[resident], "darkorange", 2),
        ]:
            if len(boxes):
                plotter.add_mesh(box_edges(pv, boxes), name=name, color=color,
                                 line_width=width, reset_camera=False, render=False)
            else:
                plotter.remove_actor(name, reset_camera=False, render=False)

        # Bound the amount of geometry drawn independently of the logged batch.
        sample = active_rays[::max(1, (len(active_rays) + 1999) // 2000)]
        if len(sample) and len(nodes):
            origins = rays["origin"][sample]
            directions = rays["direction"][sample]
            length = np.linalg.norm(origins - center, axis=1) + diagonal
            endpoints = origins + directions * length[:, None]
            if hits is not None:
                intersections = hits[sample]
                hit_mask = np.isfinite(intersections["distance"])
                endpoints[hit_mask] = intersections["position"][hit_mask]
            points = np.stack((origins, endpoints), axis=1)
            segments = pv.line_segments_from_points(points.reshape(-1, 3))
            plotter.add_mesh(segments, color="seagreen", line_width=1,
                             name="active-rays", reset_camera=False, render=False)
        else:
            plotter.remove_actor("active-rays", reset_camera=False, render=False)

        label = (f"Pass {pass_number} / {len(passes)} | orange resident nodes | "
                 f"green active rays ({len(sample):,} of {len(active_rays):,})"
                 if pass_number else "No traversal passes")
        plotter.add_text(label, name="pass-label", font_size=10)

    if len(passes) > 1:
        plotter.add_slider_widget(show_pass, (1, len(passes)), value=1,
                                  title="Pass", fmt="%.0f", interaction_event="end",
                                  pointa=(0.2, 0.08), pointb=(0.8, 0.08))
    else:
        show_pass(len(passes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Benchmark .traverse.json index")
    args = parser.parse_args()

    try:
        import pyvista as pv
    except ImportError:
        parser.error("PyVista is required. Install it with python -m pip install pyvista.")

    try:
        index = json.loads(args.trace.read_text(encoding="utf-8"))
        if index.get("version") != 1:
            raise ValueError("Unsupported traversal index version. Regenerate the benchmark log.")
        directory = args.trace.parent
        nodes = np.fromfile(directory / index["bvh"], dtype=NODE)
        rays = np.fromfile(directory / index["rays"], dtype=RAY)
        hits = None
        if "intersections" in index:
            hit_path = directory / index["intersections"]
            if hit_path.stat().st_size != len(rays) * INTERSECTION.itemsize:
                raise ValueError("The intersection file must contain one record per ray.")
            hits = np.fromfile(hit_path, dtype=INTERSECTION)
        with (directory / index["passes"]).open("rb") as log:
            passes = index_passes(log)
            plotter = pv.Plotter()
            plotter.add_mesh(pv.read(Path(index["scene"])), color="lightgray", opacity=0.4)
            plotter.reset_camera()
            add_pass_slider(pv, plotter, log, passes, nodes, index["root"], rays, hits)
            plotter.add_axes()
            plotter.show()
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
