# brain3d.py
# Phase 8 (look): a 3D model of the patient's brain with the tumours inside it.
#
# Nothing here is a stock picture: it is built from the patient's own MRI.
#   1. Stack the 2D slices back into a 3D block (slices, 256, 256), about 1 mm per pixel.
#   2. "Marching cubes" (skimage) finds the outside surface of the brain and turns it into
#      a mesh of small triangles, like wrapping the head in cling film.
#   3. The same is done for the tumour masks: OncoTrack's (orange) and the expert's (cyan).
#   4. Plotly draws the meshes in 3D. The brain is see-through, so the tumours show inside.
#      You can drag to turn it, scroll to zoom, or press "Rotate" to spin it.

import glob
import os
import nibabel as nib
import numpy as np
import plotly.graph_objects as go
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes, label, regionprops

from paths import ONLINE, load_online, TEST_FOLDER, CLEAN_FOLDER, RAW_FOLDER      # all scans at home, 2 patients online

BRAIN_COLOUR = "#F0A6CA"    # soft pink, like brain tissue
OURS_COLOUR = "#FF5A1F"     # OncoTrack: bright orange-red
EXPERT_COLOUR = "#22D3EE"   # expert: cyan
HUD = "#5EEAD4"             # the scanner's ring and labels


def load_volume(scan_id, mode):
    # The scan's slices stacked into 3D, plus our and the expert's tumour masks
    if ONLINE:
        scan = load_online(scan_id)
        return scan["images"].astype(np.float32) / 255, scan["experts"], scan["ours"]
    paths = sorted(glob.glob(os.path.join(TEST_FOLDER, "images", scan_id + "_*.png")),
                   key=lambda p: int(p.rsplit("_", 1)[1][:-4]))
    image = np.stack([np.array(Image.open(p)) for p in paths]).astype(np.float32) / 255
    expert = np.stack([np.array(Image.open(p.replace("images", "masks"))) > 127 for p in paths])
    ours = np.load(os.path.join(CLEAN_FOLDER, scan_id + ".npy")) if mode == "model" else expert.copy()
    return image, expert, ours.astype(bool)


def voxel_mm(scan_id, n_rows=256, n_cols=256):
    # Real size of one voxel of our slice stack, in mm: (between slices, row, column).
    # Slices were cut along the 3rd axis of the canonical scan and resized to 256 x 256
    # (make_slices.py), so rows/columns = scan width / 256, and between slices = the scan's own gap.
    # Without this a scan with 0.5 mm slices would look twice as tall as it is.
    if ONLINE:
        return load_online(scan_id)["mm"]
    raw = nib.as_closest_canonical(nib.load(os.path.join(RAW_FOLDER, scan_id + "-t1c.nii.gz")))
    sx, sy, sz = raw.shape[:3]
    zx, zy, zz = [float(z) for z in raw.header.get_zooms()[:3]]
    return np.array([zz, sx * zx / n_rows, sy * zy / n_cols])


def surface(volume, level, step=1):
    # Marching cubes: the surface where the (smoothed) volume crosses "level"
    if volume.max() <= level:
        return None
    verts, faces, _, _ = marching_cubes(volume, level, step_size=step)
    return verts, faces


def brain_meshes(scan_id, mode):
    # Everything the 3D picture needs for one study scan, as plain numbers (so Streamlit can cache it)
    image, expert, ours = load_volume(scan_id, mode)
    return meshes_from_volume(image, ours, voxel_mm(scan_id), expert)


def meshes_from_volume(image, ours, mm, expert=None):
    # image: slice stack 0..1, ours/expert: tumour masks, mm: voxel size (slice, row, column)
    # Also used for scans uploaded in the dashboard (they have no expert mask)

    # Brain: half resolution (2 mm) and smoothed, so the mesh is light enough for the browser
    brain = surface(gaussian_filter(image[::2, ::2, ::2], 1.2), 0.15, step=2)
    if brain is not None:
        brain = (brain[0] * 2, brain[1])

    # Tumours: full resolution, lightly smoothed so they look round, not blocky
    ours_mesh = surface(gaussian_filter(ours.astype(np.float32), 0.8), 0.4)
    expert_mesh = None if expert is None else surface(gaussian_filter(expert.astype(np.float32), 0.8), 0.4)

    # Where each of our tumours is (same numbering as measure.py: skimage "label")
    centres = [(r.label, r.centroid) for r in regionprops(label(ours))]

    # Turn voxel positions into millimetres, so the head has its true shape
    scale = lambda m: None if m is None else (m[0] * mm, m[1])
    return {"brain": scale(brain), "ours": scale(ours_mesh), "expert": scale(expert_mesh),
            "centres": [(n, tuple(np.array(c) * mm)) for n, c in centres],
            "size_mm": tuple(np.array(image.shape) * mm)}


def tumour_meshes(meshes, ours, mm, removed):
    # Same brain, but without the tumours the doctor removed (T-numbers stay the same)
    blob_map = label(ours)
    kept = (blob_map > 0) & ~np.isin(blob_map, list(removed))
    mesh = surface(gaussian_filter(kept.astype(np.float32), 0.8), 0.4) if kept.any() else None
    return {**meshes, "ours": None if mesh is None else (mesh[0] * mm, mesh[1]),
            "centres": [(n, c) for n, c in meshes["centres"] if n not in removed]}


def _mesh(m, colour, opacity, name, lighting, hover):
    # verts are (slice, row, column); we show slice as height (z)
    v, f = m
    return go.Mesh3d(x=v[:, 2], y=v[:, 1], z=v[:, 0], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                     color=colour, opacity=opacity, name=name, showlegend=True,
                     flatshading=False, lighting=lighting, lightposition=dict(x=200, y=-300, z=500),
                     hovertemplate=hover + "<extra></extra>")


def brain_figure(meshes, volumes_by_tumour, show_expert=True, our_name="OncoTrack"):
    fig = go.Figure()
    soft = dict(ambient=0.45, diffuse=0.8, specular=0.35, roughness=0.55, fresnel=0.9)
    solid = dict(ambient=0.55, diffuse=0.9, specular=0.6, roughness=0.3, fresnel=0.2)

    if meshes["brain"] is not None:
        fig.add_trace(_mesh(meshes["brain"], BRAIN_COLOUR, 0.22, "Brain surface", soft, "Brain"))
    if show_expert and meshes["expert"] is not None:
        fig.add_trace(_mesh(meshes["expert"], EXPERT_COLOUR, 0.35, "Expert tumours", solid, "Expert tumour"))
    if meshes["ours"] is not None:
        fig.add_trace(_mesh(meshes["ours"], OURS_COLOUR, 1.0, our_name + " tumours", solid,
                            our_name + " tumour"))

    # A label floating next to each of our tumours: "T1  0.42 cm³"
    if meshes["centres"]:
        zs, ys, xs, texts = [], [], [], []
        for number, (z, y, x) in meshes["centres"]:
            vol = volumes_by_tumour.get(number)
            zs.append(z + 4); ys.append(y); xs.append(x)
            texts.append("T" + str(number) + ("  " + "{:.2f}".format(vol) + " cm³" if vol is not None else ""))
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="markers+text", text=texts,
                                   textposition="top center", name="Tumour labels", showlegend=False,
                                   marker=dict(size=3, color=HUD, symbol="diamond"),
                                   textfont=dict(family="JetBrains Mono, monospace", size=11, color=HUD),
                                   hoverinfo="text"))

    # The scanner ring: a cyan circle around the middle of the head, plus 4 tick marks
    depth, rows, cols = meshes["size_mm"]
    cz, cy, cx = depth / 2, rows / 2, cols / 2
    r = max(rows, cols) * 0.40
    a = np.linspace(0, 2 * np.pi, 121)
    fig.add_trace(go.Scatter3d(x=cx + r * np.cos(a), y=cy + r * np.sin(a), z=np.full_like(a, cz),
                               mode="lines", line=dict(color=HUD, width=2), opacity=0.45,
                               hoverinfo="skip", showlegend=False))
    for t in np.arange(0, 2 * np.pi, np.pi / 2):
        fig.add_trace(go.Scatter3d(x=[cx + r * np.cos(t), cx + r * 1.08 * np.cos(t)],
                                   y=[cy + r * np.sin(t), cy + r * 1.08 * np.sin(t)], z=[cz, cz],
                                   mode="lines", line=dict(color=HUD, width=4), opacity=0.8,
                                   hoverinfo="skip", showlegend=False))

    hidden = dict(visible=False, showbackground=False)
    fig.update_layout(
        height=520, margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        scene=dict(xaxis=hidden, yaxis=hidden, zaxis=hidden, aspectmode="data", bgcolor="rgba(0,0,0,0)",
                   camera=dict(eye=dict(x=1.15, y=-1.0, z=0.55), up=dict(x=0, y=0, z=1))),
        legend=dict(orientation="h", x=0, y=1.0, font=dict(color="#A5F3FC", size=12),
                    bgcolor="rgba(0,0,0,0)"),
        font=dict(family="JetBrains Mono, monospace", color="#A5F3FC"),
    )

    # "Rotate" button: 48 camera positions round the head, played one after the other
    frames = []
    for k, ang in enumerate(np.linspace(0, 2 * np.pi, 49)[:-1]):
        eye = dict(x=1.5 * np.cos(ang - 0.7), y=1.5 * np.sin(ang - 0.7), z=0.55)
        frames.append(go.Frame(name=str(k), layout=dict(scene_camera=dict(eye=eye, up=dict(x=0, y=0, z=1)))))
    fig.frames = frames
    fig.update_layout(updatemenus=[dict(
        type="buttons", direction="left", x=0, y=0, xanchor="left", yanchor="bottom",
        bgcolor="rgba(8,47,73,0.8)", bordercolor=HUD, font=dict(color="#A5F3FC", size=12),
        buttons=[dict(label="Rotate", method="animate",
                      args=[None, dict(frame=dict(duration=70, redraw=True), transition=dict(duration=0),
                                       fromcurrent=True, mode="immediate")]),
                 dict(label="Stop", method="animate",
                      args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])])
    return fig
