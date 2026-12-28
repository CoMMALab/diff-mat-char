"""A fast viewer: one design under its trajectory as a single HTML file, no Blender.

Takes a mesh file saved by ``diagnose`` (or makes one for a named design) and writes one
self-contained page: the deforming surface drawn with WebGL, coloured by stretch or by
compression, with a time slider, the wrench readout and mouse orbit. Nothing is loaded from
the network; open the file in any browser.

    uv run python -m diff_mat_char.geometry_design.view --mesh runs/thrust6/diagnose/ffd_joint/2.5/mesh_000.npz
    uv run python -m diff_mat_char.geometry_design.view --design "ffd, joint" --size 5
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from diff_mat_char.geometry_design import diagnose, tetmesh

OUT = Path("runs/view")


def surface(tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outward triangles ``(F, 3)`` and mesh lines ``(E, 2)`` of the boundary, as node indices.

    On ten-node elements each boundary face is drawn as four triangles through its mid-edge
    nodes, so the curved faces show.
    """
    faces = tetmesh.boundary_triangles(tets[:, :4])
    if tets.shape[1] != 10:
        lines = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
        return faces, lines
    from diff_vbd.solver.kinematics import TET10_EDGES

    middle: dict[tuple[int, int], int] = {}
    for column, (a, b) in enumerate(TET10_EDGES, start=4):
        low, high = np.minimum(tets[:, a], tets[:, b]), np.maximum(tets[:, a], tets[:, b])
        middle.update(zip(zip(low.tolist(), high.tolist()), tets[:, column].tolist()))

    def mid(a, b):
        return middle[(a, b) if a < b else (b, a)]

    triangles, lines = [], set()
    for a, b, c in faces.tolist():
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        triangles += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        for p, q, r in ((a, ab, b), (b, bc, c), (c, ca, a)):
            lines.update({(min(p, q), max(p, q)), (min(q, r), max(q, r))})
    return np.array(triangles), np.array(sorted(lines))


def node_fields(rest: np.ndarray, tets: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Largest and smallest principal stretch at every node and step, ``(K, V)`` each.

    From the affine map of each element's corners (what the stretch limit is judged by),
    averaged over the elements that share a node.
    """
    count = np.bincount(tets.ravel(), minlength=rest.shape[0]).astype(float)
    largest = np.zeros((positions.shape[0], rest.shape[0]))
    smallest = np.zeros_like(largest)
    for k, frame in enumerate(positions):
        values = np.linalg.svd(diagnose.corner_gradients(rest, tets, frame.astype(float)), compute_uv=False)
        for out, column in ((largest, 0), (smallest, 2)):
            out[k] = np.bincount(tets.ravel(), weights=np.repeat(values[:, column], tets.shape[1]),
                                 minlength=rest.shape[0]) / count
    return largest, smallest


def _b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode()


def page(saved, title: str) -> str:
    """The HTML page for one saved rollout (a mapping as ``diagnose`` writes it)."""
    rest, tets = np.asarray(saved["rest"]), np.asarray(saved["tets"])
    positions = np.asarray(saved["positions"])
    step = float(saved["dt"]) * int(saved["keep_every"])
    triangles, lines = surface(tets)
    used = np.unique(triangles)
    renumber = np.full(rest.shape[0], -1)
    renumber[used] = np.arange(used.size)
    largest, smallest = node_fields(rest, tets, positions)
    low, high = positions.min(axis=(0, 1)), positions.max(axis=(0, 1))
    centre, half = 0.5 * (low + high), 0.5 * float((high - low).max())
    quantized = np.round((positions[:, used] - centre) / half * 32767.0).astype(np.int16)
    stretch_top = float(max(largest[:, used].max(), 1.05))
    compression_bottom = float(min(smallest[:, used].min(), 0.95))
    stretch = np.round(np.clip((largest[:, used] - 1.0) / (stretch_top - 1.0), 0, 1) * 255).astype(np.uint8)
    compression = np.round(np.clip((1.0 - smallest[:, used]) / (1.0 - compression_bottom), 0, 1) * 255).astype(np.uint8)
    held = np.zeros(rest.shape[0], dtype=np.uint8)
    held[np.asarray(saved["base_vertices"])] = 1
    held[np.asarray(saved["moving_vertices"])] = 2
    wrenches = np.vstack([np.zeros(6), np.asarray(saved["wrenches"])])[:: int(saved["keep_every"])]
    data = {
        "title": title, "frames": int(positions.shape[0]), "nodes": int(used.size), "step": step,
        "centre": centre.tolist(), "half": half, "stretchTop": stretch_top, "compressionBottom": compression_bottom,
        "logDet": float(saved["log_det"]), "edge": float(saved["edge_length"]), "elements": int(tets.shape[0]),
        "usage": np.asarray(saved["usage"]).tolist(), "wrenches": np.round(wrenches, 3).tolist(),
        "positions": _b64(quantized), "stretch": _b64(stretch), "compression": _b64(compression),
        "held": _b64(held[used]), "triangles": _b64(renumber[triangles].astype(np.uint32)),
        "lines": _b64(renumber[lines].astype(np.uint32)),
    }
    return _TEMPLATE.replace("__TITLE__", title).replace("__DATA__", json.dumps(data))


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#f6f7f9;--panel:#ffffffee;--ink:#1c2430;--muted:#5b6675;--line:#d5dae1;--accent:#2f5fb3}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--panel:#1d2229ee;--ink:#e7ebf0;--muted:#98a3b3;--line:#333b47;--accent:#7fa8ee}}
*{box-sizing:border-box}html,body{margin:0;height:100%;background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,sans-serif}
canvas{position:fixed;inset:0;width:100%;height:100%;display:block;touch-action:none}
.panel{position:fixed;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
#info{top:12px;left:12px;max-width:330px}#info h1{font-size:15px;margin:0 0 4px}#info p{margin:2px 0;color:var(--muted)}
#read{top:12px;right:12px;font-variant-numeric:tabular-nums}#read table{border-collapse:collapse}#read td{padding:1px 6px;text-align:right}
#read td:first-child{text-align:left;color:var(--muted)}
#bar{left:12px;right:12px;bottom:12px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
#bar input[type=range]{flex:1;min-width:160px;accent-color:var(--accent)}
button,select{font:inherit;color:var(--ink);background:transparent;border:1px solid var(--line);border-radius:6px;padding:4px 10px;cursor:pointer}
label{color:var(--muted);display:flex;gap:5px;align-items:center}
#legend{display:flex;align-items:center;gap:6px;color:var(--muted);font-variant-numeric:tabular-nums}
#ramp{width:120px;height:10px;border-radius:3px;border:1px solid var(--line)}
#time{min-width:64px;font-variant-numeric:tabular-nums}
</style></head><body>
<canvas id="gl"></canvas>
<div class="panel" id="info"><h1 id="title"></h1><p id="meta"></p><p>Drag to orbit, shift-drag or right-drag to pan, wheel to zoom. Grey faces are the two bonded ends.</p></div>
<div class="panel" id="read"><table id="wrench"></table></div>
<div class="panel" id="bar">
<button id="play">Pause</button><input id="slider" type="range" min="0" value="0" step="0.01"><span id="time"></span>
<label>Colour <select id="field"><option value="stretch">stretch</option><option value="compression">compression</option><option value="none">none</option></select></label>
<span id="legend"><span id="lo"></span><span id="ramp"></span><span id="hi"></span></span>
<label><input id="mesh" type="checkbox"> mesh</label>
<label><input id="rest" type="checkbox"> undeformed</label>
<label>Speed <select id="speed"><option>0.25</option><option>0.5</option><option selected>1</option><option>2</option></select></label>
</div>
<script>
const D = __DATA__;
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const canvas = document.getElementById('gl');
const gl = canvas.getContext('webgl2', {antialias: true});
if (!gl) document.body.innerHTML = '<p style="padding:20px">This viewer needs WebGL 2.</p>';
const dark = matchMedia('(prefers-color-scheme:dark)').matches;
const RAMPS = {stretch: [[0.93,0.95,0.98],[0.62,0.76,0.92],[0.26,0.50,0.82],[0.07,0.22,0.52]],
               compression: [[0.99,0.95,0.92],[0.96,0.74,0.58],[0.86,0.44,0.24],[0.55,0.18,0.07]]};
const VS = `#version 300 es
in vec3 p0; in vec3 p1; in float s0; in float s1; in float held;
uniform mat4 view; uniform float mixT; out vec3 world; out float scalar; out float fixedFace;
void main(){ vec3 p = mix(p0, p1, mixT); world = p; scalar = mix(s0, s1, mixT); fixedFace = held; gl_Position = view * vec4(p, 1.0); }`;
const FS = `#version 300 es
precision highp float; in vec3 world; in float scalar; in float fixedFace; out vec4 colour;
uniform vec3 ramp[4]; uniform vec3 eye; uniform float useField; uniform vec4 flat_;
void main(){
  if (flat_.a > 0.0) { colour = flat_; return; }
  vec3 n = normalize(cross(dFdx(world), dFdy(world)));
  vec3 toEye = normalize(eye - world); if (dot(n, toEye) < 0.0) n = -n;
  float t = clamp(scalar, 0.0, 1.0) * 3.0; int i = int(min(floor(t), 2.0));
  vec3 base = mix(ramp[i], ramp[i + 1], t - float(i));
  if (useField < 0.5) base = vec3(0.72, 0.76, 0.82);
  if (fixedFace > 0.5) base = vec3(0.36, 0.38, 0.42);
  float light = 0.66 + 0.34 * max(dot(n, normalize(toEye + vec3(0.3, 0.5, 0.2))), 0.0);
  colour = vec4(base * light, 1.0);
}`;
function shader(type, src){ const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; }
const prog = gl.createProgram(); gl.attachShader(prog, shader(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, FS));
gl.linkProgram(prog); gl.useProgram(prog);
const loc = n => gl.getAttribLocation(prog, n), uni = n => gl.getUniformLocation(prog, n);
function buffer(target, data){ const b = gl.createBuffer(); gl.bindBuffer(target, b); gl.bufferData(target, data, gl.STATIC_DRAW); return b; }
const posBuf = buffer(gl.ARRAY_BUFFER, bytes(D.positions));
const fields = {stretch: buffer(gl.ARRAY_BUFFER, bytes(D.stretch)), compression: buffer(gl.ARRAY_BUFFER, bytes(D.compression))};
const heldBuf = buffer(gl.ARRAY_BUFFER, bytes(D.held));
const tri = new Uint32Array(bytes(D.triangles).buffer), lin = new Uint32Array(bytes(D.lines).buffer);
const triBuf = buffer(gl.ELEMENT_ARRAY_BUFFER, tri), linBuf = buffer(gl.ELEMENT_ARRAY_BUFFER, lin);
for (const n of ['p0','p1','s0','s1','held']) gl.enableVertexAttribArray(loc(n));
const START = new URLSearchParams(location.search).get('t');
let field = 'stretch', frame = START === null ? 0 : Math.max(0, Math.min(D.frames - 1, +START / D.step)), playing = START === null, speed = 1, last = performance.now();
let yaw = -0.9, pitch = 0.35, dist = 3.4, pan = [0, 0];
function attributes(k){
  const a = Math.min(Math.floor(k), D.frames - 1), b = Math.min(a + 1, D.frames - 1);
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
  gl.vertexAttribPointer(loc('p0'), 3, gl.SHORT, true, 6, a * D.nodes * 6);
  gl.vertexAttribPointer(loc('p1'), 3, gl.SHORT, true, 6, b * D.nodes * 6);
  gl.bindBuffer(gl.ARRAY_BUFFER, fields[field === 'none' ? 'stretch' : field]);
  gl.vertexAttribPointer(loc('s0'), 1, gl.UNSIGNED_BYTE, true, 1, a * D.nodes);
  gl.vertexAttribPointer(loc('s1'), 1, gl.UNSIGNED_BYTE, true, 1, b * D.nodes);
  gl.bindBuffer(gl.ARRAY_BUFFER, heldBuf); gl.vertexAttribPointer(loc('held'), 1, gl.UNSIGNED_BYTE, false, 1, 0);
  gl.uniform1f(uni('mixT'), k - a);
}
function matrix(){
  const w = canvas.width, h = canvas.height, f = 1 / Math.tan(0.35), near = 0.05, far = 50;
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  // camera looks at the origin of the normalized model; the specimen's long axis (z) is drawn upright
  const eye = [dist * cp * cy, dist * cp * sy, dist * sp];
  const fwd = eye.map(v => -v / dist), right = [-sy, cy, 0], up = [-sp * cy, -sp * sy, cp];
  const V = [right[0], up[0], -fwd[0], 0, right[1], up[1], -fwd[1], 0, right[2], up[2], -fwd[2], 0,
             -(right[0]*eye[0]+right[1]*eye[1]+right[2]*eye[2]) - pan[0], -(up[0]*eye[0]+up[1]*eye[1]+up[2]*eye[2]) - pan[1], (fwd[0]*eye[0]+fwd[1]*eye[1]+fwd[2]*eye[2]), 1];
  const P = [f * h / w, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0];
  const M = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += P[k * 4 + r] * V[c * 4 + k]; M[c * 4 + r] = s; }
  return {M, eye};
}
function draw(){
  const w = Math.round(canvas.clientWidth * devicePixelRatio), h = Math.round(canvas.clientHeight * devicePixelRatio);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  gl.viewport(0, 0, w, h); const bg = dark ? [0.078, 0.09, 0.11] : [0.965, 0.969, 0.976];
  gl.clearColor(bg[0], bg[1], bg[2], 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
  const {M, eye} = matrix(); gl.uniformMatrix4fv(uni('view'), false, M); gl.uniform3fv(uni('eye'), eye);
  gl.uniform3fv(uni('ramp'), (RAMPS[field] || RAMPS.stretch).flat()); gl.uniform1f(uni('useField'), field === 'none' ? 0 : 1);
  attributes(frame); gl.uniform4f(uni('flat_'), 0, 0, 0, 0);
  gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, triBuf); gl.drawElements(gl.TRIANGLES, tri.length, gl.UNSIGNED_INT, 0);
  gl.disable(gl.POLYGON_OFFSET_FILL);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, linBuf);
  if (document.getElementById('mesh').checked) { gl.uniform4f(uni('flat_'), 0, 0, 0, dark ? 0.55 : 0.35); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawElements(gl.LINES, lin.length, gl.UNSIGNED_INT, 0); gl.disable(gl.BLEND); }
  if (document.getElementById('rest').checked) { attributes(0); const c = dark ? 0.85 : 0.2; gl.uniform4f(uni('flat_'), c, c, c, 0.45);
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.drawElements(gl.LINES, lin.length, gl.UNSIGNED_INT, 0); gl.disable(gl.BLEND); }
}
const slider = document.getElementById('slider'); slider.max = D.frames - 1;
const NAMES = ['Fx','Fy','Fz','Tx','Ty','Tz'], UNITS = ['N','N','N','N mm','N mm','N mm'];
function readout(){
  const k = Math.min(Math.round(frame), D.frames - 1), w = D.wrenches[k];
  document.getElementById('time').textContent = (frame * D.step).toFixed(2) + ' s';
  document.getElementById('wrench').innerHTML = NAMES.map((n, i) => `<tr><td>${n}</td><td>${w[i].toFixed(i < 3 ? 2 : 0)}</td><td>${UNITS[i]}</td><td>peak ${(100 * D.usage[i]).toFixed(0)}% of limit</td></tr>`).join('');
}
function legend(){
  const el = document.getElementById('legend'); el.style.visibility = field === 'none' ? 'hidden' : 'visible';
  if (field === 'none') return; const r = RAMPS[field].map(c => `rgb(${c.map(v => Math.round(v * 255)).join(',')})`);
  document.getElementById('ramp').style.background = `linear-gradient(90deg,${r.join(',')})`;
  document.getElementById('lo').textContent = '1.00';
  document.getElementById('hi').textContent = (field === 'stretch' ? D.stretchTop : D.compressionBottom).toFixed(2) + (field === 'stretch' ? ' largest stretch' : ' smallest stretch');
}
function tick(now){
  if (playing) { frame += Math.max(0, Math.min(0.1, (now - last) / 1000)) / D.step * speed; if (!(frame >= 0) || frame >= D.frames - 1) frame = 0; slider.value = frame; }
  last = now; draw(); readout(); requestAnimationFrame(tick);
}
document.getElementById('title').textContent = D.title;
document.getElementById('meta').textContent = `log det ${D.logDet.toFixed(3)} on this mesh (${D.elements} elements, ${D.edge} mm), ${((D.frames - 1) * D.step).toFixed(1)} s trajectory`;
document.getElementById('play').onclick = e => { playing = !playing; e.target.textContent = playing ? 'Pause' : 'Play'; };
slider.oninput = () => { frame = +slider.value; playing = false; document.getElementById('play').textContent = 'Play'; };
document.getElementById('field').onchange = e => { field = e.target.value; legend(); };
document.getElementById('speed').onchange = e => { speed = +e.target.value; };
let dragging = null;
canvas.addEventListener('pointerdown', e => { dragging = {x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2}; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener('pointermove', e => { if (!dragging) return; const dx = e.clientX - dragging.x, dy = e.clientY - dragging.y; dragging.x = e.clientX; dragging.y = e.clientY;
  if (dragging.pan) { pan[0] -= dx * dist / canvas.clientHeight * 0.75; pan[1] += dy * dist / canvas.clientHeight * 0.75; }
  else { yaw -= dx * 0.008; pitch = Math.max(-1.5, Math.min(1.5, pitch + dy * 0.008)); } });
canvas.addEventListener('pointerup', () => { dragging = null; });
canvas.addEventListener('contextmenu', e => e.preventDefault());
canvas.addEventListener('wheel', e => { e.preventDefault(); dist = Math.max(0.6, Math.min(12, dist * Math.exp(e.deltaY * 0.001))); }, {passive: false});
if (!playing) { document.getElementById('play').textContent = 'Play'; slider.value = frame; }
legend(); requestAnimationFrame(tick);
</script></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mesh", type=Path, help="a mesh file saved by diagnose")
    source.add_argument("--design", help="a saved design (designs.saved_designs): rolled out on a fresh mesh")
    parser.add_argument("--size", type=float, default=5.0, help="mesh size in mm for --design")
    parser.add_argument("--title")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mesh:
        saved = np.load(args.mesh)
        title = args.title or args.mesh.parent.parent.name.replace("_", " ")
        out = args.out or OUT / f"{args.mesh.parent.parent.name}_{args.mesh.parent.name}_{args.mesh.stem}.html"
    else:
        from diff_mat_char.geometry_design import designs

        saved = diagnose.measure(designs.saved_designs()[args.design], args.size)
        title = args.title or args.design
        out = args.out or OUT / f"{diagnose.slug(args.design)}_{args.size:g}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(saved, title))
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
