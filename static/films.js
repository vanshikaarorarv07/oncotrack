/**
 * Films: one patient's MRI scans as films standing in a tray, oldest at the
 * back, latest at the front. The film under the pointer stands up and lifts
 * out, its neighbours lean away, and the tumour drawn on it is sized by that
 * scan's measured volume. The read-out names the scan and its volume.
 *
 * Built on the Hairline kernel (@lucasmarkes/hairline, MIT), on the pattern of
 * its Riffle figure: tweens, a stagger by distance, a hit test on static bands
 * along the resting top edges.
 */
const {
  Cam, clamp, facing, fillet, fit, hull, open, poly, proj, rad, ringAt, rrect, run, seg,
  tdone, tset, tval, tween, disposer, mk, place, pointer, reflect, register,
} = HL;

const DEFAULT_FILMS = { labels: ["01", "02", "03"], volumes: [0.62, 1.48, 1.07] };

const W = 84, H = 58, TW = 22, TH = 7, TABS = [8, 31, 54], TK = 1.4;
const REST = -12, BACK = -26, FWD = 18, LIFT = 18;
const WH = 20, WR = 6, WT = 2.4;

/** A run of points ordered left to right on screen. */
const LR = (pts) => (pts[0][0] <= pts[pts.length - 1][0] ? pts : pts.slice().reverse());

/** The tray, which never moves: `far` is painted before the films, `near` after them. */
function tray(P, front, outer, inner, X0, X1, Y1) {
  const far = [
    [poly(hull(ringAt(P, outer, 0).concat(ringAt(P, outer, WH)))), "sil"],
    [poly(ringAt(P, inner, WH)), "nf"],
    [open(ringAt(P, run(inner, (q) => !front(q)), 2.5)), "nf lo"],
  ];
  const iF = LR(ringAt(P, run(inner, front), WH)), oT = LR(ringAt(P, run(outer, front), WH)), oB = LR(ringAt(P, run(outer, front), 0));
  const hx = (X0 + X1) / 2, onFront = (ring) => ring.map((q) => P(q.u, Y1, q.v));
  const near = [
    [poly([...iF, oT[oT.length - 1], ...oB.slice().reverse(), oT[0]]), "fo"],
    [open(oT), "nf lo"],
    [open(iF), "nf"],
    [open([oT[0], ...oB, oT[oT.length - 1]]), "nf sil"],
    [poly(onFront(rrect(hx - 11, 6.5, hx + 11, 12.5, 3, 5))), "nf"],
    [poly(onFront(rrect(hx - 9.4, 8, hx + 9.4, 11, 1.5, 5))), "nf lo"],
  ];
  return { far, near };
}

/** Film i (0 at the back): its filleted outline with a label tab, upright in its own plane. */
function film(i) {
  const t0 = TABS[i % 3];
  const shape = fillet(
    [[0, 0], [W, 0], [W, H], [t0 + TW, H], [t0 + TW, H + TH], [t0, H + TH], [t0, H], [0, H]],
    [1, 1, 3.2, 1.8, 2.4, 2.4, 1.8, 3.2],
  );
  return { t0, shape };
}

/** The outline of a head seen from above, as points in the film's own plane. */
const HEAD = Array.from({ length: 28 }, (_, k) => {
  const a = (k / 28) * Math.PI * 2;
  return [W / 2 + 17 * Math.cos(a), H * 0.5 + 21 * Math.sin(a)];
});

/** Film i leaning th degrees and lifted by `lift`: its paths, and where its tumour sits. */
function pose(P, i, G, shape, th, lift) {
  const yb = i * G, s = Math.sin(rad(th)), c = Math.cos(rad(th));
  const w = (u, v) => P(u, yb + v * s, v * c + lift);
  const wb = (u, v) => P(u, yb + v * s - TK * c, v * c + TK * s + lift);
  return {
    back: poly(shape.map((p) => wb(p[0], p[1]))),
    face: poly(shape.map((p) => w(p[0], p[1]))),
    head: poly(HEAD.map((p) => w(p[0], p[1]))),
    mid: seg(w(W / 2, H * 0.5 - 19), w(W / 2, H * 0.5 + 19)),
    tumour: w(W / 2 + 7, H * 0.5 + 7),
  };
}

function mount({ stage, svg, read }, value, films = DEFAULT_FILMS) {
  const bag = disposer();
  let stag = value;
  const N = films.labels.length;
  const G = N <= 2 ? 26 : N === 3 ? 22 : N === 4 ? 18 : 14;
  const X0 = -5, X1 = W + 5, Y0 = -9, Y1 = (N - 1) * G + 9;

  // The camera is fitted to the tray with a film lifted, so nothing leaves the frame in any pose.
  const C = Cam(45, 0.5, N <= 3 ? 2.3 : N === 4 ? 2.1 : 1.9);
  fit(C, [[X0, Y0, 0], [X1, Y1, -8], [X1, Y0, 0], [X0, Y1, 0], [X0, Y0, H + TH], [X1, Y0, H + TH + LIFT]], 200, 166);
  const P = proj(C), front = facing(C);
  const outer = rrect(X0, Y0, X1, Y1, WR, 6), inner = rrect(X0 + WT, Y0 + WT, X1 - WT, Y1 - WT, WR - WT, 6);
  const paths = tray(P, front, outer, inner, X0, X1, Y1);

  const g = mk("g", {}, svg);
  reflect(svg, g, P, front, outer, 0, 14);
  for (const [d, cls] of paths.far) mk("path", { d, class: cls }, g);

  // The tumour's drawn radius grows with the cube root of its volume, as a sphere's would.
  const vmax = Math.max(...films.volumes, 0.001);
  const cards = [];
  for (let i = 0; i < N; i++) {
    const { t0, shape } = film(i);
    const grp = mk("g", {}, g);
    const back = mk("path", { class: "lo" }, grp), face = mk("path", { class: "sil" }, grp);
    const head = mk("path", { class: "nf lo" }, grp), mid = mk("path", { class: "nf lo" }, grp);
    const v = Math.max(films.volumes[i] || 0, 0);
    const r = v > 0 ? 1 + 3.2 * Math.cbrt(v / vmax) : 0;
    const dot = mk("circle", { r, class: "dot m" }, grp);
    cards.push({ t0, shape, back, face, head, mid, dot, a: tween(REST), z: tween(0) });
  }

  for (const [d, cls] of paths.near) mk("path", { d, class: cls }, g);

  // hit bands: oblique strips along the RESTING top edges. They never move, and nothing draws them.
  const top = (i) => P(W / 2, i * G + H * Math.sin(rad(REST)), H * Math.cos(rad(REST)));
  const c0 = top(0), c1 = top(1), d = [c1[0] - c0[0], c1[1] - c0[1]];
  const px0 = P(0, 0, 0), px1 = P(1, 0, 0), ex = [px1[0] - px0[0], px1[1] - px0[1]];
  const HALF = W / 2 + 6, det = d[0] * ex[1] - d[1] * ex[0];

  function hit([x, y]) {
    const qx = x - c0[0], qy = y - c0[1];
    const s = (qx * ex[1] - qy * ex[0]) / det, r = (d[0] * qy - d[1] * qx) / det;
    if (Math.abs(r) > HALF || s < -0.5 || s > N + 1) return -1;
    return clamp(Math.round(s), 0, N - 1);
  }

  function draw(i, th, lift) {
    const cd = cards[i], q = pose(P, i, G, cd.shape, th, lift);
    cd.back.setAttribute("d", q.back);
    cd.face.setAttribute("d", q.face);
    cd.head.setAttribute("d", q.head);
    cd.mid.setAttribute("d", q.mid);
    place(cd.dot, q.tumour);
  }

  const B = register(stage, (_dt, now) => {
    let moving = false;
    cards.forEach((cd, i) => { draw(i, tval(cd.a, now), tval(cd.z, now)); if (!tdone(cd.a, now) || !tdone(cd.z, now)) moving = true; });
    return moving;
  });
  bag.add(B.unregister);

  // At rest the latest scan carries the one bright mark; a pulled film takes it over.
  const caption = (i) => {
    const v = films.volumes[i];
    return "scan " + films.labels[i] + "   " + (v > 0 ? v.toFixed(2) + " cm³" : "no tumour");
  };
  let act = -2;
  function setActive(a) {
    if (a === act) return;
    const now = performance.now(), from = a >= 0 ? a : act >= 0 ? act : N - 1;
    act = a;
    const lit = a >= 0 ? a : N - 1;
    cards.forEach((cd, i) => {
      const delay = Math.abs(i - from) * stag;
      const th = a < 0 ? REST : i < a ? BACK : i > a ? FWD : 0;
      tset(cd.a, th, now, delay); tset(cd.z, a === i ? LIFT : 0, now, delay);
      cd.face.classList.toggle("hi", i === a);
      cd.dot.classList.toggle("m", i !== lit);
    });
    read.textContent = caption(lit);
    B.wake();
  }
  setActive(-1);

  bag.add(pointer(stage, { move: (p) => setActive(hit(p)), leave: () => setActive(-1) }));
  bag.add(() => svg.replaceChildren());

  return {
    set: (v) => { stag = v; },
    destroy: bag.dispose,
  };
}

if (typeof hairline === "function") {
  hairline({
    name: "films",
    means: "A patient's scans as films in a tray: the one under the pointer lifts out and shows its tumour, sized by volume.",
    rules: [1, 2, 4, 8],
    range: [0, 40, 90],
    tour: [[150, 150], [200, 125], [255, 110], null],
    mount,
  });
}
