# ui.py
# Phase 8 (look): the parts of the dashboard made with HTML + CSS + JavaScript.
# app.py imports 2 functions:
#   page_style()  one soft entrance for the cards, a black "film" plate behind MRI pictures
#   masthead(...) the top of the page: patient title, the moving film-tray drawing,
#                 and the 4 key numbers (they count up once when a patient is chosen)
#
# Look: a medical scanner screen (HUD). Dark background, glowing cyan frames with
#   corner brackets, a faint grid, mono labels, orange-red for OncoTrack's tumours.
#   Every animation stops if the computer asks for less motion.
#
# The film-tray drawing uses the Hairline engine (static/hairline_kernel.js,
# MIT licence, by Lucas Markes). Our own figure is static/films.js: each film is
# one scan of the patient, its tumour dot is sized by the measured volume, and the
# film under the mouse lifts out of the tray.
#
# How the JavaScript gets into Streamlit:
#   st.components.v2.component(name, html=..., css=..., js=...) registers a small
#   custom component. Python sends it data (data={...}); the JavaScript function
#   "export default function (component)" draws it in the page.
# Every animation stops if the computer asks for less motion (prefers-reduced-motion).

import os
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))


def _read(name):
    with open(os.path.join(HERE, "static", name), encoding="utf-8") as f:
        return f.read()


# ---------- 1. Page style (plain CSS) ----------
PAGE_CSS = """
<style>
:root {
  --ease: cubic-bezier(0.22, 1, 0.36, 1);
  --cyan: #22d3ee;
  --cyan-soft: rgba(34, 211, 238, 0.22);
}
/* Page: dark, with a faint scanner grid and a soft cyan light from the top */
.stApp {
  background:
    radial-gradient(ellipse 80% 50% at 50% -10%, rgba(34, 211, 238, 0.10), transparent 70%),
    repeating-linear-gradient(0deg, rgba(34, 211, 238, 0.035) 0 1px, transparent 1px 40px),
    repeating-linear-gradient(90deg, rgba(34, 211, 238, 0.035) 0 1px, transparent 1px 40px),
    #03080c;
}
@keyframes rise {
  from { opacity: 0; transform: translateY(10px); }
  to   { opacity: 1; transform: translateY(0); }
}
/* Every panel: dark glass, a thin cyan frame, and 4 corner brackets like a scanner screen */
[class*="st-key-anim-"] {
  position: relative;
  animation: rise 480ms var(--ease) both;
  background: linear-gradient(180deg, rgba(10, 34, 44, 0.78), rgba(4, 14, 20, 0.88)) !important;
  border: 1px solid var(--cyan-soft) !important;
  box-shadow: inset 0 0 32px rgba(34, 211, 238, 0.06), 0 0 18px rgba(34, 211, 238, 0.05);
}
[class*="st-key-anim-"]::before {
  content: ""; position: absolute; inset: -1px; pointer-events: none; border-radius: inherit;
  background:
    linear-gradient(var(--cyan), var(--cyan)) top left / 16px 2px no-repeat,
    linear-gradient(var(--cyan), var(--cyan)) top left / 2px 16px no-repeat,
    linear-gradient(var(--cyan), var(--cyan)) top right / 16px 2px no-repeat,
    linear-gradient(var(--cyan), var(--cyan)) top right / 2px 16px no-repeat,
    linear-gradient(var(--cyan), var(--cyan)) bottom left / 16px 2px no-repeat,
    linear-gradient(var(--cyan), var(--cyan)) bottom left / 2px 16px no-repeat,
    linear-gradient(var(--cyan), var(--cyan)) bottom right / 16px 2px no-repeat,
    linear-gradient(var(--cyan), var(--cyan)) bottom right / 2px 16px no-repeat;
  filter: drop-shadow(0 0 4px rgba(34, 211, 238, 0.7));
}
.st-key-anim-brain    { animation-delay: 60ms; }
.st-key-anim-brainside{ animation-delay: 110ms; }
.st-key-anim-timeline { animation-delay: 160ms; }
.st-key-anim-changes  { animation-delay: 210ms; }
.st-key-anim-viewer   { animation-delay: 260ms; }
.st-key-anim-pair     { animation-delay: 310ms; }

/* Card titles look like screen labels: mono, capitals, cyan glow */
[class*="st-key-anim-"] h3, [class*="st-key-anim-"] [data-testid="stHeading"] {
  font-family: "Chakra Petch", sans-serif !important;
  text-transform: uppercase; letter-spacing: 0.08em; color: #a5f3fc;
  text-shadow: 0 0 10px rgba(34, 211, 238, 0.45);
}

/* The 3D panel gets a slow scan line moving down over it */
.st-key-anim-brain::after {
  content: ""; position: absolute; left: 8px; right: 8px; top: 0; height: 2px; pointer-events: none;
  background: linear-gradient(90deg, transparent, rgba(34, 211, 238, 0.8), transparent);
  box-shadow: 0 0 12px rgba(34, 211, 238, 0.8);
  animation: sweep 5s linear infinite;
}
@keyframes sweep { from { transform: translateY(20px); opacity: 0; } 10% { opacity: 1; } 90% { opacity: 1; } to { transform: translateY(560px); opacity: 0; } }

/* MRI pictures on a black screen with a cyan edge */
.st-key-anim-viewer img, .st-key-anim-pair img, .st-key-anim-closeup img {
  background: #000;
  border-radius: 4px;
  border: 1px solid rgba(34, 211, 238, 0.35);
  box-shadow: 0 0 22px rgba(34, 211, 238, 0.12);
}
/* Sidebar edge glows a little */
[data-testid="stSidebar"] { border-right: 1px solid rgba(34, 211, 238, 0.25); }

@media (prefers-reduced-motion: reduce) {
  [class*="st-key-anim-"], .st-key-anim-brain::after { animation: none; }
}
</style>
"""


def page_style():
    st.html(PAGE_CSS)


# ---------- 2. Masthead: title + film-tray drawing + key numbers ----------
MAST_HTML = """
<div class="wrap">
  <div class="bar">
    <span class="logo">ONCO<b>/</b>TRACK</span>
    <span class="cell">ACTIVE / SCAN <b class="active"></b></span>
    <span class="cell meter" aria-hidden="true"></span>
    <span class="cell mode"></span>
    <span class="cell clock" aria-hidden="true">00:00:00.000</span>
  </div>
  <header class="mast">
    <div class="lead">
      <p class="tag">MEDICAL ANALYSIS / BRAIN MRI FOLLOW-UP</p>
      <h1 class="title"></h1>
      <p class="line"></p>
      <p class="note"></p>
    </div>
    <figure class="plate">
      <span class="read" aria-live="polite"></span>
      <div class="stage" data-hairline="films" role="img"></div>
      <figcaption>POINT AT A FILM TO LIFT IT OUT</figcaption>
    </figure>
  </header>
  <dl class="stats"></dl>
</div>
"""

MAST_CSS = """
:host {
  --bg: rgba(6, 22, 30, 0.82);
  --text: #d8f3f7;
  --text-2: #8fc9d3;
  --cyan: #22d3ee;
  --cyan-2: #67e8f9;
  --line: rgba(34, 211, 238, 0.25);
  --grew: #f87171;
  --shrank: #34d399;
  --unclear: #fbbf24;
  --font: var(--st-font, "IBM Plex Sans", sans-serif);
  --head: "Chakra Petch", var(--font);
  --mono: var(--st-code-font, "JetBrains Mono", monospace);
  --ease: cubic-bezier(0.22, 1, 0.36, 1);
  /* the Hairline drawing in glowing cyan */
  --hairline-plate: #061820;
  --hairline-hi: #a5f3fc;
  --hairline-edge: #22d3ee;
  --hairline-mid: #0e7490;
  --hairline-lo: #0f3a46;
}
.wrap { font-family: var(--font); color: var(--text); }

/* top status bar, like the scanner software */
.bar {
  display: flex; flex-wrap: wrap; align-items: stretch; gap: 8px; margin-bottom: 20px;
  font: 12px/1 var(--mono); color: var(--text-2); letter-spacing: 0.06em;
}
.logo {
  font: 600 28px/1 var(--head); color: var(--cyan-2); letter-spacing: 0.04em; padding: 6px 14px;
  border: 1px solid var(--line); background: var(--bg);
  text-shadow: 0 0 12px rgba(34, 211, 238, 0.7);
}
.logo b { color: #fb923c; text-shadow: 0 0 12px rgba(251, 146, 60, 0.8); }
.cell { display: flex; align-items: center; gap: 8px; padding: 0 14px; border: 1px solid var(--line); background: var(--bg); }
.cell b { color: var(--cyan-2); font-weight: 500; }
.mode b { color: #34d399; }
.clock { margin-left: auto; color: var(--cyan-2); font-variant-numeric: tabular-nums; }
.meter { gap: 3px; }
.meter i {
  display: block; width: 6px; background: var(--cyan); opacity: 0.85; border-radius: 1px;
  box-shadow: 0 0 6px rgba(34, 211, 238, 0.8);
  transform-origin: bottom; animation: grow 700ms var(--ease) both;
}
.meter i.latest { background: #fb923c; box-shadow: 0 0 6px rgba(251, 146, 60, 0.9); }
@keyframes grow { from { transform: scaleY(0); } to { transform: scaleY(1); } }

.mast {
  position: relative;
  display: grid; grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr); gap: 28px; align-items: center;
}
.lead { animation: rise 480ms var(--ease) both; }
.tag { margin: 0 0 14px; font: 12px/16px var(--mono); letter-spacing: 0.14em; color: var(--cyan); }
.title {
  margin: 0; font: 600 48px/1.05 var(--head); letter-spacing: 0.02em; color: #ecfeff;
  text-shadow: 0 0 18px rgba(34, 211, 238, 0.55); overflow-wrap: break-word; min-width: 0;
}
.line { margin: 14px 0 0; max-width: 38rem; font-size: 17px; line-height: 27px; color: var(--text-2); }
.note {
  margin: 18px 0 0; max-width: 38rem; padding: 8px 12px; font-size: 13px; line-height: 20px; color: #fde68a;
  border-left: 2px solid #fbbf24; background: rgba(251, 191, 36, 0.06);
}

.plate {
  position: relative; margin: 0; padding: 10px 14px 12px;
  background: radial-gradient(circle at 50% 45%, rgba(34, 211, 238, 0.12), transparent 65%), var(--bg);
  border: 1px solid var(--line);
  box-shadow: inset 0 0 30px rgba(34, 211, 238, 0.08);
}
.stage { width: 100%; max-width: 420px; margin: 0 auto; filter: drop-shadow(0 0 5px rgba(34, 211, 238, 0.55)); }
.read {
  position: absolute; top: 10px; right: 14px; z-index: 1;
  font: 12px/16px var(--mono); color: var(--cyan-2); white-space: pre; font-variant-numeric: tabular-nums;
  text-shadow: 0 0 8px rgba(34, 211, 238, 0.7);
}
figcaption { font: 11px/16px var(--mono); letter-spacing: 0.12em; color: var(--text-2); text-align: center; }

.stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 20px 0 0; padding: 0; }
.stat {
  position: relative; padding: 16px 18px; min-width: 0;
  background: var(--bg); border: 1px solid var(--line);
  box-shadow: inset 0 0 24px rgba(34, 211, 238, 0.06);
  animation: rise 480ms var(--ease) both;
}
.stat::before { content: ""; position: absolute; left: -1px; top: -1px; width: 22px; height: 2px; background: var(--cyan); box-shadow: 0 0 8px var(--cyan); }
.stat dt { font: 11px/16px var(--mono); letter-spacing: 0.12em; text-transform: uppercase; color: var(--text-2); }
.stat dd {
  margin: 8px 0 0; font: 600 34px/1 var(--head); color: #ecfeff; font-variant-numeric: tabular-nums;
  text-shadow: 0 0 14px rgba(34, 211, 238, 0.5);
}
.stat .unit { margin-left: 4px; font-size: 15px; font-weight: 400; color: var(--text-2); text-shadow: none; }
.stat .cmp { margin: 8px 0 0; font: 12px/18px var(--mono); color: var(--text-2); font-variant-numeric: tabular-nums; }
.stat dd.grew, .stat dd.new { color: var(--grew); text-shadow: 0 0 14px rgba(248, 113, 113, 0.6); }
.stat dd.shrank, .stat dd.gone { color: var(--shrank); text-shadow: 0 0 14px rgba(52, 211, 153, 0.6); }
.stat dd.unclear { color: var(--unclear); text-shadow: 0 0 14px rgba(251, 191, 36, 0.6); }

@keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }

@media (max-width: 860px) {
  .mast { grid-template-columns: minmax(0, 1fr); gap: 20px; }
  .title { font-size: 36px; }
  .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .clock { margin-left: 0; }
}
@media (prefers-reduced-motion: reduce) { .lead, .stat, .meter i { animation: none; } }
"""

MAST_JS = _read("hairline_kernel.js") + "\n" + _read("films.js") + """

// ---- Streamlit side: fill in the words, count the numbers up, mount the drawing ----
export default function (component) {
  const { data, parentElement } = component
  const $ = (sel) => parentElement.querySelector(sel)
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches

  // textContent (not innerHTML) for every word, so text can never become code
  $(".mode").textContent = "MODE: "
  const modeB = document.createElement("b"); modeB.textContent = data.mode.toUpperCase(); $(".mode").appendChild(modeB)
  $(".active").textContent = data.films.labels[data.films.labels.length - 1] + " / " + String(data.films.labels.length).padStart(2, "0")

  // Little bar meter: one bar per scan, height = that scan's tumour volume (latest in orange)
  const meter = $(".meter"); meter.replaceChildren()
  const vmax = Math.max(...data.films.volumes, 0.001)
  data.films.volumes.forEach((v, i) => {
    const bar = document.createElement("i")
    bar.style.height = (4 + 18 * v / vmax) + "px"
    bar.style.animationDelay = (i * 80) + "ms"
    if (i === data.films.volumes.length - 1) bar.classList.add("latest")
    meter.appendChild(bar)
  })
  $(".title").textContent = data.title
  $(".line").textContent = data.line
  $(".note").textContent = data.note

  // The 4 key numbers. A number counts up once (700 ms, slowing down at the end).
  const stats = $(".stats")
  stats.replaceChildren()
  const timers = []
  data.stats.forEach((s, i) => {
    const box = document.createElement("div"); box.className = "stat"
    box.style.animationDelay = (80 + i * 60) + "ms"
    const dt = document.createElement("dt"); dt.textContent = s.label
    const dd = document.createElement("dd")
    const cmp = document.createElement("p"); cmp.className = "cmp"; cmp.textContent = s.cmp || ""
    if (s.text !== undefined) {
      dd.textContent = s.text
      if (s.tone) dd.classList.add(s.tone)
    } else {
      const num = document.createElement("span"), unit = document.createElement("span")
      unit.className = "unit"; unit.textContent = s.unit || ""
      dd.append(num, unit)
      const target = Number(s.value), dec = s.decimals || 0
      num.textContent = (calm ? target : 0).toFixed(dec)
      if (!calm) {
        const start = performance.now() + i * 50
        const step = (now) => {
          const t = Math.min(Math.max((now - start) / 700, 0), 1)
          num.textContent = (target * (1 - Math.pow(1 - t, 3))).toFixed(dec)
          if (t < 1) timers.push(requestAnimationFrame(step))
        }
        timers.push(requestAnimationFrame(step))
      }
    }
    box.append(dt, dd, cmp)
    stats.appendChild(box)
  })

  // The film tray (Hairline). Styles go into this component's own style scope.
  const stage = $(".stage")
  stage.replaceChildren()
  stage.setAttribute("aria-label", data.figure_label)
  HL.inject(stage.getRootNode())
  const svg = HL.mk("svg", { viewBox: "0 0 400 320", "aria-hidden": "true" }, stage)
  const readOut = $(".read")
  const read = { set textContent(v) { readOut.textContent = v == null ? "" : String(v) }, get textContent() { return readOut.textContent } }
  const handle = mount({ stage, svg, read }, 40, data.films)

  // Session clock in the top bar (time since the page opened), ticking like scanner software
  const clock = $(".clock"), t0 = performance.now()
  const pad = (n, w) => String(Math.floor(n)).padStart(w, "0")
  const tickClock = () => {
    const ms = performance.now() - t0
    clock.textContent = pad(ms / 3600000, 2) + ":" + pad(ms / 60000 % 60, 2) + ":" + pad(ms / 1000 % 60, 2) + "." + pad(ms % 1000, 3)
  }
  tickClock()
  const clockTimer = calm ? 0 : setInterval(tickClock, 53)

  // Clean up when Streamlit redraws the component
  return () => { handle.destroy(); timers.forEach(cancelAnimationFrame); clearInterval(clockTimer) }
}
"""

_MAST = st.components.v2.component("oncotrack_masthead", html=MAST_HTML, css=MAST_CSS, js=MAST_JS)


def masthead(title, line, note, mode, films, stats, figure_label):
    # films: {"labels": ["01", "02"], "volumes": [0.8, 1.2]}  one entry per scan, oldest first
    # stats: list of {"label", "value", "unit", "decimals", "cmp"}  or  {"label", "text", "tone", "cmp"}
    _MAST(data={"title": title, "line": line, "note": note, "mode": mode, "films": films,
                "stats": stats, "figure_label": figure_label}, key="masthead")
