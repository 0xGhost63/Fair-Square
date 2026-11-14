/**
 * Venom Button — Originkit (Ported to Vanilla JS & WebGL)
 * A glossy black pill that behaves like a symbiote looking for a host.
 */

(function () {
  "use strict";

  /* A cartoon glove pointer, drawn in a 32 x 36 box. Hotspot at (11.5, 1). */
  const GLOVE =
    "M9 14V3.6a2.5 2.5 0 0 1 5 0V12.2a2.2 2.2 0 0 1 4.4 0.4a2.2 2.2 0 0 1 4.4 0.8a2.2 2.2 0 0 1 4.2 1.6V22c0 4-2.6 7-6 7H14.6c-3 0-5.4-1.8-6.6-4.4L4.1 18.6a2.3 2.3 0 0 1 3.6-2.8L9 17.4Z";
  const GLOVE_LINES = "M18.4 12.6V17.2M22.8 13.4V17.6M14 12.2V16.6";
  const CUFF =
    "M12.6 28.6h12.2a1.6 1.6 0 0 1 1.6 1.6v3.4a1.6 1.6 0 0 1-1.6 1.6H12.6a1.6 1.6 0 0 1-1.6-1.6v-3.4a1.6 1.6 0 0 1 1.6-1.6Z";
  const CUFF_LINES = "M15.4 29.2v5.4M18.7 29.2v5.4M22 29.2v5.4";
  const HOT_X = 11.5, HOT_Y = 1;

  const GRIPS = [
    [11.5, 3.6],
    [16.2, 13.2],
    [20.6, 14],
    [24.9, 15.8],
    [5.6, 18],
    [11.5, 10],
    [18.5, 22],
    [18.7, 31.6]
  ];
  const BANDS = [
    [0, 5.6],
    [0, 4.6],
    [0, 4.6],
    [0, 4.4],
    [Math.PI / 4, 4.8],
    [0, 5.6],
    [0.08, 11],
    [0, 15]
  ];

  const ARROW = "M1.5 1.5V23.2L6.6 18.4L10.1 26.4L13.6 24.9L10.2 17.1H17.3Z";
  const ARROW_HOT_X = 1.5, ARROW_HOT_Y = 1.5;
  const ARROW_GRIPS = [
    [2.6, 4.2],
    [2.4, 10],
    [6.5, 7.5],
    [11.5, 12.5],
    [2.4, 17.5],
    [14.5, 16],
    [11.5, 24.2],
    [6.8, 17.5]
  ];
  const ARROW_BANDS = [
    [0, 4],
    [0, 4],
    [-Math.PI / 4, 4],
    [-Math.PI / 4, 4],
    [0, 4],
    [Math.PI / 2, 4],
    [-0.42, 4],
    [0.8, 4]
  ];

  const NATIVE_GRIPS = [
    [0, 0], [5, 7], [-4, 6], [8, 13],
    [-2, 12], [3, 3], [6, 18], [0, 16]
  ];
  const NATIVE_BANDS = [
    [0, 0], [0, 0], [0, 0], [0, 0],
    [0, 0], [0, 0], [0, 0], [0, 0]
  ];

  const MS = 7;
  const NP = 12;
  const MSPK = 8;
  const MDROP = 6;

  const VERT = `attribute vec2 a;void main(){gl_Position=vec4(a,0.,1.);}`;

  const FRAG = `precision highp float;
uniform vec2 uRes;
uniform float uDpr;
uniform vec4 uPill;
uniform vec4 uPts[${MS * NP}];
uniform vec4 uBox[${MS}];
uniform float uCount;
uniform vec4 uSpk[${MSPK}];
uniform vec4 uSpkR[${MSPK}];
uniform vec4 uDrop[${MDROP}];
uniform vec4 uMound;
uniform vec2 uMoundR;
uniform float uLean;
uniform vec3 uBase;
uniform vec3 uShine;
uniform float uRim;
uniform float uGlint;
uniform float uShadow;

vec2 smin(vec2 a, vec2 b, float k){
  float h = clamp(0.5 + 0.5 * (b.x - a.x) / k, 0.0, 1.0);
  return vec2(mix(b.x, a.x, h) - k * h * (1.0 - h), mix(b.y, a.y, h));
}

float cone(vec2 p, vec2 a, vec2 b, float ra, float rb, out float r){
  vec2 pb = b - a;
  p -= a;
  float h = dot(pb, pb);
  float t = clamp(dot(p, pb) / (h + 1e-4), 0.0, 1.0);
  r = mix(ra, rb, t);
  float bb = ra - rb;
  if (h <= bb * bb + 1e-3) {
    return ra > rb ? length(p) - ra : length(p - pb) - rb;
  }
  vec2 q = vec2(dot(p, vec2(pb.y, -pb.x)), dot(p, pb)) / h;
  q.x = abs(q.x);
  vec2 c = vec2(sqrt(h - bb * bb), bb);
  float k = c.x * q.y - c.y * q.x;
  float m = dot(c, q);
  float n = dot(q, q);
  if (k < 0.0) return sqrt(h * n) - ra;
  if (k > c.x) return sqrt(h * (n + 1.0 - 2.0 * q.y)) - rb;
  return m - ra;
}

vec2 field(vec2 p){
  float rr = uPill.w * 0.5;
  vec2 c = vec2(uPill.x + uPill.z * 0.5, uPill.y + rr);
  float a = max(0.0, uPill.z * 0.5 - rr);
  vec2 q = p - c;
  vec2 body = vec2(length(q - vec2(clamp(q.x, -a, a), 0.0)) - rr, rr);
  float r;
  if (uMoundR.x > 0.01) {
    float dm = cone(p, uMound.xy, uMound.zw, uMoundR.x, uMoundR.y, r);
    body = smin(body, vec2(dm, rr), 14.0);
  }
  vec2 st = vec2(1e5, 2.0);
  for (int s = 0; s < ${MS}; s++) {
    if (float(s) >= uCount) break;
    vec4 bx = uBox[s];
    vec2 ob = max(max(bx.xy - p, p - bx.zw), 0.0);
    if (dot(ob, ob) > 400.0) continue;
    vec2 one = vec2(1e5, 2.0);
    for (int i = 0; i < ${NP - 1}; i++) {
      vec4 A = uPts[s * ${NP} + i];
      vec4 B = uPts[s * ${NP} + i + 1];
      if (length(p - (A.xy + B.xy) * 0.5) - 0.5 * length(B.xy - A.xy) - max(A.z, B.z) > one.x) continue;
      float d = cone(p, A.xy, B.xy, A.z, B.z, r);
      if (d < one.x) one = vec2(d, r + 0.3);
    }
    st = smin(st, one, 3.5);
  }
  for (int k = 0; k < ${MSPK}; k++) {
    if (uSpkR[k].y < 0.5) continue;
    float d = cone(p, uSpk[k].xy, uSpk[k].zw, uSpkR[k].x, 0.35, r);
    st = smin(st, vec2(d, r + 1.0), 3.0);
  }
  for (int k = 0; k < ${MDROP}; k++) {
    if (uDrop[k].w < 0.5) continue;
    st = smin(st, vec2(length(p - uDrop[k].xy) - uDrop[k].z, uDrop[k].z), 5.0);
  }
  vec2 res = smin(body, st, 11.0);
  res.y = max(res.y, body.y * clamp(-body.x / 6.0, 0.0, 1.0));
  return res;
}

float dist(vec2 p){ return field(p).x; }

float env(vec3 R){
  R.x += uLean * 0.18;
  float up = -R.y;
  float e = 0.015;
  e += smoothstep(0.3, 0.5, up) * smoothstep(0.75, 0.55, up) * smoothstep(0.8, 0.5, abs(R.x)) * 2.6;
  e += smoothstep(0.8, 0.95, up) * 0.6;
  e += smoothstep(-0.5, -0.7, R.x) * smoothstep(0.5, 0.25, abs(R.y)) * 1.1;
  e += smoothstep(0.6, 0.85, R.x) * smoothstep(0.6, 0.2, abs(R.y)) * 0.5;
  e += smoothstep(0.25, 0.7, R.y) * 1.25;
  return e;
}

void main(){
  vec2 p = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y) / uDpr;
  vec2 f = field(p);
  float d = f.x;
  float aa = clamp(0.5 - d * uDpr, 0.0, 1.0);

  float sh = 0.0;
  if (aa < 1.0 && uShadow > 0.0 && d < 30.0) {
    float ds = dist(p - vec2(2.0, 9.0));
    sh = (1.0 - smoothstep(-4.0, 16.0, ds)) * uShadow;
  }

  vec3 col = vec3(0.0);
  if (aa > 0.0) {
    float B = max(f.y, 0.8);
    float s = clamp(-d, 0.0, B);
    float z = sqrt(max(1e-3, s * (2.0 * B - s)));
    float slope = min((B - s) / z, 6.0);
    float e = 0.5;
    vec2 g = vec2(dist(p + vec2(e, 0.0)) - d, dist(p + vec2(0.0, e)) - d);
    g = length(g) > 1e-6 ? normalize(g) : vec2(0.0);
    vec3 n = normalize(vec3(g * slope, 1.0));
    vec3 R = reflect(vec3(0.0, 0.0, -1.0), n);
    float fres = 0.05 + 0.95 * pow(1.0 - max(n.z, 0.0), 3.0);
    col = uBase + min(env(R) * fres * uRim, 1.0) * uShine;
    col += pow(max(dot(R, normalize(vec3(-0.35, -0.75, 0.56))), 0.0), 70.0) * 1.2 * uGlint;
    col += pow(max(dot(R, normalize(vec3(0.55, -0.35, 0.76))), 0.0), 140.0) * 0.55 * uGlint;
  }
  float alpha = aa + (1.0 - aa) * sh;
  gl_FragColor = vec4(col * aa, alpha);
}`;

  const ADVANCED = {
    hover: 50,
    grain: 0,
    vignette: 0,
    sense: 290,
    release: 215,
    shine: "#EDF0F7",
    rim: 100,
    glint: 100,
    shadow: 20,
    gloveScale: 155,
    pressScale: 96,
    strandWidth: 100,
    pulse: 24,
    stretchThin: 50,
    gravity: 260,
    damping: 92,
    snapDamping: 86,
    sway: 14,
    dart: 28,
    lungeMs: 300,
    coil: 13,
    coilAngle: 468,
    mound: 100,
    recoil: 90,
    spikes: 100,
    drops: 0,
    skinInMs: 2000,
    skinOutMs: 700,
    lingerMs: 1700,
    fingerLift: 52,
    ghostDelayMs: 2500,
    hairs: true,
    webs: true
  };

  const GOO_FALLBACK = [0.008, 0.008, 0.01];
  const SHINE_FALLBACK = [0.93, 0.94, 0.97];

  function parseRgb(raw) {
    if (typeof raw !== "string") return null;
    let s = raw.trim();
    const hex = /^#([0-9a-f]{3,8})$/i.exec(s);
    if (hex) {
      let h = hex[1];
      if (h.length === 3 || h.length === 4) h = h.slice(0, 3).split("").map(c => c + c).join("");
      if (h.length < 6) return null;
      return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16) / 255);
    }
    const fn = /^rgba?\(([^)]*)\)$/i.exec(s);
    if (fn) {
      const p = fn[1].split(/[\s,/]+/).filter(Boolean).map(parseFloat);
      if (p.length >= 3 && p.slice(0, 3).every(Number.isFinite)) return [p[0] / 255, p[1] / 255, p[2] / 255];
    }
    return null;
  }

  function toRgb(input, fallback) {
    const c = parseRgb(input);
    return c || fallback;
  }

  function mixRgb(a, b, t) {
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
  }

  function cssRgb(c, a = 1) {
    return `rgba(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)},${a})`;
  }

  function num(v, fallback, lo, hi) {
    const n = typeof v === "number" && Number.isFinite(v) ? v : fallback;
    return Math.max(lo, Math.min(hi, n));
  }

  function initVenomButton() {
    const stage = document.getElementById("venomStage");
    const btn = document.getElementById("submitBtn");
    const glc = document.getElementById("venomGlCanvas");
    const hc = document.getElementById("venomHandCanvas");

    if (!stage || !btn || !glc || !hc) return;

    const hx = hc.getContext("2d");
    if (!hx) return;

    const reduced = !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

    // WebGL Init
    const gl = glc.getContext("webgl", { premultipliedAlpha: true, antialias: false, alpha: true });
    let prog = null;
    let quad = null;

    if (gl) {
      const sh = (t, src) => {
        const s = gl.createShader(t);
        if (!s) return null;
        gl.shaderSource(s, src);
        gl.compileShader(s);
        return s;
      };
      const vs = sh(gl.VERTEX_SHADER, VERT);
      const fs = sh(gl.FRAGMENT_SHADER, FRAG);
      const p = gl.createProgram();
      if (p && vs && fs) {
        gl.attachShader(p, vs);
        gl.attachShader(p, fs);
        gl.linkProgram(p);
        if (gl.getProgramParameter(p, gl.LINK_STATUS)) {
          prog = p;
        } else {
          gl.deleteProgram(p);
        }
      }
    }

    if (!gl || !prog) {
      btn.classList.add("fallback");
      return;
    }
    btn.classList.remove("fallback");

    gl.useProgram(prog);
    const uni = n => {
      const loc = gl.getUniformLocation(prog, n);
      return loc;
    };

    const U = {
      uRes: uni("uRes"), uDpr: uni("uDpr"), uPill: uni("uPill"), uPts: uni("uPts"), uBox: uni("uBox"), uCount: uni("uCount"),
      uSpk: uni("uSpk"), uSpkR: uni("uSpkR"), uDrop: uni("uDrop"), uMound: uni("uMound"), uMoundR: uni("uMoundR"),
      uLean: uni("uLean"), uBase: uni("uBase"), uShine: uni("uShine"), uRim: uni("uRim"), uGlint: uni("uGlint"),
      uShadow: uni("uShadow"),
    };

    quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quad);
    const aLoc = gl.getAttribLocation(prog, "a");
    gl.enableVertexAttribArray(aLoc);
    gl.vertexAttribPointer(aLoc, 2, gl.FLOAT, false, 0, 0);

    const quadData = new Float32Array(8);
    const pts = new Float32Array(MS * NP * 4);
    const box = new Float32Array(MS * 4);
    const spk = new Float32Array(MSPK * 4);
    const spkR = new Float32Array(MSPK * 4);
    const drp = new Float32Array(MDROP * 4);

    let w = 0, h = 0, dpr = 1;
    let glScale = 1;
    let slow = 16, slowN = 0;
    let lastGlKey = "";
    let ovDirty = true;

    const gloveP = new Path2D(GLOVE);
    const gloveL = new Path2D(GLOVE_LINES);
    const cuffP = new Path2D(CUFF);
    const cuffL = new Path2D(CUFF_LINES);
    const handClip = new Path2D();
    handClip.addPath(gloveP);
    handClip.addPath(cuffP);

    const arrowP = new Path2D(ARROW);

    const SHAPES = {
      glove: {
        shadow: [gloveP, cuffP],
        fill: [cuffP, gloveP],
        stroke: [[cuffP, 1.9], [cuffL, 1.1], [gloveP, 1.9], [gloveL, 1.1]],
        clip: handClip,
        grips: GRIPS,
        bands: BANDS,
        hot: [HOT_X, HOT_Y],
        mid: [16, 18],
        creep: [17, 20],
      },
      arrow: {
        shadow: [arrowP],
        fill: [arrowP],
        stroke: [[arrowP, 1.5]],
        clip: arrowP,
        grips: ARROW_GRIPS,
        bands: ARROW_BANDS,
        hot: [ARROW_HOT_X, ARROW_HOT_Y],
        mid: [7.5, 14],
        creep: [7, 14],
      },
    };

    let pressed = false;
    let press = 1, pressV = 0;

    const pill = { x: 0, y: 0, w: 0, h: 0, r: 0, ls: 0, P: 1 };
    const measure = () => {
      const bw = btn.offsetWidth, bh = btn.offsetHeight;
      pill.w = bw * press; pill.h = bh * press;
      pill.x = btn.offsetLeft + (bw - pill.w) / 2;
      pill.y = btn.offsetTop + (bh - pill.h) / 2;
      pill.r = pill.h / 2;
      pill.ls = Math.max(0, pill.w - pill.h);
      pill.P = 2 * pill.ls + 2 * Math.PI * pill.r || 1;
    };

    const at = s => {
      const { x, y, w: W, h: H, r, ls, P } = pill;
      s = ((s % P) + P) % P;
      if (s < ls) return { x: x + r + s, y, nx: 0, ny: -1 };
      s -= ls;
      if (s < Math.PI * r) {
        const a = -Math.PI / 2 + s / r;
        return { x: x + W - r + Math.cos(a) * r, y: y + r + Math.sin(a) * r, nx: Math.cos(a), ny: Math.sin(a) };
      }
      s -= Math.PI * r;
      if (s < ls) return { x: x + W - r - s, y: y + H, nx: 0, ny: 1 };
      s -= ls;
      const a = Math.PI / 2 + s / r;
      return { x: x + r + Math.cos(a) * r, y: y + r + Math.sin(a) * r, nx: Math.cos(a), ny: Math.sin(a) };
    };

    const nearest = (qx, qy) => {
      const { x, w: W, r, ls } = pill;
      const cy = pill.y + r;
      const cx = Math.max(x + r, Math.min(x + W - r, qx));
      const dist = Math.hypot(qx - cx, qy - cy) - r;
      let s;
      if (qx > x + W - r) s = ls + (Math.atan2(qy - cy, qx - cx) + Math.PI / 2) * r;
      else if (qx < x + r) {
        let a = Math.atan2(qy - cy, qx - cx);
        if (a < -Math.PI / 2) a += Math.PI * 2;
        s = 2 * ls + Math.PI * r + (a - Math.PI / 2) * r;
      } else s = qy < cy ? qx - (x + r) : ls + Math.PI * r + (x + W - r - qx);
      return { s, dist };
    };

    const loopDiff = (a, b) => {
      const P = pill.P;
      let d = (b - a) % P;
      if (d > P / 2) d -= P;
      if (d < -P / 2) d += P;
      return d;
    };

    const fit = () => {
      dpr = Math.min(2, window.devicePixelRatio || 1);
      w = stage.offsetWidth; h = stage.offsetHeight;
      hc.width = Math.max(1, Math.round(w * dpr));
      hc.height = Math.max(1, Math.round(h * dpr));
      glc.width = Math.max(1, Math.round(w * dpr * glScale));
      glc.height = Math.max(1, Math.round(h * dpr * glScale));
      gl.viewport(0, 0, glc.width, glc.height);
      lastGlKey = "";
      measure();
    };

    const ptr = { x: -999, y: -999, inside: false, last: 0, touch: false, down: false, upAt: 0 };
    let touched = false;

    const place = e => {
      const rect = stage.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      ptr.x = x;
      ptr.y = y;
      ptr.inside = ptr.x >= 0 && ptr.y >= 0 && ptr.x <= w && ptr.y <= h;
      if (ptr.inside) { touched = true; ptr.last = performance.now(); }
    };

    const onMove = e => {
      if (e.pointerType === "touch") {
        if (!ptr.down || !e.isPrimary) return;
        ptr.touch = true;
      } else ptr.touch = false;
      place(e);
    };

    const onDown = e => {
      if ((e.target === btn || btn.contains(e.target)) && !reduced && !btn.disabled) pressed = true;
      if (e.pointerType !== "touch" || !e.isPrimary) return;
      ptr.touch = true;
      ptr.down = true;
      place(e);
    };

    const onUp = e => {
      pressed = false;
      if (e.pointerType !== "touch" || !e.isPrimary || !ptr.down) return;
      ptr.down = false;
      ptr.upAt = performance.now();
      if (e.type === "pointercancel") { ptr.inside = false; ptr.last = ptr.upAt; }
    };

    const onLeave = () => { if (!ptr.touch) ptr.inside = false; };
    const onKeyDown = e => { if ((e.key === " " || e.key === "Enter") && !reduced) pressed = true; };
    const onKeyUp = () => { pressed = false; };

    stage.addEventListener("pointermove", onMove, { passive: true });
    stage.addEventListener("pointerdown", onDown, { passive: true });
    stage.addEventListener("pointerleave", onLeave);
    window.addEventListener("pointerup", onUp, { passive: true });
    window.addEventListener("pointercancel", onUp, { passive: true });
    btn.addEventListener("keydown", onKeyDown);
    btn.addEventListener("keyup", onKeyUp);
    btn.addEventListener("blur", onKeyUp);

    // Ghost Autoplay
    const GHOST = [
      [0.5, 0.8, 1.1], [0.36, 0.74, 1.0], [0.6, 0.82, 0.9], [0.8, 0.64, 0.55], [0.98, 0.97, 1.4],
      [0.86, 0.28, 1.1], [0.7, 0.18, 1.0], [0.5, 0.12, 1.0], [0.3, 0.2, 0.55], [0.03, 0.04, 1.4],
      [0.16, 0.58, 1.1], [0.32, 0.86, 1.0],
    ];
    const ghostTotal = GHOST.reduce((a, p) => a + p[2], 0);
    const ghostAt = t => {
      let u = t % ghostTotal, i = 0;
      while (u > GHOST[i][2]) { u -= GHOST[i][2]; i++; }
      const f = u / GHOST[i][2];
      const p = k => GHOST[(k + GHOST.length) % GHOST.length];
      const p0 = p(i - 1), p1 = p(i), p2 = p(i + 1), p3 = p(i + 2);
      const e = f * f * (3 - 2 * f);
      const cr = (a, b, c, d) =>
        0.5 * (2 * b + (-a + c) * e + (2 * a - 5 * b + 4 * c - d) * e * e + (-a + 3 * b - 3 * c + d) * e * e * e);
      const gw = Math.min(w, 840), gh = Math.min(h, 420);
      return { x: (w - gw) / 2 + cr(p0[0], p1[0], p2[0], p3[0]) * gw, y: (h - gh) / 2 + cr(p0[1], p1[1], p2[1], p3[1]) * gh };
    };

    // State
    let mode = "idle";
    let violentSnap = false;
    let grow = 0;
    let seekF = 0;
    let list = [];
    let webs = [];
    const spikes = [];
    const drops = [];
    let near = { s: 0, dist: 999 };
    let hand = { x: -999, y: -999 };
    let anchor = { x: 0, y: 0 };
    let stretch = 0;
    let mound = 0, moundV = 0, moundS = 0;
    let moundDir = { x: 0, y: 1 };
    let lean = 0;
    let sc = 1.55;
    let drawn = true;
    let shape = SHAPES.glove;
    let grips = GRIPS;
    let bands = BANDS;
    const coat = new Float32Array(GRIPS.length);

    const gripAt = g =>
      drawn ? { x: hand.x + (g[0] - shape.hot[0]) * sc, y: hand.y + (g[1] - shape.hot[1]) * sc } : { x: hand.x + g[0], y: hand.y + g[1] };

    const spawn = () => {
      list = [];
      const main = Math.max(2, Math.min(MS, Math.round(num(7, 7, 2, MS))));
      const total = main * 2 - 1;
      const root = at(near.s);
      for (let k = 0; k < total; k++) {
        const hair = k % 2 === 1;
        const mi = Math.floor(k / 2);
        const g = hair
          ? [(grips[mi % grips.length][0] + grips[(mi + 1) % grips.length][0]) / 2, (grips[mi % grips.length][1] + grips[(mi + 1) % grips.length][1]) / 2]
          : grips[mi % grips.length];
        list.push({
          x: new Float32Array(NP).fill(root.x), y: new Float32Array(NP).fill(root.y),
          px: new Float32Array(NP).fill(root.x), py: new Float32Array(NP).fill(root.y),
          spread: (k / (total - 1)) * 2 - 1 + (Math.random() - 0.5) * 0.15,
          s: near.s,
          slack: 1.02 + Math.random() * (hair ? 0.2 : 0.12),
          width: hair ? 0.5 : 0.8 + Math.random() * 0.45,
          grip: g,
          band: hair ? [0, 0] : bands[mi % bands.length],
          gi: hair ? -1 : mi % grips.length,
          reachK: hair ? 0.35 : 0.55 + Math.random() * 0.4,
          ex: root.x, ey: root.y,
          follow: 9 + Math.random() * 8,
          seg: 0, phase: Math.random() * 10, hair,
        });
      }
      webs = [];
      for (let k = 0; k < list.length - 1; k++) {
        const count = 1 + Math.floor(Math.random() * 2);
        for (let c = 0; c < count; c++) {
          const i = 3 + Math.floor(Math.random() * (NP - 5));
          const j = Math.max(2, Math.min(NP - 2, i + Math.round((Math.random() - 0.5) * 3)));
          webs.push([k, k + 1, i, j, (Math.random() - 0.5) * 5]);
        }
      }
      grow = 0;
      mode = "seek";
    };

    const snap = violent => {
      if (mode === "idle" || mode === "snap") return;
      mode = "snap";
      violentSnap = violent;
      if (!violent) return;
      moundV -= num(ADVANCED.recoil, 90, 0, 400);
      const spikeK = num(ADVANCED.spikes, 100, 0, 300) / 100;
      const dropP = num(ADVANCED.drops, 60, 0, 100) / 100;
      const seen = new Set();
      for (const st of list) {
        if (st.hair) continue;
        const key = Math.round(st.s / 8);
        if (seen.has(key) || spikes.length >= MSPK) continue;
        seen.add(key);
        if (spikeK > 0)
          spikes.push({ s: st.s, tilt: (Math.random() - 0.5) * 0.8, len: (10 + Math.random() * 16) * spikeK, age: 0, life: 1.1 + Math.random() * 0.6 });
        if (Math.random() < dropP && drops.length < MDROP) {
          const i = 4 + Math.floor(Math.random() * 4);
          const root = at(st.s);
          drops.push({ x: st.x[i], y: st.y[i], vx: (root.x - st.x[i]) * 2, vy: (root.y - st.y[i]) * 2 - 40, r: 2 + Math.random() * 2.2, age: 0 });
        }
      }
    };

    let raf = 0;
    let prev = -1;
    let t0 = -1;

    const draw = now => {
      const dt = prev < 0 ? 0 : Math.min(0.033, (now - prev) / 1000);
      const frameMs = prev < 0 ? 16 : now - prev;
      prev = now;
      if (t0 < 0) t0 = now;
      if (!w || !h) return;

      drawn = false;
      shape = SHAPES.glove;
      grips = NATIVE_GRIPS;
      bands = NATIVE_BANDS;
      sc = 1;
      const hk = num(ADVANCED.hover, 50, 0, 100) / 50;
      const goo = toRgb("#020203", GOO_FALLBACK);
      const shine = toRgb(ADVANCED.shine, SHINE_FALLBACK);
      const thinK = num(ADVANCED.stretchThin, 50, 0, 90) / 100;
      const widthK = num(ADVANCED.strandWidth, 100, 20, 300) / 100;

      const pressTo = pressed ? num(ADVANCED.pressScale, 96, 50, 100) / 100 : 1;
      for (let i = 0; i < 4; i++) {
        const q = dt / 4;
        pressV += (420 * (pressTo - press) - 18 * pressV) * q;
        press += pressV * q;
      }
      if (Math.abs(press - 1) < 1e-4 && Math.abs(pressV) < 1e-3) { press = 1; pressV = 0; }
      const transform = press === 1 ? "" : `scale(${press})`;
      if (btn.style.transform !== transform) btn.style.transform = transform;
      measure();

      const time = (now - t0) / 1000;

      if (ptr.touch && !ptr.down && ptr.inside && now - ptr.upAt > num(ADVANCED.lingerMs, 1700, 0, 10000)) {
        ptr.inside = false; ptr.last = now;
      }

      const ghost = false;
      let present = ptr.inside;
      hand = { x: ptr.x, y: ptr.touch ? ptr.y - num(ADVANCED.fingerLift, 52, 0, 200) : ptr.y };

      if (stage.style.cursor !== "") stage.style.cursor = "";
      if (btn.style.cursor !== "pointer") btn.style.cursor = "pointer";

      anchor = { x: hand.x, y: hand.y };
      near = nearest(anchor.x, anchor.y);
      const D = Math.max(0, near.dist);
      const dk = ptr.touch ? Math.max(0.55, Math.min(1, w / 560)) : 1;
      const sn = num(ADVANCED.sense, 290, 0, 2000) * dk * hk;
      const rc = num(140, 140, 0, 2000) * hk;
      const rl = num(ADVANCED.release, 215, 0, 2000) * hk;
      const cx = pill.x + pill.w / 2;

      lean += ((present ? Math.max(-1, Math.min(1, (hand.x - cx) / (pill.w * 1.5))) * Math.min(1, hk) : 0) - lean) * Math.min(1, dt * 4);

      if (!reduced) {
        if (mode === "idle" && present && D < sn) spawn();
        else if (mode === "snap" && !violentSnap && present && D < sn) mode = "seek";
        else if (mode === "seek" && (!present || D > sn + 25)) snap(false);
        else if (mode === "seek" && D < rc) { mode = "grow"; grow = 0; }
        else if ((mode === "grow" || mode === "hold") && (!present || D > rl)) snap(true);
      }

      const holding = mode === "hold" || mode === "grow";
      const seeking = mode === "seek";
      const fT = seeking ? Math.max(0, Math.min(1, (sn - D) / Math.max(1, sn - rc))) : holding ? 1 : 0;
      seekF += (fT - seekF) * Math.min(1, dt * 5);
      stretch = holding ? Math.min(1, D / Math.max(1, rl)) : 0;
      if (mode === "grow") {
        grow = Math.min(1, grow + dt / (num(ADVANCED.lungeMs, 300, 50, 3000) / 1000));
        if (grow >= 1) mode = "hold";
      }

      // Physics Simulation
      const gravity = num(ADVANCED.gravity, 260, 0, 2000);
      const swayAmp = num(ADVANCED.sway, 14, 0, 100);
      const dartK = num(ADVANCED.dart, 28, 0, 100) / 100;
      const coilPx = num(ADVANCED.coil, 13, 0, 60);
      const coilRad = (num(ADVANCED.coilAngle, 468, 0, 1440) * Math.PI) / 180;
      const spreadPx = Math.max(14, Math.min(pill.w * 0.3, D * 0.4 + 14)) * (seeking ? 0.65 : 1);
      let alive = 0;

      for (const st of list) {
        const target = near.s + st.spread * spreadPx;
        st.s += loopDiff(st.s, target) * Math.min(1, dt * (mode === "snap" ? 1.5 : 6));
        const root = at(st.s);
        const rx = root.x - root.nx * 3, ry = root.y - root.ny * 3;
        let pinTip = false;
        const gp = gripAt(st.grip);
        if (seeking) {
          const vx = gp.x - rx, vy = gp.y - ry;
          const vl = Math.hypot(vx, vy) || 1;
          const ease = seekF * seekF * (3 - 2 * seekF);
          const dart = Math.pow(Math.max(0, Math.sin(time * 1.9 + st.phase * 3.1)), 10) * dartK;
          const len = Math.max(3, vl * st.reachK * 0.85 * ease * (1 + dart));
          const sway = Math.sin(time * 2.7 + st.phase) * (3 + 9 * ease) + Math.sin(time * 5.3 + st.phase * 2) * 2 * ease;
          const tx = rx + (vx / vl) * len - (vy / vl) * sway;
          const ty = ry + (vy / vl) * len + (vx / vl) * sway;
          const k = 1 - Math.exp(-dt * 6);
          st.ex += (tx - st.ex) * k;
          st.ey += (ty - st.ey) * k;
          pinTip = true;
          st.seg = (Math.hypot(st.ex - rx, st.ey - ry) * (st.slack + 0.06)) / (NP - 1);
        } else if (holding) {
          let gx = gp.x, gy = gp.y;
          if (mode === "grow") {
            const coil = Math.pow(1 - grow, 1.6) * (st.hair ? coilPx * 0.54 : coilPx);
            const a = st.phase + grow * coilRad;
            gx += Math.cos(a) * coil;
            gy += Math.sin(a) * coil * 0.8;
          }
          const k = 1 - Math.exp(-dt * (mode === "grow" ? 20 + st.follow : st.follow * 1.4));
          st.ex += (gx - st.ex) * k;
          st.ey += (gy - st.ey) * k;
          pinTip = true;
          st.seg = (Math.hypot(st.ex - rx, st.ey - ry) * st.slack) / (NP - 1);
        } else {
          st.seg *= Math.exp(-dt * 5.5);
          if (st.seg * (NP - 1) > 1.5) alive++;
        }
        const damp = mode === "snap" ? num(ADVANCED.snapDamping, 86, 0, 99) / 100 : num(ADVANCED.damping, 92, 0, 99) / 100;
        for (let i = 1; i < NP; i++) {
          const vx = (st.x[i] - st.px[i]) * damp, vy = (st.y[i] - st.py[i]) * damp;
          st.px[i] = st.x[i]; st.py[i] = st.y[i];
          const mid = Math.sin((i / (NP - 1)) * Math.PI);
          const wx = Math.sin(time * 1.6 + st.phase + i * 0.55) * swayAmp * mid;
          const wy = Math.cos(time * 1.3 + st.phase * 1.3 + i * 0.45) * swayAmp * mid;
          st.x[i] += vx + wx * dt * dt;
          st.y[i] += vy + (gravity + wy) * dt * dt;
        }
        st.x[0] = st.px[0] = rx; st.y[0] = st.py[0] = ry;
        if (pinTip) { st.x[NP - 1] = st.ex; st.y[NP - 1] = st.ey; }
        const len = Math.max(0.01, st.seg);
        for (let it = 0; it < 14; it++) {
          for (let i = 0; i < NP - 1; i++) {
            const dx = st.x[i + 1] - st.x[i], dy = st.y[i + 1] - st.y[i];
            const d = Math.hypot(dx, dy) || 0.0001;
            const diff = (d - len) / d;
            const a = i === 0 ? 0 : 0.5, b = pinTip && i + 1 === NP - 1 ? 0 : i === 0 ? 1 : 0.5;
            const m = a + b || 1;
            st.x[i] += dx * diff * (a / m); st.y[i] += dy * diff * (a / m);
            st.x[i + 1] -= dx * diff * (b / m); st.y[i + 1] -= dy * diff * (b / m);
          }
        }
        for (let pass = 0; pass < 2; pass++) {
          for (let i = 1; i < NP - 1; i++) {
            if (pinTip && i === NP - 1) continue;
            st.x[i] += ((st.x[i - 1] + st.x[i + 1]) / 2 - st.x[i]) * 0.22;
            st.y[i] += ((st.y[i - 1] + st.y[i + 1]) / 2 - st.y[i]) * 0.22;
          }
        }
        if (!Number.isFinite(st.x[NP - 1])) { st.x.fill(rx); st.y.fill(ry); st.px.fill(rx); st.py.fill(ry); }
      }
      if (mode === "snap" && alive === 0) { mode = "idle"; list = []; webs = []; }

      // Mound
      const moundK = num(ADVANCED.mound, 100, 0, 300) / 100;
      const moundTarget = (holding ? 5 + 16 * stretch : seeking ? 3 + 9 * seekF : 0) * moundK;
      moundV += ((moundTarget - mound) * 150 - moundV * 9) * dt;
      mound += moundV * dt;
      if (holding || seeking) {
        moundS += loopDiff(moundS, near.s) * Math.min(1, dt * 6);
        const e = at(moundS);
        const tx = anchor.x - e.x, ty = anchor.y - e.y, tl = Math.hypot(tx, ty) || 1;
        moundDir = { x: e.nx * 0.55 + (tx / tl) * 0.45, y: e.ny * 0.55 + (ty / tl) * 0.45 };
      }

      for (let k = spikes.length - 1; k >= 0; k--) {
        spikes[k].age += dt;
        if (spikes[k].age > spikes[k].life) spikes.splice(k, 1);
      }
      for (let k = drops.length - 1; k >= 0; k--) {
        const d = drops[k];
        d.age += dt;
        d.vy += 520 * dt;
        d.vx *= Math.exp(-dt * 2); d.vy *= Math.exp(-dt * 1);
        d.x += d.vx * dt; d.y += d.vy * dt;
        d.r *= Math.exp(-dt * 1.5);
        if (d.age > 0.9 || nearest(d.x, d.y).dist < -d.r) drops.splice(k, 1);
      }

      // Upload to shader
      const thin = 1 - thinK * stretch;
      const pulseK = num(ADVANCED.pulse, 24, 0, 100) / 100;
      const mains = list.filter(s => !s.hair).slice(0, MS);
      let minX = pill.x, minY = pill.y, maxX = pill.x + pill.w, maxY = pill.y + pill.h;
      const grow2 = seeking ? 0.55 + 0.45 * seekF : 1;

      mains.forEach((st, si) => {
        let bx0 = Infinity, by0 = Infinity, bx1 = -Infinity, by1 = -Infinity;
        for (let i = 0; i < NP; i++) {
          const f = i / (NP - 1);
          let r = st.width * (3.0 - 1.9 * f) * thin * grow2 * widthK;
          if (holding) r *= 1 + pulseK * Math.sin(f * 9 - time * 6 + st.phase) * Math.sin(f * Math.PI);
          if (mode === "snap") r *= 1.15;
          const o = (si * NP + i) * 4;
          const rr = Math.max(0.55, r);
          pts[o] = st.x[i]; pts[o + 1] = st.y[i]; pts[o + 2] = rr; pts[o + 3] = 1;
          bx0 = Math.min(bx0, st.x[i] - rr); bx1 = Math.max(bx1, st.x[i] + rr);
          by0 = Math.min(by0, st.y[i] - rr); by1 = Math.max(by1, st.y[i] + rr);
        }
        box[si * 4] = bx0; box[si * 4 + 1] = by0; box[si * 4 + 2] = bx1; box[si * 4 + 3] = by1;
        minX = Math.min(minX, bx0); maxX = Math.max(maxX, bx1);
        minY = Math.min(minY, by0); maxY = Math.max(maxY, by1);
      });

      spk.fill(0); spkR.fill(0);
      spikes.forEach((sp, k) => {
        const p = sp.age / sp.life;
        const up = p < 0.15 ? 1 - Math.pow(1 - p / 0.15, 3) : p > 0.45 ? Math.max(0, 1 - (p - 0.45) / 0.55) : 1;
        const len = sp.len * (p > 0.45 ? up * up * (3 - 2 * up) : up);
        const b = at(sp.s);
        const sway = Math.sin(sp.age * 14) * Math.exp(-sp.age * 3) * 0.35;
        const ang = Math.atan2(b.ny, b.nx) + sp.tilt + sway;
        const tx = b.x + Math.cos(ang) * len, ty = b.y + Math.sin(ang) * len;
        spk[k * 4] = b.x - b.nx * 2; spk[k * 4 + 1] = b.y - b.ny * 2; spk[k * 4 + 2] = tx; spk[k * 4 + 3] = ty;
        spkR[k * 4] = 2.6 * Math.min(1, up + 0.2); spkR[k * 4 + 1] = len > 0.6 ? 1 : 0;
        minX = Math.min(minX, tx); maxX = Math.max(maxX, tx); minY = Math.min(minY, ty); maxY = Math.max(maxY, ty);
      });

      drp.fill(0);
      drops.forEach((d, k) => {
        drp[k * 4] = d.x; drp[k * 4 + 1] = d.y; drp[k * 4 + 2] = d.r; drp[k * 4 + 3] = 1;
        minX = Math.min(minX, d.x); maxX = Math.max(maxX, d.x); minY = Math.min(minY, d.y); maxY = Math.max(maxY, d.y);
      });

      const me = at(moundS);
      const mlen = Math.max(0, mound);
      const mr = Math.max(0, mound) > 0.3 ? (9 + spreadPx * 0.32) * Math.min(1, mound / 6) : 0;
      const mtx = me.x + moundDir.x * mlen, mty = me.y + moundDir.y * mlen;

      const rim = num(ADVANCED.rim, 100, 0, 300) / 100;
      const glint = num(ADVANCED.glint, 100, 0, 300) / 100;
      const shadowK = num(ADVANCED.shadow, 20, 0, 100) / 100;

      const still = mode === "idle" && spikes.length === 0 && drops.length === 0 && mr === 0;

      if (!still && frameMs < 250) {
        slow += (frameMs - slow) * 0.08;
        if (++slowN > 45 && slow > 38 && dpr * glScale * 0.75 >= 0.8) {
          glScale *= 0.75;
          slow = 16;
          slowN = 0;
          fit();
        }
      }

      const glKey = still ? [w, h, glScale, pill.x, pill.y, pill.w, pill.h, lean.toFixed(3), goo, shine, rim, glint, shadowK].join("|") : "";
      if (!still || glKey !== lastGlKey) {
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.uniform2f(U.uRes, glc.width, glc.height);
        gl.uniform1f(U.uDpr, dpr * glScale);
        gl.uniform4f(U.uPill, pill.x, pill.y, pill.w, pill.h);
        gl.uniform4fv(U.uPts, pts);
        gl.uniform4fv(U.uBox, box);
        gl.uniform1f(U.uCount, mains.length);
        gl.uniform4fv(U.uSpk, spk);
        gl.uniform4fv(U.uSpkR, spkR);
        gl.uniform4fv(U.uDrop, drp);
        gl.uniform4f(U.uMound, me.x - me.nx * 6, me.y - me.ny * 6, mtx, mty);
        gl.uniform2f(U.uMoundR, mr, mr * 0.45);
        gl.uniform1f(U.uLean, lean);
        gl.uniform3f(U.uBase, goo[0], goo[1], goo[2]);
        gl.uniform3f(U.uShine, shine[0], shine[1], shine[2]);
        gl.uniform1f(U.uRim, rim);
        gl.uniform1f(U.uGlint, glint);
        gl.uniform1f(U.uShadow, shadowK);

        const pad = 34;
        const x0 = Math.max(0, minX - pad), x1 = Math.min(w, maxX + pad), y0 = Math.max(0, minY - pad), y1 = Math.min(h, maxY + pad + 10);
        const X = v => (v / w) * 2 - 1, Y = v => 1 - (v / h) * 2;
        quadData.set([X(x0), Y(y0), X(x1), Y(y0), X(x0), Y(y1), X(x1), Y(y1)]);
        gl.bufferData(gl.ARRAY_BUFFER, quadData, gl.DYNAMIC_DRAW);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
      lastGlKey = glKey;

      // Skin spreading
      const skinIn = 1000 / num(ADVANCED.skinInMs, 2000, 100, 20000);
      const skinOut = 1000 / num(ADVANCED.skinOutMs, 700, 50, 20000);
      for (let g = 0; g < coat.length; g++) {
        const caught = holding && list.some(st => st.gi === g && Math.hypot(st.ex - gripAt(st.grip).x, st.ey - gripAt(st.grip).y) < 6);
        coat[g] = caught ? Math.min(1, coat[g] + dt * skinIn) : Math.max(0, coat[g] - dt * skinOut);
      }

      // 2D Overlay
      const ovDraw = list.length > 0 || (drawn && present);
      if (ovDraw || ovDirty) {
        hx.setTransform(dpr, 0, 0, dpr, 0, 0);
        hx.clearRect(0, 0, w, h);
      }
      ovDirty = ovDraw;
      hx.lineCap = "round";
      hx.lineJoin = "round";

      if (list.length && (holding || mode === "snap")) {
        if (ADVANCED.hairs !== false) {
          hx.strokeStyle = cssRgb(mixRgb(goo, shine, 0.01), 0.9);
          for (const st of list) {
            if (!st.hair) continue;
            hx.lineWidth = 0.7 * thin * widthK;
            hx.beginPath();
            hx.moveTo(st.x[0], st.y[0]);
            for (let i = 1; i < NP - 1; i++) hx.quadraticCurveTo(st.x[i], st.y[i], (st.x[i] + st.x[i + 1]) / 2, (st.y[i] + st.y[i + 1]) / 2);
            hx.lineTo(st.x[NP - 1], st.y[NP - 1]);
            hx.stroke();
          }
        }
        if (mode === "hold" && ADVANCED.webs !== false) {
          hx.strokeStyle = cssRgb(mixRgb(goo, shine, 0.03), 0.6);
          hx.lineWidth = 0.5;
          for (const [a, b, i, j, kink] of webs) {
            const As = list[a], Bs = list[b];
            if (!As || !Bs) continue;
            hx.beginPath();
            hx.moveTo(As.x[i], As.y[i]);
            hx.lineTo((As.x[i] + Bs.x[j]) / 2 + kink, (As.y[i] + Bs.y[j]) / 2 - Math.abs(kink) * 0.4);
            hx.lineTo(Bs.x[j], Bs.y[j]);
            hx.stroke();
          }
        }
      }

      // Pointer & Skin
      if (drawn && present) {
        hx.save();
        hx.translate(hand.x - shape.hot[0] * sc, hand.y - shape.hot[1] * sc);
        hx.scale(sc, sc);
        hx.save();
        hx.translate(2.5, 4.5);
        hx.fillStyle = "rgba(0,0,0,0.15)";
        for (const p of shape.shadow) hx.fill(p);
        hx.restore();
        hx.fillStyle = "#ffffff";
        for (const p of shape.fill) hx.fill(p);

        if (coat.some(c => c > 0.01)) {
          const skinHi = cssRgb(mixRgb(goo, shine, 0.33));
          const skinMid = cssRgb(mixRgb(goo, shine, 0.06));
          const skinLo = cssRgb(goo);
          hx.save();
          hx.clip(shape.clip);
          for (let g = 0; g < coat.length; g++) {
            const c = coat[g];
            if (c < 0.01) continue;
            const e = c * c * (3 - 2 * c);
            const [gx0, gy0] = shape.grips[g];
            const cx0 = gx0 + (shape.creep[0] - gx0) * e * 0.35;
            const cy0 = gy0 + (shape.creep[1] - gy0) * e * 0.35;
            const R = 2.4 + e * 7.5;
            hx.beginPath();
            for (let k = 0; k <= 28; k++) {
              const a = (k / 28) * Math.PI * 2;
              const rr = R * (1 + 0.17 * Math.sin(4 * a + g * 1.7 + time * 2.2) + 0.08 * Math.sin(7 * a - time * 3.1 + g));
              const x = cx0 + Math.cos(a) * rr, y = cy0 + Math.sin(a) * rr;
              if (k === 0) hx.moveTo(x, y); else hx.lineTo(x, y);
            }
            hx.closePath();
            const grad = hx.createRadialGradient(cx0 - R * 0.35, cy0 - R * 0.4, 0, cx0, cy0, R * 1.15);
            grad.addColorStop(0, skinHi);
            grad.addColorStop(0.28, skinMid);
            grad.addColorStop(1, skinLo);
            hx.fillStyle = grad;
            hx.fill();
          }
          hx.restore();
        }
        hx.strokeStyle = "#0b0b0b";
        hx.lineJoin = "round";
        for (const [p, lw] of shape.stroke) {
          hx.lineWidth = lw;
          hx.stroke(p);
        }
        hx.restore();
      }

      if (holding && list.length) {
        hx.lineCap = "round";
        hx.lineJoin = "round";
        hx.strokeStyle = cssRgb(mixRgb(goo, shine, 0.005));
        for (const st of list) {
          const gp = gripAt(st.grip);
          const gap = Math.hypot(st.ex - gp.x, st.ey - gp.y);
          const on = Math.max(0, Math.min(1, 1 - gap / 14));
          if (on <= 0) continue;
          const from = NP - 4;
          hx.globalAlpha = on;
          for (let i = from; i < NP - 1; i++) {
            const f = i / (NP - 1);
            hx.lineWidth = Math.max(0.6, st.width * (3.0 - 1.9 * f) * thin * 2 * widthK) * (st.hair ? 0.45 : 1);
            const x0 = i === from ? st.x[i] : (st.x[i - 1] + st.x[i]) / 2;
            const y0 = i === from ? st.y[i] : (st.y[i - 1] + st.y[i]) / 2;
            const last = i === NP - 2;
            hx.beginPath();
            hx.moveTo(x0, y0);
            hx.quadraticCurveTo(st.x[i], st.y[i], last ? st.x[NP - 1] : (st.x[i] + st.x[i + 1]) / 2, last ? st.y[NP - 1] : (st.y[i] + st.y[i + 1]) / 2);
            hx.stroke();
          }
          hx.globalAlpha = 1;
        }
      }
    };

    const frame = now => {
      raf = requestAnimationFrame(frame);
      draw(now);
    };

    const ro = new ResizeObserver(fit);
    ro.observe(stage);
    ro.observe(btn);
    fit();
    raf = requestAnimationFrame(frame);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initVenomButton);
  } else {
    initVenomButton();
  }
})();
