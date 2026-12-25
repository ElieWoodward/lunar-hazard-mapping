// Lunar Hazard Mapper viewer. All numbers come from export_viewer.py; nothing is simulated here.
import * as THREE from "three";
import { OrbitControls } from "./lib/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const D2R = Math.PI / 180;
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
let info, R, region, area, flight = null, mission = false, picked = 1;

// ---------- files ----------
async function bytes(url, tick) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} is missing (${r.status})`);
  if (!r.body || !tick) return r.arrayBuffer();
  const reader = r.body.getReader(), parts = [];
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); tick(value.length); }
  return new Blob(parts).arrayBuffer();
}
const json = async (url) => { const r = await fetch(url); if (!r.ok) throw new Error(`${url} is missing (${r.status})`); return r.json(); };
async function heights(dir, t, tick) {
  const zipped = await bytes(dir + t.file, tick);
  const raw = new Uint8Array(await new Response(new Blob([zipped]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
  const n = t.w * t.h, out = new Float32Array(n), w = t.w;
  let first = 0, q = 0;
  for (let i = 0; i < n; i++) {
    const d = raw[i] | (raw[i + n] << 8);
    if (i % w === 0) q = first = (first + d) & 0xffff; else q = (q + d) & 0xffff;
    out[i] = t.lo + q * t.step;
  }
  return out;
}
const picture = (url, nearest) => new Promise((ok, no) => new THREE.TextureLoader().load(url, (t) => {
  t.flipY = false; t.generateMipmaps = false;
  t.minFilter = t.magFilter = nearest ? THREE.NearestFilter : THREE.LinearFilter; ok(t);
}, undefined, () => no(new Error(url + " is missing"))));

// ---------- the round Moon ----------
// Map position (x, y in meters) and height -> 3D, measured from the middle of the landing area
let O = new THREE.Vector3(), EX = new THREE.Vector3(1, 0, 0), EY = new THREE.Vector3(0, 1, 0), EZ = new THREE.Vector3(0, 0, 1);
function globe(x, y, h, out) {
  const t2 = (x * x + y * y) / (4 * R * R), k = (R + h) / R;
  return out.set(k * x / (1 + t2), k * R * (1 - t2) / (1 + t2), -k * y / (1 + t2));
}
const _g = new THREE.Vector3();
function place(x, y, h, out) {
  globe(x, y, h, _g).sub(O);
  return out.set(_g.dot(EX), _g.dot(EY), _g.dot(EZ));
}
function setOrigin(x, y) {
  globe(x, y, 0, O);
  EY.copy(O).normalize();
  EX.set(1, 0, 0).addScaledVector(EY, -EY.x).normalize();
  EZ.crossVectors(EX, EY);
}
function latLonToMap(lat, lon) {
  const rho = 2 * R * Math.tan((90 + lat) * D2R / 2);
  return [rho * Math.sin(lon * D2R), rho * Math.cos(lon * D2R)];
}

// ---------- scene ----------
const renderer = new THREE.WebGLRenderer({ canvas: $("view"), antialias: true, logarithmicDepthBuffer: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.75));
const scene = new THREE.Scene();
const cam = new THREE.PerspectiveCamera(45, 1, 0.5, 3e6);
const orbit = new OrbitControls(cam, renderer.domElement);
orbit.enableDamping = !calm; orbit.dampingFactor = 0.08; orbit.maxPolarAngle = 1.5;
const sunDir = new THREE.Vector3(0, 1, 0);
const sun = new THREE.DirectionalLight(0xfff6ea, 3.4); scene.add(sun);
scene.add(new THREE.HemisphereLight(0x15181c, 0x8d8a84, 0.55));   // light bounced off the ground

const shared = {
  uSun: { value: sunDir }, uMission: { value: 0 }, uLander: { value: new THREE.Vector3(0, 1e7, 0) },
  uZone: { value: new THREE.Vector4(0, 0, 0, 0) }, uEdge: { value: new THREE.Vector3(0, 0, 0) },   // width, height, shown
};
const VERT = `
#include <common>
#include <logdepthbuf_pars_vertex>
varying vec2 vMap; varying vec3 vPos; varying vec3 vN;
attribute vec2 map;
void main(){ vMap = map; vPos = position; vN = normal;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
  #include <logdepthbuf_vertex>
}`;
const FRAG = `
#include <common>
#include <logdepthbuf_pars_fragment>
varying vec2 vMap; varying vec3 vPos; varying vec3 vN;
uniform vec3 uSun, uLander; uniform float uMission; uniform vec4 uZone; uniform vec3 uEdge;
uniform vec4 uHole;        // map rectangle left empty for a sharper piece: x0,y0,x1,y1
uniform float uPlain; uniform float uRound;      // 1 = far land, lit from the mesh itself
uniform sampler2D tSlope, tLight, tHazard; uniform vec4 uRect, uArea;
vec3 ramp(float r){
  vec3 lo=vec3(.07,.62,.55), mid=vec3(.93,.68,.12), hi=vec3(.80,.18,.09);
  float s=.82+.18*fract(r/25.);
  return (r<25. ? lo : r<50. ? mid : hi)*s; }
void main(){
  #include <logdepthbuf_fragment>
  if(vMap.x>uHole.x&&vMap.x<uHole.z&&vMap.y>uHole.y&&vMap.y<uHole.w) discard;
  vec3 n; float lit=1.;
  vec2 a=(vMap-uArea.xy)/uArea.zw;
  if(uRound>.5){ n=normalize(vN); }
  else { vec2 s=texture2D(tSlope,(vMap-uRect.xy)/uRect.zw).rg; n=normalize(vec3(-s.x,1.,-s.y)); lit=texture2D(tLight,a).r; }
  float mu0=max(dot(n,uSun),0.), mu=max(dot(n,normalize(cameraPosition-vPos)),.05);
  // Moon dust scatters light differently from paint: it doesn't darken toward the edges
  float b=mix(mu0, 2.*mu0/(mu0+mu)*.42, .55);
  // the lander's own shadow
  vec3 q=vPos-uLander; float along=dot(q,-uSun); float off=length(q+uSun*along);
  if(along>0.) lit*=1.-.93*(1.-smoothstep(1.9,2.6+along*.009,off));
  vec3 c=vec3(1.,.975,.94)*(b*lit*1.75+.004+.005*clamp(n.y+n.x*.5,0.,1.3));
  if(uMission>.5&&uPlain<.5){
    vec4 h=texture2D(tHazard,a); float kind=h.r*255., risk=h.g*255.;
    float l=.30+.9*dot(c,vec3(.33));
    if(risk>.5) c=ramp(risk-1.)*l*1.15;
    else if(kind>135.) c=mix(c,vec3(.72,.16,.10)*l*1.1,.62);
    else if(kind<45.) c=mix(c,vec3(.55,.62,.66)*l,.35);
    if(uZone.z>0.){ float d=abs(length(vMap-uZone.xy)-uZone.z); float w=max(fwidth(length(vMap-uZone.xy))*1.6,.35);
      c=mix(vec3(1.),c,smoothstep(w*.5,w,d)); }
  }
  c=pow(c/(1.+c*.18),vec3(1./2.2));
  if(uEdge.z>.5){      // outline of the selected area, always about 3 pixels wide
    vec2 e=abs(vMap-uEdge.xy*.5)-uEdge.xy*.5; float d=length(max(e,0.))+min(max(e.x,e.y),0.), w=max(fwidth(d),.01);
    c=mix(vec3(.24,.66,1.),c,smoothstep(1.2,2.2,abs(d)/w)); }
  gl_FragColor=vec4(c,1.);
}`;
const blank = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1); blank.needsUpdate = true;
function ground(extra) {
  return new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: FRAG, side: THREE.DoubleSide, uniforms: {
    ...shared, uHole: { value: new THREE.Vector4(0, 0, 0, 0) }, uRound: { value: 0 }, uPlain: { value: 0 },
    tSlope: { value: blank }, tLight: { value: blank }, tHazard: { value: blank },
    uRect: { value: new THREE.Vector4(0, 0, 1, 1) }, uArea: { value: new THREE.Vector4(0, 0, 1, 1) }, ...extra } });
}
function slopes(z, w, h, pix) {
  const d = new Uint16Array(w * h * 2), half = THREE.DataUtils.toHalfFloat;
  for (let r = 0, k = 0; r < h; r++) for (let c = 0; c < w; c++, k += 2) {
    const i = r * w + c, l = c ? i - 1 : i, m = c < w - 1 ? i + 1 : i, u = r ? i - w : i, v = r < h - 1 ? i + w : i;
    d[k] = half((z[m] - z[l]) / ((m - l || 1) * pix)); d[k + 1] = half((z[v] - z[u]) / (((v - u) / w || 1) * pix));
  }
  const t = new THREE.DataTexture(d, w, h, THREE.RGFormat, THREE.HalfFloatType);
  t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; return t;
}
// A mesh over a height grid. skirt drops a wall around the edge so no gaps show.
function mesh(g, stride, material, skirt = 0, normals = false) {
  const nc = Math.floor((g.w - 1) / stride) + 1, nr = Math.floor((g.h - 1) / stride) + 1, pad = skirt ? 1 : 0;
  const C = nc + 2 * pad, Rw = nr + 2 * pad, pos = new Float32Array(C * Rw * 3), map = new Float32Array(C * Rw * 2);
  const v = new THREE.Vector3(); let k = 0;
  for (let r = -pad; r < nr + pad; r++) for (let c = -pad; c < nc + pad; c++, k++) {
    const rr = Math.min(Math.max(r, 0), nr - 1) * stride, cc = Math.min(Math.max(c, 0), nc - 1) * stride;
    const edge = r < 0 || c < 0 || r === nr || c === nc;
    const mx = (cc + 0.5) * g.pix + g.x0, my = (rr + 0.5) * g.pix + g.y0;      // meters right / down on the area map
    place(area0.left + mx, area0.top - my, g.z[rr * g.w + cc] - (edge ? skirt : 0), v);
    pos[k * 3] = v.x; pos[k * 3 + 1] = v.y; pos[k * 3 + 2] = v.z; map[k * 2] = mx; map[k * 2 + 1] = my;
  }
  const idx = new Uint32Array((C - 1) * (Rw - 1) * 6); let j = 0;
  for (let r = 0; r < Rw - 1; r++) for (let c = 0; c < C - 1; c++) {
    const a = r * C + c, b = a + 1, d = a + C, e = d + 1;
    idx[j++] = a; idx[j++] = d; idx[j++] = b; idx[j++] = b; idx[j++] = d; idx[j++] = e;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3)); geo.setAttribute("map", new THREE.BufferAttribute(map, 2));
  geo.setIndex(new THREE.BufferAttribute(idx, 1));
  if (normals) geo.computeVertexNormals(); else geo.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(C * Rw * 3), 3));
  const m = new THREE.Mesh(geo, material); m.frustumCulled = false; return m;
}
function sample(g, mx, my) {
  const x = Math.min(Math.max((mx - g.x0) / g.pix - 0.5, 0), g.w - 1.001), y = Math.min(Math.max((my - g.y0) / g.pix - 0.5, 0), g.h - 1.001);
  const c = Math.floor(x), r = Math.floor(y), fx = x - c, fy = y - r, i = r * g.w + c, z = g.z;
  return (z[i] * (1 - fx) + z[i + 1] * fx) * (1 - fy) + (z[i + g.w] * (1 - fx) + z[i + g.w + 1] * fx) * fy;
}
const inside = (g, mx, my) => mx > g.x0 && my > g.y0 && mx < g.x0 + g.w * g.pix && my < g.y0 + g.h * g.pix;
function groundHeight(mx, my) {
  if (area.patch && inside(area.patch, mx, my)) return sample(area.patch, mx, my);
  if (inside(area.base, mx, my)) return sample(area.base, mx, my);
  if (inside(area.near, mx, my)) return sample(area.near, mx, my);
  if (area.far && inside(area.far, mx, my)) return sample(area.far, mx, my);
  return 0;
}

// ---------- loading an area ----------
let area0 = { left: 0, top: 0 };
const world = new THREE.Group(); scene.add(world);
function clearWorld() {
  world.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.material) {
    for (const u of ["tSlope", "tLight", "tHazard"]) { const t = o.material.uniforms?.[u]?.value; if (t && t !== blank) t.dispose(); }
    o.material.dispose(); } });
  world.clear();
}
let ticket = 0;
async function openArea(id, site = 1) {
  const mine = ++ticket, dir = `data/${id}/`, entry = info.areas.find((a) => a.id === id);
  waiting(`Loading ${entry.name}`, 0);
  try {
    const meta = await json(dir + "meta.json");
    let got = 0; const total = entry.mb * 0.72e6;
    const tick = (n) => { got += n; if (mine === ticket) $("bar").value = Math.min(got / total, 0.97); };
    const [z, light, hazard, near, nearLight, far] = await Promise.all([heights(dir, meta.terrain, tick), picture(dir + "light.webp"), picture(dir + "hazard.png", true), heights(dir, meta.near, tick), picture(dir + "near.webp"),
      region ? region.z : heights("data/", (region = await json("data/region.json")).terrain, tick)]);
    region.z = far;
    if (mine !== ticket) return;
    clearWorld();
    area0 = meta;
    const wM = meta.terrain.w * meta.pix, hM = meta.terrain.h * meta.pix;
    setOrigin(meta.left + wM / 2, meta.top - hM / 2);
    area = { id, meta, wM, hM, light, hazard, base: { z, w: meta.terrain.w, h: meta.terrain.h, pix: meta.pix, x0: 0, y0: 0 },
      near: { z: near, w: meta.near.w, h: meta.near.h, pix: meta.near.pix, x0: meta.near.x0, y0: meta.near.y0 },
      far: { z: far, w: region.terrain.w, h: region.terrain.h, pix: region.pix, x0: region.left - meta.left, y0: meta.top - region.top } };
    const [az, el] = meta.sun.map((d) => d * D2R);
    sunDir.set(Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el));
    area.mat = ground({ tSlope: { value: slopes(z, area.base.w, area.base.h, meta.pix) }, tLight: { value: light }, tHazard: { value: hazard },
      uRect: { value: new THREE.Vector4(0, 0, wM, hM) }, uArea: { value: new THREE.Vector4(0, 0, wM, hM) } });
    world.add(mesh(area.base, Math.max(1, Math.round(Math.max(area.base.w, area.base.h) / 800)), area.mat, 1500));
    const N = area.near, nw = N.w * N.pix, nh = N.h * N.pix, rect = new THREE.Vector4(N.x0, N.y0, nw, nh);
    world.add(mesh(N, 1, ground({ uPlain: { value: 1 }, tSlope: { value: slopes(near, N.w, N.h, N.pix) }, tLight: { value: nearLight }, uRect: { value: rect }, uArea: { value: rect },
      uHole: { value: new THREE.Vector4(90, 90, wM - 90, hM - 90) } }), 1500));
    const farMat = ground({ uPlain: { value: 1 }, uRound: { value: 1 }, uHole: { value: new THREE.Vector4(N.x0 + 900, N.y0 + 900, N.x0 + nw - 900, N.y0 + nh - 900) } });
    world.add(mesh(area.far, 1, farMat, 0, true));
    shared.uEdge.value.set(wM, hM, 1);
    drawCraters();
    fillSheet(); markPole(id);
    await choose(Math.min(site, meta.sites.length), false);
    if (mine !== ticket) return;
    overview(true);
    history.replaceState(null, "", `#${id}`);
    done();
  } catch (e) { if (mine === ticket) failed(e, () => openArea(id, site)); }
}
async function loadPatch(n) {
  const s = area.meta.sites[n - 1], mine = area;
  if (area.patchN === n) return;
  const p = s.patch, z = await heights(`data/${area.id}/`, p);
  if (mine !== area || picked !== n) return;
  if (area.patchMesh) { world.remove(area.patchMesh); area.patchMesh.geometry.dispose(); area.patchMesh.material.uniforms.tSlope.value.dispose(); area.patchMesh.material.dispose(); }
  const g = { z, w: p.w, h: p.h, pix: 5, x0: p.col0 * 5, y0: p.row0 * 5 }, m = 12;
  const tex = slopes(z, g.w, g.h, 5);
  for (let r = 0; r < g.h; r++) for (let c = 0; c < g.w; c++) {         // ease the edge into the coarser land
    const e = Math.min(r, c, g.h - 1 - r, g.w - 1 - c);
    if (e < m) { const i = r * g.w + c; z[i] = sample(area.base, g.x0 + (c + 0.5) * 5, g.y0 + (r + 0.5) * 5) * (1 - e / m) + z[i] * (e / m); }
  }
  area.patch = g; area.patchN = n;
  const rect = new THREE.Vector4(g.x0, g.y0, g.w * 5, g.h * 5);
  area.patchMesh = mesh(g, 1, ground({ tSlope: { value: tex }, tLight: { value: area.light }, tHazard: { value: area.hazard }, uRect: { value: rect }, uArea: { value: area.mat.uniforms.uArea.value } }));
  world.add(area.patchMesh);
  area.mat.uniforms.uHole.value.set(g.x0 + 45, g.y0 + 45, g.x0 + g.w * 5 - 45, g.y0 + g.h * 5 - 45);
}
let craterLines;
function drawCraters() {
  const pts = [], col = [], v = new THREE.Vector3();
  for (const [x, y, d, steep] of area.meta.craters) {
    const n = d > 600 ? 72 : 28, ring = [];
    for (let i = 0; i <= n; i++) {
      const a = i / n * 2 * Math.PI, mx = x + d / 2 * Math.cos(a), my = y + d / 2 * Math.sin(a);
      if (!inside(area.base, mx, my)) { ring.push(null); continue; }
      place(area0.left + mx, area0.top - my, sample(area.base, mx, my) + 5, v); ring.push([v.x, v.y, v.z]);
    }
    for (let i = 0; i < n; i++) if (ring[i] && ring[i + 1]) { pts.push(...ring[i], ...ring[i + 1]); const c = steep ? [1, .42, .3] : [.86, .92, .95]; col.push(...c, ...c); }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3)); g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
  craterLines = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: .5 }));
  craterLines.visible = mission; craterLines.frustumCulled = false; world.add(craterLines);
}

// ---------- the sheet ----------
const fmt = (v, d = 0) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const PARTS = {
  slope: { name: "Slope of the ground", seen: (s) => `${fmt(s.avg_slope_deg, 1)}°` },
  clearance: { name: "Distance to blocked ground", seen: (s) => `${fmt(s.clearance_m)} m` },
  craters: { name: "Craters in the zone", seen: (s) => `${fmt(s.crater_pct)}%` },
  roughness: { name: "Bumpiness", seen: (s) => `${fmt(s.bumps_m, 2)} m` },
};
function whyNot(s, best) {
  if (s.site === best.site) {
    const second = area.meta.sites[1];
    return second ? `Lowest total in this area. The next best spot at least ${info.spacing_m / 1000} km away scores ${fmt(second.risk, 1)}.` : "The only spot in this area that fits.";
  }
  const gaps = Object.keys(PARTS).map((k) => [k, s["pts_" + k] - best["pts_" + k]]).sort((a, b) => b[1] - a[1]);
  const [k, g] = gaps[0];
  const say = { slope: `the ground is steeper: ${fmt(s.avg_slope_deg, 1)}° against ${fmt(best.avg_slope_deg, 1)}°`,
    clearance: `it's closer to blocked ground: ${fmt(s.clearance_m)} m against ${fmt(best.clearance_m)} m`,
    craters: `shallow craters cover ${fmt(s.crater_pct)}% of the zone`, roughness: `the ground is bumpier: ${fmt(s.bumps_m, 2)} m against ${fmt(best.bumps_m, 2)} m` }[k];
  return `Loses to site 1 mostly because ${say}. That costs ${fmt(g, 1)} more points.`;
}
function fillSheet() {
  const m = area.meta, w = info.weights;
  $("area").value = area.id;
  $("about").textContent = `${fmt(m.size_km[0], 0)} by ${fmt(m.size_km[1], 0)} km, with ${fmt(m.high_m - m.low_m)} m between its lowest and highest points. We found ${fmt(m.craters.length)} craters here. A ${info.zone_m} m wide landing zone fits on ${fmt(m.room_pct, 1)}% of it.`;
  $("sites").replaceChildren(...m.sites.map((s) => {
    const rows = Object.entries(PARTS).map(([k, p]) => el("tr", {}, el("th", { scope: "row", textContent: p.name }), el("td", { textContent: p.seen(s) }), el("td", { textContent: `${fmt(s["pts_" + k], 1)} of ${w[k]}` })));
    const go = el("button", { type: "button", className: "go", textContent: "Watch the landing", onclick: () => startFlight(s.site) });
    const why = el("div", { className: "why", id: `why${s.site}`, hidden: true },
      el("p", { textContent: `${fmt(-s.lat, 4)}° S, ${fmt(s.lon_east, 3)}° E` }),
      el("table", {}, el("tbody", {}, ...rows), el("tfoot", {}, el("tr", {}, el("th", { scope: "row", textContent: "Risk" }), el("td"), el("td", { textContent: `${fmt(s.risk, 1)} of 100` })))),
      el("p", { textContent: whyNot(s, m.sites[0]) }), go);
    const b = el("button", { type: "button", className: "pick", onclick: () => choose(s.site) }, el("b", { textContent: s.site }), el("span", { textContent: `Risk ${fmt(s.risk, 1)}` }), el("span", { className: s.level, textContent: s.level }));
    b.setAttribute("aria-controls", `why${s.site}`);
    return el("li", {}, b, why);
  }));
  const bad = m.ruled_out?.[0]; $("ruledOut").hidden = !bad;
  if (bad) $("ruledOut").textContent = `Ruled out: ${m.ruled_out_count === 1 ? "a spot" : `${m.ruled_out_count} spots`} with good ground but no way in. The best scored ${fmt(bad.risk, 1)}, ${fmt(m.sites[0].elevation_m - bad.elevation_m)} m below site 1. We tried 72 directions, and this descent hits terrain from every one.`;
  $("pins").replaceChildren(...m.sites.map((s) => el("button", { type: "button", tabIndex: -1, textContent: s.site, onclick: () => choose(s.site) })));
}
async function choose(n, move = true) {
  picked = n;
  [...$("sites").children].forEach((li, i) => { li.lastChild.hidden = i !== n - 1; li.firstChild.setAttribute("aria-expanded", i === n - 1); });
  [...$("pins").children].forEach((p, i) => p.setAttribute("aria-current", i === n - 1));
  const s = area.meta.sites[n - 1];
  shared.uZone.value.set(s.km_across * 1000, s.km_down * 1000, info.zone_m / 2, 0);
  if (move) lookAtSite(s);
  try { await loadPatch(n); } catch (e) { console.warn(e); }
}
const sitePos = (s, up = 0) => { const mx = s.km_across * 1000, my = s.km_down * 1000; return place(area0.left + mx, area0.top - my, groundHeight(mx, my) + up, new THREE.Vector3()); };

// ---------- moving the camera ----------
let glide = null;
function goTo(pos, target, ms = 900) {
  if (calm || !ms) { cam.position.copy(pos); orbit.target.copy(target); orbit.update(); glide = null; return; }
  glide = { p0: cam.position.clone(), t0: orbit.target.clone(), p1: pos, t1: target, start: performance.now(), ms };
}
function overview(jump) {
  const size = Math.max(area.wM, area.hM) * (innerWidth > 760 ? 1 : 1.15), mid = place(area0.left + area.wM / 2, area0.top - area.hM / 2, groundHeight(area.wM / 2, area.hM / 2), new THREE.Vector3());
  goTo(mid.clone().add(new THREE.Vector3(-size * .22, size * .62, size * .92)), mid, jump ? 0 : 900);
}
function lookAtSite(s) {
  const t = sitePos(s), from = cam.position.clone().sub(orbit.target).setY(0);
  if (from.lengthSq() < 1) from.set(0, 0, 1);
  goTo(t.clone().add(from.normalize().multiplyScalar(2600)).add(new THREE.Vector3(0, 1500, 0)), t);
}

// ---------- the lander (a generic Apollo-class shape, about 9 m across the legs) ----------
const lander = new THREE.Group(); lander.visible = false; scene.add(lander);
let plume;
(function buildLander() {
  const foil = new THREE.MeshStandardMaterial({ color: 0xb98a3c, metalness: .55, roughness: .48, flatShading: true });
  const skin = new THREE.MeshStandardMaterial({ color: 0xb9bdbf, metalness: .35, roughness: .55, flatShading: true });
  const dark = new THREE.MeshStandardMaterial({ color: 0x24272a, metalness: .3, roughness: .7 });
  const add = (g, m, x = 0, y = 0, z = 0) => { const o = new THREE.Mesh(g, m); o.position.set(x, y, z); lander.add(o); return o; };
  const bar = (a, b, r, m) => { const d = b.clone().sub(a), o = add(new THREE.CylinderGeometry(r, r, d.length(), 8), m); o.position.copy(a).addScaledVector(d, .5); o.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize()); };
  add(new THREE.CylinderGeometry(2.1, 2.1, 1.6, 8), foil, 0, 2.5).rotation.y = Math.PI / 8;
  add(new THREE.CylinderGeometry(1.95, 2.1, .16, 8), dark, 0, 3.38).rotation.y = Math.PI / 8;
  add(new THREE.DodecahedronGeometry(1.45, 0), skin, 0, 4.55).scale.set(1.08, .95, 1);
  add(new THREE.CylinderGeometry(.42, .42, .5, 16), skin, 0, 6.05);
  add(new THREE.SphereGeometry(.62, 16, 10), foil, 1.55, 4.35, 0); add(new THREE.SphereGeometry(.62, 16, 10), foil, -1.55, 4.35, 0);
  add(new THREE.CylinderGeometry(.34, .74, 1.05, 20, 1, true), dark, 0, 1.25).material.side = THREE.DoubleSide;
  for (const s of [-1, 1]) { const w = add(new THREE.CircleGeometry(.3, 3), dark, s * .5, 4.95, -1.42); w.rotation.y = Math.PI; }
  for (let i = 0; i < 4; i++) {
    const a = i * Math.PI / 2, u = new THREE.Vector3(Math.sin(a), 0, Math.cos(a)), side = new THREE.Vector3(u.z, 0, -u.x);
    const foot = u.clone().multiplyScalar(4.3).setY(.12);
    bar(u.clone().multiplyScalar(2.05).setY(3.1), foot, .1, foil);
    for (const s of [-1, 1]) bar(u.clone().multiplyScalar(1.95).addScaledVector(side, s * .8).setY(1.85), u.clone().multiplyScalar(3.3).setY(1.45), .06, foil);
    add(new THREE.CylinderGeometry(.46, .4, .16, 18), dark, foot.x, .08, foot.z);
  }
  plume = new THREE.Mesh(new THREE.CylinderGeometry(.5, 1.9, 9, 24, 1, true), new THREE.ShaderMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
    uniforms: { p: { value: 1 } }, vertexShader: `#include <common>
#include <logdepthbuf_pars_vertex>
varying float v; void main(){ v=uv.y; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
#include <logdepthbuf_vertex>
}`, fragmentShader: `#include <logdepthbuf_pars_fragment>
varying float v; uniform float p; void main(){
#include <logdepthbuf_fragment>
gl_FragColor=vec4(1.,.80,.62,pow(v,2.2)*.34*p); }` }));
  plume.position.y = -3.8; lander.add(plume);
})();

// ---------- flying ----------
const pathLine = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x7cc4ff })); pathLine.frustumCulled = false; scene.add(pathLine);
const drop = new THREE.Line(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3)), new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: .5 })); drop.frustumCulled = false; scene.add(drop);
const PHASE = {
  "Engine start": "Engine on at low power while it lines up", "Full power": "Braking at full power to lose orbital speed",
  "Throttle down": "Throttled back, still braking", "High gate": "Tipping upright so the crew can see the site",
  "Low gate": "Coming down almost straight, slowly", "Touchdown": "Landed",
};
const SHORT = { "Engine start": "Engine on", "Full power": "", "Throttle down": "Throttle down", "High gate": "High gate", "Low gate": "", "Touchdown": "Landing" };
async function startFlight(n) {
  waiting("Loading the descent", .4);
  try {
    if (picked !== n) await choose(n, false);
    await loadPatch(n);
    const s = area.meta.sites[n - 1], p = await json(`data/${area.id}/path${n}.json`), N = p.t.length;
    const pos = [], up = [], fwd = [], floor = new Float32Array(N), v = new THREE.Vector3(), dist = [];
    for (let i = 0; i < N; i++) {
      const [x, y] = latLonToMap(p.lat[i], p.lon[i]);
      pos.push(place(x, y, s.elevation_m + p.h[i], new THREE.Vector3()));
      up.push(globe(x, y, 0, v).normalize().clone()); up[i].set(up[i].dot(EX), up[i].dot(EY), up[i].dot(EZ));
      const mx = x - area0.left, my = area0.top - y;
      floor[i] = inside(area.far, mx, my) ? groundHeight(mx, my) - s.elevation_m : NaN;
    }
    const far = Math.max(N - 90, 1), heading = pos[far].clone().sub(pos[Math.max(far - 200, 0)]);
    for (let i = 0; i < N; i++) {      // travel direction, kept steady once the lander has nearly stopped
      const d = i < N - 60 ? pos[Math.min(i + 5, N - 1)].clone().sub(pos[Math.max(i - 5, 0)]) : heading.clone();
      fwd.push(d.addScaledVector(up[i], -d.dot(up[i])).normalize());
    }
    const tilt = p.tilt.map((_, i) => { let a = 0, w = 0; for (let k = -6; k <= 6; k++) { const j = Math.min(Math.max(i + k, 0), N - 1), g = Math.exp(-k * k / 14); a += p.tilt[j] * g; w += g; } return a / w; });
    tilt[N - 1] = 0; for (let i = 2; i < 6; i++) tilt[N - i] *= (i - 1) / 5;
    flight = { s, p, N, pos, up, fwd, tilt, floor, t: 0, end: p.t[N - 1], playing: true, cam: $("camera").value, first: true };
    pathLine.geometry.dispose(); pathLine.geometry = new THREE.BufferGeometry().setFromPoints(pos);
    $("seek").max = flight.end; $("flightName").textContent = `${area.meta.name}, site ${n}`;
    $("ticks").replaceChildren(...s.events.filter((e) => SHORT[e.name]).map((e) => { const t = el("span", { textContent: SHORT[e.name] }); t.style.left = `${e.t / flight.end * 100}%`; if (e.t === 0) t.style.transform = "none"; return t; }));
    document.body.dataset.screen = "fly"; $("flight").hidden = false; lander.visible = true; resize();
    setPlaying(true); fly(0); drawGraphs(); done(); $("play").focus({ preventScroll: true });
  } catch (e) { failed(e, () => startFlight(n)); }
}
function endFlight() {
  flight = null; lander.visible = false; shared.uLander.value.set(0, 1e7, 0);
  document.body.dataset.screen = "choose"; $("flight").hidden = true; orbit.enabled = true; cam.up.set(0, 1, 0); cam.fov = 45; orbit.minDistance = 0; orbit.maxDistance = Infinity; resize();
  lookAtSite(area.meta.sites[picked - 1]); glide = null; const s = area.meta.sites[picked - 1], t = sitePos(s);
  goTo(t.clone().add(new THREE.Vector3(-900, 1500, 2500)), t, 0); $("sites").children[picked - 1].querySelector(".go").focus({ preventScroll: true });
}
const setPlaying = (on) => { flight.playing = on; $("play").textContent = on ? "Pause" : flight.t >= flight.end ? "Replay" : "Play"; };
const eventTime = (name) => flight.s.events.find((e) => e.name === name).t;
function rate() {
  const v = $("rate").value; if (v !== "auto") return +v;
  const left = flight.end - flight.t;
  return flight.t < eventTime("High gate") ? 20 : flight.t < eventTime("Low gate") ? 5 : left > 25 ? 3 : 1;
}
const _a = new THREE.Vector3(), _b = new THREE.Vector3(), _u = new THREE.Vector3(), _f = new THREE.Vector3(), _m = new THREE.Matrix4(), _r = new THREE.Vector3();
const eye = new THREE.Vector3();
function hermite(i, f, dt) {           // height between seconds, using the speeds at both ends
  const { h, vy } = flight.p, g = f * f, k = g * f;
  return (2 * k - 3 * g + 1) * h[i] + (k - 2 * g + f) * dt * vy[i] + (3 * g - 2 * k) * h[i + 1] + (k - g) * dt * vy[i + 1];
}
function fly(dt) {
  const F = flight, p = F.p;
  if (F.playing) { F.t = Math.min(F.t + dt * rate(), F.end); if (F.t >= F.end) setPlaying(false); }
  let i = Math.min(Math.floor(F.t), F.N - 2); while (i > 0 && p.t[i] > F.t) i--; while (i < F.N - 2 && p.t[i + 1] <= F.t) i++;
  const span = p.t[i + 1] - p.t[i] || 1, f = Math.min((F.t - p.t[i]) / span, 1), mix = (a) => a[i] + (a[i + 1] - a[i]) * f;
  const h = Math.max(hermite(i, f, span), 0), lin = mix(p.h);
  _u.lerpVectors(F.up[i], F.up[i + 1], f).normalize(); _f.lerpVectors(F.fwd[i], F.fwd[i + 1], f); _f.addScaledVector(_u, -_f.dot(_u)).normalize();
  _a.lerpVectors(F.pos[i], F.pos[i + 1], f).addScaledVector(_u, h - lin);
  const a = mix(F.tilt) * D2R;
  _b.copy(_u).multiplyScalar(Math.cos(a)).addScaledVector(_f, -Math.sin(a));            // the way the engine pushes
  _r.crossVectors(_f, _u).normalize(); const back = new THREE.Vector3().crossVectors(_r, _b);
  _m.makeBasis(_r, _b, back); lander.quaternion.setFromRotationMatrix(_m); lander.position.copy(_a);
  shared.uLander.value.copy(_a).addScaledVector(_b, 3);
  sun.position.copy(sunDir); sun.target.position.set(0, 0, 0);
  const th = F.t >= F.end ? 0 : mix(p.thrust); plume.visible = th > 0; plume.scale.set(1, .5 + th, 1); plume.material.uniforms.p.value = .35 + th * .8;
  followCam(h, dt);
  // numbers
  const v = -mix(p.vy), vx = mix(p.vx), go = mix(p.to_go), fuel = mix(p.fuel);
  $("rH").textContent = h > 5000 ? `${fmt(h / 1000, 1)} km` : `${fmt(h, h < 100 ? 1 : 0)} m`;
  $("rV").textContent = `${fmt(Math.max(F.t >= F.end ? 0 : v, 0), v < 20 ? 1 : 0)} m/s`; $("rF").textContent = `${fmt(Math.abs(vx), vx < 20 ? 1 : 0)} m/s`;
  $("rP").textContent = `${fmt(fuel)} kg`; $("rD").textContent = go > 5000 ? `${fmt(go / 1000, 0)} km` : `${fmt(go)} m`;
  $("clock").textContent = `${Math.floor(F.t / 60)}:${String(Math.floor(F.t % 60)).padStart(2, "0")}`; $("seek").value = F.t;
  $("seek").setAttribute("aria-valuetext", $("clock").textContent);
  let name = "Engine start"; for (const e of F.s.events) if (F.t >= e.t - .05) name = e.name;
  if (F.t >= F.end) name = "Touchdown";
  const words = name === "Touchdown" ? `Landed at ${fmt(-p.vy[F.N - 1], 1)} m/s with ${fmt(F.s.fuel_left)} kg of fuel left, enough to hover for about ${fmt(F.s.hover_s)} seconds` : PHASE[name];
  if ($("phase").textContent !== words) $("phase").textContent = words;
  if (mission) {
    const d = drop.geometry.attributes.position; d.setXYZ(0, _a.x, _a.y, _a.z);
    const fl = Number.isNaN(F.floor[i]) ? -4000 : F.floor[i], low = _a.clone().addScaledVector(_u, -(h - fl)); d.setXYZ(1, low.x, low.y, low.z); d.needsUpdate = true;
    cursor(i + f, h, go);
  }
}
let freeOffset = null, lastPos = new THREE.Vector3();
function followCam(h, dt) {
  const F = flight, mode = F.cam;
  lander.visible = mode !== "window";
  if (F.first || F.mode !== mode) { F.jump = true; F.mode = mode; F.first = false; lastPos.copy(_a);
    if (mode === "free") { cam.up.copy(_u); orbit.target.copy(_a); cam.position.copy(_a).addScaledVector(_f, -38).addScaledVector(_r, 24).addScaledVector(_u, 16); orbit.minDistance = 12; orbit.maxDistance = 60000; } }
  orbit.enabled = mode === "free"; const fov = mode === "window" ? 62 : mode === "ground" ? THREE.MathUtils.clamp(2.6 * Math.atan(45 / _a.distanceTo(eye.lengthSq() ? eye : cam.position)) / D2R, .8, 58) : 45; if (Math.abs(cam.fov - fov) > .01) { cam.fov = fov; cam.updateProjectionMatrix(); }
  if (mode === "free") { const d = _a.clone().sub(lastPos); cam.position.add(d); orbit.target.add(d); lastPos.copy(_a); orbit.update(); keepAbove(3); return; }
  lastPos.copy(_a); cam.up.copy(_u);
  const look = new THREE.Vector3(), mid = _a.clone().addScaledVector(_b, 2.6);
  if (mode === "chase") {
    // sit behind and to the sunny side, far enough up to see where it's going
    const side = Math.sign(_r.dot(sunDir)) || 1, close = 1 - THREE.MathUtils.smoothstep(h, 60, 900);
    eye.copy(mid).addScaledVector(_f, -30 + close * 4).addScaledVector(_r, side * (15 + close * 9)).addScaledVector(_u, 13 - close * 6.5);
    look.copy(mid).addScaledVector(_f, 10 * (1 - close)).addScaledVector(_u, -2.5 * (1 - close));
  } else if (mode === "window") {
    eye.copy(_a).addScaledVector(_b, 5.4).addScaledVector(_f, 2.2);
    look.copy(eye).addScaledVector(_f, 1).addScaledVector(_u, -THREE.MathUtils.lerp(.42, .22, THREE.MathUtils.smoothstep(h, 100, 6000)));
  } else {
    // stand on the sunny side, and tilt up only as much as it takes to keep the ground in the picture
    const base = F.pos[F.N - 1], s = sunDir.clone().addScaledVector(F.up[F.N - 1], -sunDir.dot(F.up[F.N - 1])).normalize(), r = new THREE.Vector3().crossVectors(s, F.up[F.N - 1]);
    eye.copy(base).addScaledVector(s, 48).addScaledVector(r, 40); lift(eye, 7);
    look.copy(mid); if (h < 60) look.lerp(base, .42);
  }
  cam.position.copy(eye); F.jump = false;
  keepAbove(2.2); cam.lookAt(look);
}
// Height of the ground under any 3D point near the area
function under(v) {
  const q = new THREE.Vector3().copy(O).addScaledVector(EX, v.x).addScaledVector(EY, v.y).addScaledVector(EZ, v.z), r = q.length(); q.divideScalar(r);
  const k = 2 * R / (1 + q.y), x = q.x * k, y = -q.z * k; return { alt: r - R, floor: groundHeight(x - area0.left, area0.top - y) };
}
function lift(v, up) { const g = under(v); v.y += g.floor + up - g.alt; }
function keepAbove(m) { if (!area) return; const g = under(cam.position); if (g.alt < g.floor + m) cam.position.y += g.floor + m - g.alt; }

// ---------- graphs ----------
let charts = [];
function chart(id, xs, lines, xmax, opts = {}) {
  const c = $(id), b = c.getBoundingClientRect(); if (!b.width) return null;
  const k = Math.min(devicePixelRatio, 2); c.width = b.width * k; c.height = b.height * k;
  const g = c.getContext("2d"), W = b.width, H = b.height, L = W < 200 ? 37 : 34, B = 16, T = 6, Rr = 4; g.scale(k, k);
  const lo = opts.lo ?? 0, hi = opts.hi, X = (x) => L + (opts.flip ? 1 - x / xmax : x / xmax) * (W - L - Rr), Y = (y) => T + (1 - (y - lo) / (hi - lo)) * (H - T - B);
  g.font = "10.5px B612, Verdana, sans-serif"; g.fillStyle = "#535d63"; g.strokeStyle = "#c4caca"; g.lineWidth = 1; g.textAlign = "right"; g.textBaseline = "middle";
  for (const y of W < 200 ? [opts.ys[0], opts.ys.at(-1)] : opts.ys) { g.beginPath(); g.moveTo(L, Y(y)); g.lineTo(W - Rr, Y(y)); g.stroke(); g.fillText(fmt(y), L - 5, Y(y)); }
  g.textBaseline = "alphabetic"; g.textAlign = "left"; if (W >= 200) g.fillText(opts.left, L, H - 3); g.textAlign = "right"; g.fillText(W < 200 && opts.short || opts.right, W - Rr, H - 3);
  if (opts.floor) { g.fillStyle = "#a9afae"; g.beginPath(); let on = false, last = 0; opts.floor.forEach((y, i) => { if (Number.isNaN(y)) return; const x = X(xs[i]); if (!on) { g.moveTo(x, Y(lo)); on = true; } g.lineTo(x, Y(y)); last = x; }); g.lineTo(last, Y(lo)); g.fill(); }
  for (const { ys, color, name, at } of lines) {
    g.strokeStyle = color; g.lineWidth = 2; g.beginPath(); ys.forEach((y, i) => i ? g.lineTo(X(xs[i]), Y(y)) : g.moveTo(X(xs[i]), Y(y))); g.stroke();
    if (name) { g.fillStyle = color; g.textAlign = "left"; g.fillText(name, X(xs[at]) + 6, Y(ys[at]) - 5); }
  }
  return { g, X, Y, img: g.getImageData(0, 0, c.width, c.height), colors: lines.map((l) => l.color) };
}
function drawGraphs() {
  if (!flight || !mission) return;
  const p = flight.p, end = flight.end, km = p.to_go.map((d) => d / 1000);
  charts = [
    chart("gPath", km, [{ ys: p.h.map((h) => h / 1000), color: "#0f5c9c" }], km[0], { flip: true, lo: -6, hi: 16, ys: [0, 5, 10, 15], floor: [...flight.floor].map((f) => f / 1000), left: `${fmt(km[0])} km away`, right: "Height in km", short: "km high" }),
    chart("gSpeed", p.t, [{ ys: p.vx, color: "#0f5c9c", name: "Forward", at: 150 }, { ys: p.vy.map((v) => -v), color: "#a8321f", name: "Falling", at: 150 }], end, { hi: 1800, ys: [0, 600, 1200, 1800], left: "0:00", right: "Meters per second", short: "m/s" }),
    chart("gFuel", p.t, [{ ys: p.fuel, color: "#1c766c" }], end, { hi: 9000, ys: [0, 3000, 6000, 9000], left: "0:00", right: "Kilograms left", short: "kg left" })];
}
function cursor(i, h, go) {
  const p = flight.p, j = Math.floor(i), at = [[go / 1000, [h / 1000]], [flight.t, [p.vx[j], -p.vy[j]]], [flight.t, [p.fuel[j]]]];
  charts.forEach((c, n) => { if (!c) return; c.g.putImageData(c.img, 0, 0); const [x, ys] = at[n];
    ys.forEach((y, m) => { c.g.fillStyle = c.colors[m]; c.g.strokeStyle = "#e6e8e6"; c.g.lineWidth = 2; c.g.beginPath(); c.g.arc(c.X(x), c.Y(y), 5, 0, 7); c.g.fill(); c.g.stroke(); }); });
}

// ---------- the little map of the whole pole ----------
const svg = (tag, attrs, ...kids) => { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const k in attrs) e.setAttribute(k, attrs[k]); e.append(...kids); return e; };
function drawPole() {
  const M = info.pole_m / 1000, name = $("poleName");
  const boxes = [...info.areas].sort((a, b) => b.size_km[0] - a.size_km[0]).map((a) => {
    const r = svg("rect", { x: a.left / 1000, y: -a.top / 1000, width: a.size_km[0], height: a.size_km[1], "data-id": a.id });
    r.onclick = () => { if (a.id !== area?.id) openArea(a.id); };
    r.onpointerenter = () => { name.textContent = a.name; }; r.onpointerleave = () => { name.textContent = area?.meta.name ?? ""; };
    return r; });
  $("poleMap").replaceChildren(svg("svg", { viewBox: `${-M} ${-M} ${2 * M} ${2 * M}` },
    svg("image", { href: "data/pole.webp", x: -M, y: -M, width: 2 * M, height: 2 * M }),
    ...boxes, svg("path", { d: "M-5 0H5M0-5V5", class: "pole" })));
}
function markPole(id) {
  $("area").value = id; $("poleName").textContent = area.meta.name;
  document.querySelectorAll("#poleMap rect").forEach((r) => r.classList.toggle("on", r.dataset.id === id));
  const on = document.querySelector("#poleMap .on"); if (on) on.parentNode.insertBefore(on, on.parentNode.lastChild);      // draw it on top
}

// ---------- page plumbing ----------
function setMission(on) {
  mission = on; shared.uMission.value = on ? 1 : 0; document.body.dataset.mission = on ? "on" : "off"; $("mission").setAttribute("aria-pressed", on);
  $("legend").hidden = !on; if (craterLines) craterLines.visible = on; if (flight) drawGraphs();
}
function waiting(text, v) { document.body.dataset.loading = "yes"; $("waitText").textContent = text; $("bar").value = v; $("bar").hidden = false; $("wait").classList.remove("done"); $("wait").querySelector("button")?.remove(); }
const done = () => { $("wait").classList.add("done"); delete document.body.dataset.loading; };
function failed(e, again) {
  console.error(e); waiting(`Couldn't load this. ${e.message}. Check your connection, then try again.`, 0); $("bar").hidden = true;
  $("wait").append(el("button", { type: "button", className: "go", textContent: "Try again", onclick: again }));
}
let viewH = innerHeight;
function resize() {
  const choosing = document.body.dataset.screen === "choose", w = innerWidth;
  viewH = choosing && w <= 760 ? Math.ceil(innerHeight * .48) : innerHeight;      // on a phone, draw only above the sheet
  const h = viewH; $("view").style.height = `${h}px`; renderer.setSize(w, h, false); cam.aspect = w / h;
  // keep the subject centered in the part of the screen the sheet doesn't cover
  if (choosing && w > 760) cam.setViewOffset(w, h, -372 / 2, 0, w, h); else cam.clearViewOffset();
  cam.updateProjectionMatrix(); if (flight) drawGraphs();
}
addEventListener("resize", resize);
$("area").onchange = (e) => openArea(e.target.value);
$("mission").onclick = () => setMission(!mission);
$("back").onclick = endFlight;
$("play").onclick = () => { if (flight.t >= flight.end) { flight.t = 0; flight.jump = true; } setPlaying(!flight.playing); };
$("seek").oninput = (e) => { flight.t = +e.target.value; flight.jump = true; if (flight.t < flight.end && !flight.playing) $("play").textContent = "Play"; };
$("camera").onchange = (e) => { flight.cam = e.target.value; };
addEventListener("keydown", (e) => { if (!flight) return; if (e.key === "Escape") endFlight(); if (e.key === " " && !/BUTTON|SELECT/.test(e.target.tagName)) { e.preventDefault(); $("play").click(); } });
orbit.addEventListener("start", () => { glide = null; });

let last = performance.now();
const _p = new THREE.Vector3();
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min((now - last) / 1000, .1); last = now;
  if (!area) return;
  if (flight) fly(dt);
  else {
    if (glide) { const k = Math.min((now - glide.start) / glide.ms, 1), e = 1 - Math.pow(1 - k, 3); cam.position.lerpVectors(glide.p0, glide.p1, e); orbit.target.lerpVectors(glide.t0, glide.t1, e); if (k === 1) glide = null; }
    orbit.update(); keepAbove(25);
    [...$("pins").children].forEach((b, i) => { sitePos(area.meta.sites[i], 0).project(cam) && _p.copy(sitePos(area.meta.sites[i])).project(cam);
      const show = _p.z < 1 && Math.abs(_p.x) < 1.05 && Math.abs(_p.y) < 1.05; b.style.visibility = show ? "visible" : "hidden";
      b.style.transform = `translate(${(_p.x + 1) / 2 * innerWidth}px,${(1 - _p.y) / 2 * viewH}px)`; });
  }
  pathLine.visible = drop.visible = mission && !!flight; shared.uEdge.value.z = flight && !mission ? 0 : 1;
  renderer.render(scene, cam);
}
(async function start() {
  try {
    info = await json("data/index.json"); R = info.moon_radius;
    const names = [...info.areas].sort((a, b) => a.name.localeCompare(b.name));
    $("area").replaceChildren(...names.map((a) => el("option", { value: a.id, textContent: `${a.name} (best risk ${fmt(a.best_risk, 1)})` })));
    const w = info.weights;
    $("howText").append(...[
      `Every spot where a ${info.zone_m} m wide landing zone fits gets a score from 0 (best) to 100. Under 25 is low risk, 25 to 50 is medium.`,
      `Ground steeper than ${info.slope_limit}° and steep craters under 1 km wide are blocked completely.`,
      `Slope adds up to ${w.slope} points: the average slope divided by ${info.slope_limit}°, times ${w.slope}.`,
      `Distance adds up to ${w.clearance}: nothing beyond ${info.clearance_m} m from blocked ground, more as you get closer.`,
      `Craters add up to ${w.craters}: the share of the zone covered by shallow craters or a big crater's floor.`,
      `Bumpiness adds up to ${w.roughness}: typical bump height divided by ${info.rough_m} m, times ${w.roughness}.`,
      "The points are a judgment call. Use them to compare sites, not as a chance of crashing. Boulders, sunlight and radio contact aren't included."].map((t) => el("p", { textContent: t })));
    $("legend").replaceChildren(...[["#129e8c", "Landing zone fits, low risk"], ["#edae1f", "Fits, medium risk"], ["#cc2e17", "Fits, high risk"], ["#8a3a30", "Steep crater, blocked"], ["#6f7a80", "Flat, but too tight to land"], ["#b9b6b0", "Too steep"]]
      .map(([c, t]) => { const i = el("i"); i.style.background = c; return el("div", {}, i, t); }));
    drawPole(); resize(); requestAnimationFrame(frame);
    const want = location.hash.slice(1); await openArea(info.areas.some((a) => a.id === want) ? want : info.areas[0].id);
  } catch (e) { failed(location.protocol === "file:" ? new Error("This page needs to run from a web server. In the project folder, run: python view.py") : e, () => location.reload()); }
})();
window.viewer = { get flight() { return flight; }, get area() { return area; }, cam, orbit, renderer };   // for testing
