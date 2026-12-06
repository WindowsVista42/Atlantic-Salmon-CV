// Point cloud viewer and 3D fish annotation tool for the served ZED recording. Colour point cloud, 1:1 scale, black background.
//
// Viewing (no session open): a random frame every few seconds. Desktop: orbit with the mouse, Space = next frame, +/- = point size.
// Headset: "ENTER VR"; the cloud appears in front of you at real size; any trigger = next random frame.
//
// Annotating: hold the LEFT grip for 1 s to start a session (again to end it). Everything is on the controllers; confirmations
// appear as text in front of you. Each fish is a row of keypoints placed head to tail, inside the
// fish; the list comes from the server (annotations.py, docs/fish-keypoints.md). Labels on the controllers say what the buttons do.
//   dominant hand (right; ?hand=left to swap): the yellow dot, ~12 cm in front of the controller, is the 3D cursor.
//     trigger = place the next keypoint at the cursor      grip = undo the last keypoint
//     pad / stick click = this keypoint is not visible
//   other hand: pad or stick right/left = frame +1/-1; up/down = jump forward/back by the time set in the server window.
//     Hold any direction to repeat it, in bigger steps the longer you hold; trigger = random frame; grip tap = mark the frame "empty" (no usable fish); grip hold = start/end session.
//   both grips held 0.6 s = recentre (the cloud goes back in front of you).
//   Vive: the trackpad must be clicked, not just touched. Labels save to the PC after every change.
// Desktop keys (no 3D cursor there): arrows = +-1 / +-N, J random, S session, E empty, U undo.
// URL options: ?interval=5  ?size=1.5 (point size)  ?hand=left  ?reach=0.15 (cursor distance, metres)  ?debug
import * as THREE from 'three';
import { VRButton } from 'three/addons/webxr/VRButton.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const params = new URLSearchParams(location.search);
const hud = document.getElementById('hud');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let sizeFactor = parseFloat(params.get('size') || '1');
const HAND = params.get('hand') === 'left' ? 'left' : 'right';
const REACH = parseFloat(params.get('reach')) || 0.12;
let KP = [];                                        // keypoint names, head to tail; sent by the server with the session
const KP_COLORS = [0xff4040, 0xffa030, 0xffee40, 0x40e060, 0x40a0ff, 0xc060ff];
class HttpError extends Error { constructor(status, text) { super(text); this.status = status; } }

// ---- scene ------------------------------------------------------------------------------------------------------------
// Create the WebGL context XR-compatible from the start. three.js otherwise calls gl.makeXRCompatible() when the session starts,
// which can make the browser recreate the context mid-"ENTER VR" (a known cause of "page isn't responding").
// powerPreference asks for the fast GPU on machines that have two.
// three.js uses the WebXR layers API (XRWebGLBinding projection layer + depth texture) whenever the browser reports
// renderState.layers, and the plain XRWebGLLayer otherwise. A raw WebXR sample (which uses XRWebGLLayer) ran on the Quest here
// while three.js's own webxr_vr_panorama example did not, so by default hide `layers` from three.js to take the XRWebGLLayer path.
// ?layers=1 turns that off. ?three=0.150.0 loads another three.js version (see index.html).
const useLayers = params.has('layers');
if (!useLayers && window.XRRenderState && 'layers' in XRRenderState.prototype) {
  Object.defineProperty(XRRenderState.prototype, 'layers', { get() { return undefined; }, configurable: true });
}
const canvas = document.createElement('canvas');
const gl = canvas.getContext('webgl2', { xrCompatible: true, antialias: false, alpha: false, powerPreference: 'high-performance' });
if (!gl) { hud.textContent = 'WebGL2 is not available in this browser'; throw new Error('no WebGL2'); }
const renderer = new THREE.WebGLRenderer({ canvas, context: gl });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.xr.enabled = true;
document.body.appendChild(renderer.domElement);
document.body.appendChild(VRButton.createButton(renderer));

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x000000);
const camera = new THREE.PerspectiveCamera(60, innerWidth / innerHeight, 0.02, 50);
camera.position.set(0, 0, 0);                       // where the ZED camera was
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0, -0.8);
controls.update();

// The cloud lives in `root`. ZED frame: x right, y down, z forward. three.js: y up, -z forward. (x,y,z) -> (x,-y,-z) is a
// proper rotation (180 degrees about x), so nothing is mirrored. Units are metres, so scale is 1:1.
const root = new THREE.Group();
scene.add(root);

const material = new THREE.ShaderMaterial({
  uniforms: { uAng: { value: 0.004 }, uPx: { value: 1000 }, uMaxPx: { value: 20 } },
  vertexColors: true,
  // Each point is a square of world size (angular spacing x depth), so gaps close at any distance and the splat shrinks
  // when you lean away. uPx is the viewport height in pixels (differs between desktop and headset).
  vertexShader: `
    uniform float uAng; uniform float uPx; uniform float uMaxPx;
    varying vec3 vColor;
    void main() {
      vColor = color;
      vec4 mv = modelViewMatrix * vec4(position, 1.0);
      gl_Position = projectionMatrix * mv;
      float world = uAng * max(-position.z, 0.05);
      gl_PointSize = clamp(world * projectionMatrix[1][1] * 0.5 * uPx / max(-mv.z, 0.01), 1.0, uMaxPx);   // cap: close-up overdraw can stall the GPU
    }`,
  fragmentShader: `varying vec3 vColor; void main() { gl_FragColor = vec4(vColor, 1.0); }`,
});

// Status panel (visible in the headset, where the page's text overlay is not): 1 m in front of the ZED camera origin, so of you
// once the cloud is placed at your head. Shown while waiting for the server or on errors, hidden while a frame is on screen.
const panelCanvas = document.createElement('canvas');
panelCanvas.width = 1024; panelCanvas.height = 384;
const panelTex = new THREE.CanvasTexture(panelCanvas);
const panel = new THREE.Mesh(new THREE.PlaneGeometry(1.0, 0.375),
  new THREE.MeshBasicMaterial({ map: panelTex, transparent: true, depthTest: false }));
panel.position.set(0, 0, -1.0);
panel.renderOrder = 10;
root.add(panel);
function drawPanel(text) {
  const g = panelCanvas.getContext('2d');
  g.clearRect(0, 0, 1024, 384);
  g.fillStyle = 'rgba(20,20,30,0.85)'; g.fillRect(0, 0, 1024, 384);
  g.fillStyle = '#e8e8e8'; g.font = '38px system-ui, sans-serif'; g.textBaseline = 'top';
  let y = 24;
  for (const para of text.split('\n')) {
    let line = '';
    for (const word of para.split(' ')) {
      if (g.measureText(line + word).width > 970 && line) { g.fillText(line, 24, y); y += 48; line = ''; }
      line += word + ' ';
    }
    g.fillText(line, 24, y); y += 48;
  }
  panelTex.needsUpdate = true;
  panel.visible = true;
}

// HUD: text that follows your head (yaw only), well below the line of sight so it stays off the data, tilted up to face you.
// Annotating: where you are / what comes next / the last confirmation. No session: the controls list.
const hudCanvas = document.createElement('canvas');
hudCanvas.width = 1024; hudCanvas.height = 640;
const HUD_DIST = 0.75, HUD_DROP = 0.42;                 // metres ahead of and below the head, to the HUD's top edge
const hudTex = new THREE.CanvasTexture(hudCanvas);
const hudMesh = new THREE.Mesh(new THREE.PlaneGeometry(0.64, 0.40).translate(0, -0.20, 0),     // origin = top edge
  new THREE.MeshBasicMaterial({ map: hudTex, transparent: true, depthTest: false }));
hudMesh.renderOrder = 20;
hudMesh.visible = false;
scene.add(hudMesh);
let hudKey = '';
function drawHud(lines) {
  const key = JSON.stringify(lines);
  if (key === hudKey) return;
  hudKey = key;
  const g = hudCanvas.getContext('2d');
  const row = lines.length > 3 ? 62 : 80;
  g.clearRect(0, 0, 1024, 640);
  g.fillStyle = 'rgba(10,10,20,0.78)'; g.fillRect(0, 0, 1024, lines.length * row);
  g.textBaseline = 'middle';
  lines.forEach((l, i) => {
    let size = 40;
    g.font = `${size}px system-ui, sans-serif`;
    while (g.measureText(l.t).width > 984 && size > 16) { size -= 2; g.font = `${size}px system-ui, sans-serif`; }   // shrink to fit
    g.fillStyle = l.c;
    g.fillText(l.t, 20, row / 2 + i * row);
  });
  hudTex.needsUpdate = true;
}

const v2 = new THREE.Vector2();
function viewportHeightPx(cam) {
  if (cam && cam.viewport) return cam.viewport.w;
  if (renderer.xr.isPresenting) {
    const layer = renderer.xr.getSession()?.renderState?.baseLayer;
    if (layer) return layer.framebufferHeight;
  }
  return renderer.getDrawingBufferSize(v2).y;
}

let cloud = null;
function showCloud(frame) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(frame.pos, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(frame.rgb, 3, true));
  geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, -1), 20);   // skip the bounds scan; it is never culled
  const next = new THREE.Points(geo, material);
  next.frustumCulled = false;
  next.onBeforeRender = (_r, _s, cam) => {
    material.uniforms.uPx.value = viewportHeightPx(cam);
    material.uniforms.uMaxPx.value = renderer.xr.isPresenting ? 8 : 20;      // the headset GPU is much weaker
  };
  if (cloud) { root.remove(cloud); cloud.geometry.dispose(); }
  root.add(next);
  cloud = next;
}

// ---- server calls -------------------------------------------------------------------------------------------------------
async function api(method, path, body) {
  const r = await fetch(path, { method, cache: 'no-store', headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
                                body: body === undefined ? undefined : JSON.stringify(body) });
  const text = await r.text();
  if (!r.ok) throw new HttpError(r.status, text || r.statusText);
  try { return JSON.parse(text); } catch (_) { return null; }
}

// ---- state --------------------------------------------------------------------------------------------------------------
let info = null;                                    // /api/info once the engine is ready
let session = { active: false, name: null, labeled: new Map() };      // labeled: frame -> number of fish (0 = marked empty)
let shown = null;                                   // { idx } frame on screen
let wantIdx = null;                                 // frame being navigated to (annotation); equals shown.idx when settled
let labelsFor = null;                               // frame whose labels are loaded into fishList
let fishList = [];                                  // [{ kps: [Vector3 | null, ...up to 4] }] in root space (metres, three.js axes)
let emptyFlag = false;
let lastDir = 1;
let lastHud = '';

function setSession(j) { KP = j.keypoints || KP; session = { active: !!j.active, name: j.name, labeled: new Map(j.labeled || []) }; }
async function refreshSession() { try { setSession(await api('GET', '/api/session')); } catch (e) { toast(`session: ${e.message}`, 4000); } }

// ---- toasts and the HUD text ---------------------------------------------------------------------------------------------
let toastText = '', toastUntil = 0, toastColor = '#ffe080';
function toast(text, ms = 2200, color = '#ffe080') {
  toastText = text; toastUntil = performance.now() + ms; toastColor = color;
  renderHud();
}
function hintLine() { return 'button functions are written on each controller'; }
function controlsList() {                           // shown while no session is open
  const dom = HAND, off = HAND === 'right' ? 'left' : 'right';
  return [
    `${dom} hand: trigger = place point, grip = undo`,
    `${dom} hand: pad / stick click = point not visible`,
    `${off} hand: pad / stick left, right = 1 frame (hold to scrub)`,
    `${off} hand: pad / stick up, down = jump (hold to repeat)`,
    `${off} hand: trigger = random frame`,
    `${off} hand: grip tap = no fish here, hold = end session`,
    'both grips held = recentre',
  ].map((t) => ({ t, c: '#cccccc' }));
}
function nearestOther() {
  if (!shown) return null;
  let best = null;
  for (const f of session.labeled.keys()) {
    if (f === shown.idx) continue;
    const d = Math.abs(f - shown.idx);
    if (best === null || d < best) best = d;
  }
  return best;
}
function editBlock() {                              // why the frame cannot be edited right now, or null
  if (!session.active) return 'no session: hold the left grip for 1 s to start one';
  if (!shown || wantIdx !== shown.idx) return `loading frame ${wantIdx ?? ''}...`;
  if (labelsFor !== shown.idx) return 'loading labels...';
  return null;
}
function hudLines() {
  if (!info) return [{ t: 'waiting for the server...', c: '#cccccc' }];
  const lines = [];
  if (!session.active) {
    lines.push({ t: 'viewing: no annotation session open', c: '#cccccc' });
    lines.push({ t: 'hold a grip for 1 s to start a session', c: '#90d0ff' });
    const live = ctls.filter((c) => c.userData.src).map(describe);
    lines.push(performance.now() < toastUntil ? { t: toastText, c: toastColor }
      : { t: `controllers seen: ${live.length ? live.join(', ') : 'none'}   last: ${lastEvt}`, c: '#8a8a8a' });
    lines.push(...controlsList());
    return lines;
  } else {
    const idx = shown ? shown.idx : '?';
    const near = nearestOther();
    lines.push({ t: `${session.name}   frame ${idx} / ${info.frame_hi}${shown ? ` (${(shown.idx / info.fps).toFixed(1)} s)` : ''}   ` +
                    `${session.labeled.size} frames labeled${near !== null ? `   nearest other: ${near}` : ''}`, c: '#e8e8e8' });
    const block = editBlock();
    let l2;
    if (block) l2 = block;
    else if (emptyFlag) l2 = 'this frame is marked EMPTY (no usable fish)';
    else {
      const last = fishList[fishList.length - 1];
      if (last && last.kps.length < KP.length) l2 = `fish ${fishList.length}: next ${KP[last.kps.length]} (${last.kps.length + 1}/${KP.length})`;
      else l2 = `${fishList.length} fish here; next: ${KP[0]} of fish ${fishList.length + 1}`;
    }
    lines.push({ t: l2, c: '#90e0a0' });
  }
  if (performance.now() < toastUntil) lines.push({ t: toastText, c: toastColor });
  else lines.push({ t: hintLine(), c: '#8a8a8a' });
  return lines;
}
function renderHud() {
  const lines = hudLines();
  drawHud(lines);
  if (lastHud) hud.textContent = lastHud + '\n' + lines.map((l) => l.t).join('\n') + debugText();
}
setInterval(renderHud, 250);

// ---- headset placement and controllers -----------------------------------------------------------------------------------
let needPlace = false;
const tmpP = new THREE.Vector3(), tmpS = new THREE.Vector3(), tmpQ = new THREE.Quaternion(), tmpE = new THREE.Euler();
function placeAtHead() {                            // the ZED camera origin goes where your head is, facing where you face
  renderer.xr.getCamera().matrixWorld.decompose(tmpP, tmpQ, tmpS);
  tmpE.setFromQuaternion(tmpQ, 'YXZ');
  root.position.copy(tmpP);
  root.rotation.set(0, tmpE.y, 0);
}
renderer.xr.addEventListener('sessionstart', () => { controls.enabled = false; needPlace = true; });
renderer.xr.addEventListener('sessionend', () => { controls.enabled = true; root.position.set(0, 0, 0); root.rotation.set(0, 0, 0); hudMesh.visible = false; });

let connectCount = 0;
const bodyGeo = new THREE.CylinderGeometry(0.014, 0.008, REACH - 0.01, 12);       // thick end at the hand (+z after rotation)
const cursorGeo = new THREE.SphereGeometry(0.005, 14, 10);
const ctls = [0, 1].map((i) => {
  const c = renderer.xr.getController(i);
  c.userData = { src: null, order: 0, pressed: false };
  const body = new THREE.Mesh(bodyGeo, new THREE.MeshBasicMaterial({ color: 0x9aa0a8 }));
  body.rotation.x = Math.PI / 2;
  body.position.z = -(REACH - 0.01) / 2;
  const cursor = new THREE.Mesh(cursorGeo, new THREE.MeshBasicMaterial({ color: 0xffe040, depthTest: false }));
  cursor.position.z = -REACH;
  cursor.renderOrder = 8;
  c.add(body, cursor);
  c.userData.body = body; c.userData.cursor = cursor;
  c.visible = false;
  c.addEventListener('connected', (e) => { c.userData.src = e.data; c.userData.order = ++connectCount; c.visible = true; });
  c.addEventListener('disconnected', () => { c.userData.src = null; c.visible = false; });
  c.addEventListener('selectstart', () => { c.userData.pressed = true; lastEvt = `trigger on ${describe(c)}`; onTrigger(c); });
  c.addEventListener('selectend', () => { c.userData.pressed = false; });
  c.addEventListener('squeezestart', () => onGripDown(c));
  c.addEventListener('squeezeend', () => onGripUp(c));
  scene.add(c);
  return c;
});
const OTHER_HAND = HAND === 'right' ? 'left' : 'right';
function roles() {                                  // dominant = the controller of HAND; falls back on connection order
  const live = ctls.filter((c) => c.userData.src);
  let dom = live.find((c) => c.userData.src.handedness === HAND);
  let other = live.find((c) => c !== dom && c.userData.src.handedness === OTHER_HAND);
  if (!dom && !other && live.length) {
    live.sort((a, b) => a.userData.order - b.userData.order);
    [dom, other] = live;
  } else if (!dom) dom = live.find((c) => c !== other);
  else if (!other) other = live.find((c) => c !== dom);
  return { dom, other };
}
function buzz(c, strength = 0.5, ms = 40) {
  const gp = c?.userData.src?.gamepad;
  try {
    const act = gp?.hapticActuators?.[0];
    if (act?.pulse) act.pulse(strength, ms);
    else gp?.vibrationActuator?.playEffect?.('dual-rumble', { duration: ms, strongMagnitude: strength, weakMagnitude: strength });
  } catch (_) { /* no haptics on this device */ }
}

// ---- annotation: keypoints ----------------------------------------------------------------------------------------------
const markers = new THREE.Group();
root.add(markers);
const sphereGeo = new THREE.SphereGeometry(0.006, 14, 10);
const sphereMats = KP_COLORS.map((c) => new THREE.MeshBasicMaterial({ color: c, depthTest: false, transparent: true }));
const r1 = (v) => Math.round(v * 10) / 10;

function fishCurve(fish) {
  const vis = fish.kps.filter(Boolean);
  return vis.length >= 2 ? new THREE.CatmullRomCurve3(vis, false, 'centripetal') : null;
}
function fishLengthCm(fish) {
  const curve = fishCurve(fish);
  return curve ? curve.getLength() * 100 : null;
}
function lengthSprite(text, at) {
  const c = document.createElement('canvas'); c.width = 256; c.height = 64;
  const g = c.getContext('2d');
  g.fillStyle = 'rgba(0,0,0,0.6)'; g.fillRect(0, 0, 256, 64);
  g.fillStyle = '#ffffff'; g.font = '44px system-ui, sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText(text, 128, 34);
  const tex = new THREE.CanvasTexture(c);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
  sp.scale.set(0.08, 0.02, 1);
  sp.position.copy(at).add(new THREE.Vector3(0, 0.03, 0));
  sp.renderOrder = 7;
  sp.userData.dispose = () => { tex.dispose(); sp.material.dispose(); };
  return sp;
}
function clearMarkers() {
  for (const ch of [...markers.children]) { markers.remove(ch); ch.userData.dispose?.(); }
}
function rebuildMarkers() {
  clearMarkers();
  for (const fish of fishList) {
    let lastVisible = null;
    fish.kps.forEach((p, k) => {
      if (!p) return;
      const s = new THREE.Mesh(sphereGeo, sphereMats[k]);
      s.position.copy(p); s.renderOrder = 6;
      markers.add(s);
      lastVisible = p;
    });
    const curve = fishCurve(fish);
    if (curve) {
      const geo = new THREE.TubeGeometry(curve, 48, 0.0018, 6, false);
      const mat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.7, depthTest: false });
      const tube = new THREE.Mesh(geo, mat);
      tube.renderOrder = 5;
      tube.userData.dispose = () => { geo.dispose(); mat.dispose(); };
      markers.add(tube);
      markers.add(lengthSprite(`${(curve.getLength() * 100).toFixed(1)} cm`, lastVisible));
    }
  }
}
function clearFish() { fishList = []; emptyFlag = false; rebuildMarkers(); }

let saveChain = Promise.resolve();
function saveLabels() {                             // after every change; only complete fish (every keypoint placed or skipped) are stored
  if (!shown || labelsFor !== shown.idx) return;
  const idx = shown.idx;
  const done = fishList.filter((f) => f.kps.length === KP.length);
  const body = {
    status: done.length ? 'labeled' : (emptyFlag ? 'empty' : 'none'),
    fish: done.map((f) => ({ kps: f.kps.map((p) => (p ? [r1(p.x * 1000), r1(-p.y * 1000), r1(-p.z * 1000)] : null)) })),
  };
  saveChain = saveChain
    .then(() => api('PUT', `/api/labels/${idx}`, body))
    .then((j) => { if (j) setSession(j); })
    .catch((e) => { toast(`SAVE FAILED for frame ${idx}: ${e.message}`, 9000, '#ff7070'); if (e.status === 409) refreshSession(); });
}
async function loadLabels(idx) {
  labelsFor = null;
  let rec = null;
  try { rec = await api('GET', `/api/labels/${idx}`); } catch (e) { if (e.status !== 404) toast(`could not read labels: ${e.message}`, 6000, '#ff7070'); else rec = null; }
  if (!shown || shown.idx !== idx) return;
  fishList = (rec?.fish || []).map((f) => ({ kps: f.kps.map((p) => (p ? new THREE.Vector3(p[0] / 1000, -p[1] / 1000, -p[2] / 1000) : null)) }));
  emptyFlag = rec?.status === 'empty';
  labelsFor = idx;
  rebuildMarkers();
  renderHud();
}

function addKeypoint(p) {                           // p: Vector3 in root space, or null = "not visible"
  const block = editBlock();
  if (block) { toast(block, 2500, '#ffb070'); return false; }
  let fish = fishList[fishList.length - 1];
  if (!fish || fish.kps.length === KP.length) { fish = { kps: [] }; fishList.push(fish); }
  const k = fish.kps.length;
  fish.kps.push(p);
  emptyFlag = false;
  rebuildMarkers();
  saveLabels();
  if (fish.kps.length === KP.length) {
    const cm = fishLengthCm(fish);
    toast(`Fish ${fishList.length} saved: ${cm !== null ? cm.toFixed(1) + ' cm' : 'too few visible points'}`, 3000, '#90e0a0');
  } else toast(p ? `${KP[k]} placed (${k + 1}/${KP.length})` : `${KP[k]} marked not visible (${k + 1}/${KP.length})`, 1500);
  return true;
}
function undoKeypoint() {
  const block = editBlock();
  if (block) { toast(block, 2500, '#ffb070'); return; }
  const fish = fishList[fishList.length - 1];
  if (!fish) { toast(emptyFlag ? 'frame is marked empty; tap the left grip to unmark' : 'nothing to undo', 1800, '#ffb070'); return; }
  const k = fish.kps.length - 1;
  fish.kps.pop();
  if (!fish.kps.length) fishList.pop();
  rebuildMarkers();
  saveLabels();
  toast(`undid ${KP[k]}`, 1500);
}
function toggleEmpty() {
  const block = editBlock();
  if (block) { toast(block, 2500, '#ffb070'); return; }
  if (fishList.length) { toast('this frame has fish; undo them first (dominant grip)', 3000, '#ffb070'); return; }
  emptyFlag = !emptyFlag;
  saveLabels();
  toast(emptyFlag ? `Frame ${shown.idx} marked EMPTY (no usable fish)` : `Frame ${shown.idx} unmarked`, 2500);
}
function dropPartialFish() {
  const last = fishList[fishList.length - 1];
  if (last && last.kps.length < KP.length) { fishList.pop(); rebuildMarkers(); toast('unfinished fish discarded', 2500, '#ffb070'); }
}

// ---- annotation: frames -------------------------------------------------------------------------------------------------
let pumping = false;
function present(f) {
  const tShow = performance.now();
  showCloud(f);
  shown = { idx: f.idx };
  labelsFor = null;
  fishList = []; emptyFlag = false; rebuildMarkers();
  dbgLoad = `frame ${f.idx}: download ${(f.ms - f.decodeMs).toFixed(0)} ms, decode ${f.decodeMs.toFixed(0)} ms, build geometry ${(performance.now() - tShow).toFixed(0)} ms`;
  if (debug) console.log('[xr]', dbgLoad, `${f.n} points`);
  panel.visible = false;
  lastHud = (`${info.svo}   frame ${f.idx} (${(f.idx / info.fps).toFixed(1)} s)   ${f.n.toLocaleString()} points   `
       + `${f.kb.toFixed(0)} KB in ${f.ms.toFixed(0)} ms\ncalibration: ${info.calibration}   depth: ${info.depth_mode}\n`
       + `mouse: orbit   Space: next   arrows: +-1 / +-N   J: random   S: session   E: empty   U: undo   +/-: point size`);
  renderHud();
}
async function ensureInfo() { while (!info) await sleep(200); }
const clampIdx = (i) => Math.min(info.frame_hi, Math.max(info.frame_lo, i));

async function pump() {                             // loads wantIdx; moves made while a frame loads just change the target
  if (pumping) return;
  pumping = true;
  try {
    while (session.active && wantIdx !== null && (!shown || shown.idx !== wantIdx)) {
      const idx = wantIdx;
      try {
        await ensureInfo();
        const f = await fetchFrame(idx, true);
        if (!info || f.version !== info.version) { info = null; continue; }     // settings changed under us
        if (wantIdx !== idx) continue;                                          // the target moved on; the frame stays cached
        present(f);
        await loadLabels(idx);
      } catch (e) {
        if (!(e instanceof HttpError)) { toast(`cannot reach the server (${e.message})`, 3000, '#ff7070'); await sleep(1000); continue; }
        if (e.status === 409 || e.status === 503) { info = null; toast(`server: ${e.message}`, 3000, '#ffb070'); await sleep(500); continue; }
        if (wantIdx !== idx) continue;
        toast(`frame ${idx}: ${e.message}`, 4000, '#ff7070');                   // corrupted frame etc.: carry on in the same direction
        const alt = info ? clampIdx(idx + lastDir) : idx;
        wantIdx = alt !== idx ? alt : (shown ? shown.idx : null);
      }
    }
  } finally { pumping = false; renderHud(); }
}
function goTo(idx) {
  if (!session.active || !info) return;
  const base = wantIdx ?? shown?.idx ?? info.frame_lo;
  const target = clampIdx(idx);
  if (target === base) { toast(idx < info.frame_lo ? 'first frame of the range' : 'last frame of the range', 1500, '#ffb070'); return; }
  lastDir = target > base ? 1 : -1;
  dropPartialFish();
  wantIdx = target;
  renderHud();
  pump();
}
function step(dir, big) { if (session.active && info) goTo((wantIdx ?? shown?.idx ?? info.frame_lo) + dir * (big ? info.skip : 1)); }
function randomIdx() { return info.frame_lo + Math.floor(Math.random() * (info.frame_hi - info.frame_lo + 1)); }
function jumpRandom() { if (session.active && info) goTo(randomIdx()); }

// ---- annotation: session ------------------------------------------------------------------------------------------------
let sessionBusy = false;
async function toggleSession() {
  if (sessionBusy) return;
  sessionBusy = true;
  try {
    if (!info) { toast('server not ready', 2500, '#ffb070'); return; }
    if (session.active) {
      const name = session.name, n = session.labeled.size;
      setSession(await api('POST', '/api/session/end'));
      wantIdx = null;
      clearFish();
      toast(`Session ${name} ended: ${n} frames labeled`, 5000, '#90e0a0');
      skip();
    } else {
      const j = await api('POST', '/api/session/start', {});
      setSession(j);
      skip();                                       // wake the viewer loop so it stops swapping
      toast(`Session ${j.name} ${j.labeled.length ? `resumed: ${j.labeled.length} frames labeled` : 'started'}`, 5000, '#90e0a0');
      if (shown) { wantIdx = shown.idx; await loadLabels(shown.idx); }
    }
  } catch (e) { toast(`session: ${e.message}`, 8000, '#ff7070'); }
  finally { sessionBusy = false; renderHud(); }
}

// ---- controller input ---------------------------------------------------------------------------------------------------
function onTrigger(c) {
  const { dom, other } = roles();
  if (!session.active) { skip(); return; }          // viewing: any trigger = next random frame
  if (c === dom) {
    const block = editBlock();
    if (block) { toast(block, 2500, '#ffb070'); return; }
    const p = new THREE.Vector3();
    c.userData.cursor.getWorldPosition(p);
    root.updateMatrixWorld(true);
    root.worldToLocal(p);
    if (addKeypoint(p)) buzz(c, 0.6, 40);
  } else if (c === other) jumpRandom();
}
// Grips, decided on release or by how long they are held:
//   tap (< 0.5 s)          dominant: undo the last keypoint;  other: mark the frame empty
//   hold 1.2 s             start a session (either hand while none is open), or end it (other hand)
//   both held 0.6 s        recentre: the cloud is put back in front of you, facing where you look
const gripState = new Map();                        // controller -> { t: when it went down, used: a hold already acted }
function onGripDown(c) {
  const { dom, other } = roles();
  lastEvt = `grip down on ${describe(c)} (role: ${c === dom ? 'dominant' : c === other ? 'other' : 'none'})`;
  gripState.set(c, { t: performance.now(), used: false });
}
function onGripUp(c) {
  const g = gripState.get(c);
  gripState.delete(c);
  if (!g || g.used) return;
  const { dom, other } = roles();
  if (performance.now() - g.t >= 500) { toast('cancelled', 1000, '#cccccc'); return; }
  if (!session.active) toast('hold a grip for 1 s to start a session', 2500, '#90d0ff');
  else if (c === dom) { undoKeypoint(); buzz(c, 0.3, 30); }
  else if (c === other) toggleEmpty();
}
const describe = (c) => `${c.userData.src?.handedness ?? '?'} (${c.userData.src?.profiles?.[0] ?? 'unknown profile'})`;
let lastEvt = 'no controller input yet';
function pollGrip(now) {
  const live = ctls.filter((c) => c.userData.src);
  const both = live.length === 2 && live.every((c) => gripState.has(c) && !gripState.get(c).used);
  if (both) {
    const held = now - Math.max(...live.map((c) => gripState.get(c).t));
    if (held > 600) {
      live.forEach((c) => { gripState.get(c).used = true; buzz(c, 0.6, 80); });
      needPlace = true;
      toast('Recentred: cloud placed in front of you', 2500, '#90e0a0');
    } else if (held > 150) toast('keep holding both grips to recentre...', 300, '#90d0ff');
    return;
  }
  const { other } = roles();
  for (const [c, g] of gripState) {
    if (g.used || !(c === other || !session.active)) continue;      // ending a session needs the other hand
    const held = now - g.t;
    if (held > 1200) { g.used = true; buzz(c, 0.7, 120); toggleSession(); }
    else if (held > 500) toast(session.active ? 'keep holding to END the session...' : 'keep holding to START a session...', 300, '#90d0ff');
  }
}
const classify = (x, y) => {                        // [direction, big?] from a pad/stick position; up (y < 0) = +N
  if (Math.hypot(x, y) < 0.3) return null;
  if (Math.abs(x) >= Math.abs(y)) return [x > 0 ? 1 : -1, false];
  return [y < 0 ? 1 : -1, true];
};
// Hold a direction to scrub: after SCRUB_DELAY, step at most every SCRUB_EVERY ms, and only once the previous frame is on screen
// with its labels, so a slow server lowers the rate instead of falling behind. The step grows the longer it is held.
// A step is 1 frame (left/right) or one jump (up/down).
const SCRUB_DELAY = 400, SCRUB_EVERY = 100;
const scrubStride = (heldMs) => (heldMs < 2000 ? 1 : heldMs < 4000 ? 3 : 10);       // 1-frame or 1-jump units per step
const settled = () => !pumping && !!shown && wantIdx === shown.idx && labelsFor === shown.idx;
function scrub(st, dir, big, now) {
  if (now - st.since < SCRUB_DELAY || now - st.lastStep < SCRUB_EVERY || !settled()) return;
  const target = clampIdx(shown.idx + dir * scrubStride(now - st.since) * (big ? info.skip : 1));
  if (target === shown.idx) return;                 // at the end of the range
  st.lastStep = now; st.scrubbed = true;
  goTo(target);
}
function endScrub(st) {                             // stay on the frame being looked at, not one still on its way
  if (st.scrubbed && shown && session.active) wantIdx = shown.idx;
  st.scrubbed = false;
}
function pollNav(c, now) {                          // other hand: thumbstick (Quest) or clicked trackpad (Vive)
  const gp = c.userData.src?.gamepad;
  if (!gp) return;
  const st = (c.userData.nav ??= { held: null, since: 0, lastStep: 0, scrubbed: false });
  const a = gp.axes;
  const click = !!gp.buttons[2]?.pressed;           // touchpad button; touching alone does nothing, so a resting thumb is safe
  const d = Math.hypot(a[2] || 0, a[3] || 0) > 0.7 ? classify(a[2], a[3]) : click ? classify(a[0] || 0, a[1] || 0) : null;
  const key = d ? d.join() : null;
  if (key !== st.held) {                            // pressed, released or changed direction: one step per press
    endScrub(st);
    st.held = key; st.since = st.lastStep = now;
    if (d) step(d[0], d[1]);
  } else if (d) scrub(st, d[0], d[1], now);         // still held
}
function pollDominant(c) {                          // click of the pad / stick = this keypoint is not visible
  const gp = c.userData.src?.gamepad;
  if (!gp) return;
  const down = !!(gp.buttons[3]?.pressed || gp.buttons[2]?.pressed);
  if (down && !c.userData.padDown && session.active) { if (addKeypoint(null)) buzz(c, 0.3, 30); }
  c.userData.padDown = down;
}
// What each button does, written on the controller itself (below and behind it, away from the cursor and the data).
function controllerLabel(c) {
  const cv = document.createElement('canvas'); cv.width = 512; cv.height = 256;
  const tex = new THREE.CanvasTexture(cv);
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(0.13, 0.065),
    new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthTest: false }));
  mesh.position.set(0, -0.045, 0.05);
  mesh.rotation.x = -Math.PI / 4;
  mesh.renderOrder = 15;
  c.add(mesh);
  return { cv, tex, mesh, key: '' };
}
function labelLines(isDom) {
  if (!session.active) return ['hold grip 1 s:', 'start session', 'trigger: next frame'];
  return isDom
    ? ['TRIGGER  place point', 'GRIP  undo', 'PAD CLICK  not visible']
    : ['PAD < >  frame (hold: scrub)', 'PAD up/down  jump (hold: scrub)', 'TRIGGER  random frame', 'GRIP tap: no fish', 'GRIP hold: end session'];
}
function updateLabel(c, isDom) {
  const l = (c.userData.label ??= controllerLabel(c));
  const lines = labelLines(isDom);
  const key = lines.join('|');
  if (key === l.key) return;
  l.key = key;
  const g = l.cv.getContext('2d');
  g.clearRect(0, 0, 512, 256);
  g.fillStyle = 'rgba(10,10,20,0.78)'; g.fillRect(0, 0, 512, 256);
  g.fillStyle = '#ffffff'; g.font = '34px system-ui, sans-serif'; g.textBaseline = 'middle';
  lines.forEach((t, i) => g.fillText(t, 14, 28 + i * 50, 484));
  l.tex.needsUpdate = true;
}
function pollInput(now) {
  const { dom, other } = roles();
  for (const c of [dom, other]) if (c) updateLabel(c, c === dom);
  for (const c of ctls) {
    c.userData.body.material.color.setHex(c === dom ? 0x9aa0a8 : 0x5a78a0);
    c.userData.cursor.visible = c === dom;
    c.userData.cursor.scale.setScalar(c.userData.pressed ? 1.5 : 1);
  }
  pollGrip(now);
  if (other && session.active) pollNav(other, now);
  if (dom) pollDominant(dom);
}

addEventListener('keydown', (e) => {
  if (e.target instanceof HTMLInputElement) return;
  if (e.code === 'Space') { e.preventDefault(); session.active ? jumpRandom() : skip(); return; }
  const arrows = { ArrowRight: [1, false], ArrowLeft: [-1, false], ArrowUp: [1, true], ArrowDown: [-1, true] };
  if (arrows[e.code]) { e.preventDefault(); step(...arrows[e.code]); return; }
  if (e.key === 'j') jumpRandom();
  else if (e.key === 's') toggleSession();
  else if (e.key === 'e') toggleEmpty();
  else if (e.key === 'u') undoKeypoint();
  else if (e.key === 'r') needPlace = true;
  else if (e.key === '+' || e.key === '=') sizeFactor *= 1.25;
  else if (e.key === '-') sizeFactor /= 1.25;
  applySize();
});
addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight);
});
// For scripted checks without a headset: window.annot.place(x_mm, y_mm, z_mm) in the ZED frame, .undo(), .skipPoint(), .state()
window.annot = {
  place: (x, y, z) => addKeypoint(new THREE.Vector3(x / 1000, -y / 1000, -z / 1000)),
  skipPoint: () => addKeypoint(null), nav: pollNav, undo: undoKeypoint, empty: toggleEmpty, session: toggleSession, step, goTo,
  state: () => ({ session: { ...session, labeled: [...session.labeled] }, shown, wantIdx, labelsFor, emptyFlag,
                  fish: fishList.map((f) => f.kps.map((p) => (p ? [p.x * 1000, -p.y * 1000, -p.z * 1000] : null))),
                  hud: hudLines().map((l) => l.t) }),
};

function applySize() {
  const fx = info?.K?.fx || 733;
  material.uniforms.uAng.value = (info?.stride || 2) * 1.6 / fx * sizeFactor;
}

// ?debug shows frame rate, the longest main-thread stall and per-frame costs, to find out why a page freezes
const debug = params.has('debug');
let dbgFrames = 0, dbgT = performance.now(), dbgFps = 0, dbgLongest = 0, dbgRender = 0, dbgLoad = '';
if (debug && 'PerformanceObserver' in window) {
  try { new PerformanceObserver((l) => { for (const e of l.getEntries()) dbgLongest = Math.max(dbgLongest, e.duration); }).observe({ entryTypes: ['longtask'] }); } catch (_) {}
}
function debugText() {
  return debug ? `\n[debug] three r${THREE.REVISION}, XR path: ${useLayers ? 'layers API' : 'XRWebGLLayer'}, ${dbgFps.toFixed(0)} fps, ` +
                 `render call ${dbgRender.toFixed(1)} ms, longest main-thread stall ${dbgLongest.toFixed(0)} ms, ` +
                 `canvas ${renderer.domElement.width}x${renderer.domElement.height}\n[debug] ${dbgLoad}` : '';
}

renderer.setAnimationLoop((_t, xrFrame) => {
  if (needPlace && xrFrame) { placeAtHead(); needPlace = false; }
  if (!renderer.xr.isPresenting) { controls.update(); hudMesh.visible = false; }
  else {
    pollInput(performance.now());
    const xc = renderer.xr.getCamera();             // HUD: ahead of the head and well below, tilted up to face it
    xc.matrixWorld.decompose(tmpP, tmpQ, tmpS);
    tmpE.setFromQuaternion(tmpQ, 'YXZ');
    hudMesh.position.set(tmpP.x - Math.sin(tmpE.y) * HUD_DIST, tmpP.y - HUD_DROP, tmpP.z - Math.cos(tmpE.y) * HUD_DIST);
    hudMesh.rotation.set(-Math.atan2(HUD_DROP, HUD_DIST), tmpE.y, 0, 'YXZ');
    hudMesh.visible = true;
  }
  const t0 = performance.now();
  renderer.render(scene, camera);
  if (debug) {
    dbgRender = performance.now() - t0;
    dbgFrames++;
    if (t0 - dbgT > 1000) {
      dbgFps = dbgFrames * 1000 / (t0 - dbgT); dbgFrames = 0; dbgT = t0;
      if (lastHud) {
        hud.textContent = lastHud + debugText();
        if (renderer.xr.isPresenting) drawPanel(hud.textContent);      // in the headset the page text is not visible
      }
    }
  }
});

// ---- data ---------------------------------------------------------------------------------------------------------------
async function getInfo() {
  for (;;) {
    try {
      const r = await fetch('/api/info', { cache: 'no-store' });
      const j = await r.json();
      if (j.state === 'ready') return j;
      setHud(`server: ${j.message}`);
    } catch (e) { setHud(`cannot reach the server (${e.message}); retrying`); }
    await sleep(2000);
  }
}

async function fetchFrame(idx, prefetch = false) {
  const t0 = performance.now();
  const r = await fetch(`/api/frame/${idx}${prefetch ? '?prefetch=1' : ''}`, { cache: 'no-store' });
  if (!r.ok) throw new HttpError(r.status, await r.text());
  const buf = await r.arrayBuffer();
  const tFetched = performance.now();
  const dv = new DataView(buf);
  if (String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3)) !== 'PCL1') throw new HttpError(0, 'bad frame data');
  const n = dv.getUint32(4, true), frameIdx = dv.getUint32(8, true), version = dv.getUint32(12, true);
  const mm = new Int16Array(buf, 16, n * 3);
  const rgb = new Uint8Array(buf, 16 + n * 6, n * 3);
  const pos = new Float32Array(n * 3);
  for (let k = 0; k < n; k++) {                      // mm -> m, ZED -> three.js axes
    pos[3 * k] = mm[3 * k] * 0.001;
    pos[3 * k + 1] = -mm[3 * k + 1] * 0.001;
    pos[3 * k + 2] = -mm[3 * k + 2] * 0.001;
  }
  const tDone = performance.now();
  return { pos, rgb, n, idx: frameIdx, version, ms: tDone - t0, kb: buf.byteLength / 1024, decodeMs: tDone - tFetched };
}

// viewing mode. null means "settings changed or engine busy: reload info"
async function loadRandom() {
  for (;;) {
    const idx = info.frame_lo + Math.floor(Math.random() * (info.frame_hi - info.frame_lo + 1));
    try {
      const f = await fetchFrame(idx);
      return f.version === info.version ? f : null;
    } catch (e) {
      if (e.status === 409) return null;
      if (e.status === 503) { setHud(`server: ${e.message}`); return null; }
      setHud(`frame ${idx}: ${e.message}`);          // corrupted frame etc.: try another one
      await sleep(300);
    }
  }
}

let skipNow = null;
function skip() { if (skipNow) skipNow(); }
function sleepOrSkip(ms) { return new Promise((res) => { skipNow = res; setTimeout(res, ms); }); }

function setHud(text) { lastHud = ''; hud.textContent = text; drawPanel(text); }   // waiting / error messages: page overlay and headset panel

(async function main() {
  let next = null;
  for (;;) {
    if (!info) {
      info = await getInfo();
      next = null;
      applySize();
      await refreshSession();                        // a session may already be open (page reload, or another page started it)
    }
    if (session.active) {                            // annotating: frames move only when you move them (see pump)
      next = null;
      if (!shown && wantIdx === null && !pumping) jumpRandom();
      await sleep(150);
      continue;
    }
    if (!next) next = loadRandom();
    const f = await next;
    next = null;
    if (session.active) continue;                    // a session started while this frame was loading
    if (!f) { info = null; await sleep(500); continue; }
    present(f);
    next = loadRandom();                             // fetch the next one while this one is on screen
    const interval = parseFloat(params.get('interval')) || info.interval_s;
    await sleepOrSkip(interval * 1000);
  }
})();
