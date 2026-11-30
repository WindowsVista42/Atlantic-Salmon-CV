// Shows random frames of the served ZED recording as a colour point cloud, 1:1 scale, black background.
// Desktop: orbit with the mouse (Space = next frame, +/- = point size). Headset: press "ENTER VR"; the cloud appears in
// front of you at real size. Controller trigger = next frame, grip = put the cloud back in front of you.
// URL options: ?interval=5 (seconds per frame, overrides the server setting)  ?size=1.5 (point size factor)
import * as THREE from 'three';
import { VRButton } from 'three/addons/webxr/VRButton.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const params = new URLSearchParams(location.search);
const hud = document.getElementById('hud');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let sizeFactor = parseFloat(params.get('size') || '1');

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

// ---- headset placement and input ----------------------------------------------------------------------------------------
let needPlace = false;
const tmpP = new THREE.Vector3(), tmpS = new THREE.Vector3(), tmpQ = new THREE.Quaternion(), tmpE = new THREE.Euler();
function placeAtHead() {                            // the ZED camera origin goes where your head is, facing where you face
  renderer.xr.getCamera().matrixWorld.decompose(tmpP, tmpQ, tmpS);
  tmpE.setFromQuaternion(tmpQ, 'YXZ');
  root.position.copy(tmpP);
  root.rotation.set(0, tmpE.y, 0);
}
renderer.xr.addEventListener('sessionstart', () => { controls.enabled = false; needPlace = true; });
renderer.xr.addEventListener('sessionend', () => { controls.enabled = true; root.position.set(0, 0, 0); root.rotation.set(0, 0, 0); });
for (const i of [0, 1]) {
  const c = renderer.xr.getController(i);
  c.addEventListener('selectstart', () => skip());
  c.addEventListener('squeezestart', () => { needPlace = true; });
  scene.add(c);
}
addEventListener('keydown', (e) => {
  if (e.code === 'Space') { e.preventDefault(); skip(); }
  if (e.key === '+' || e.key === '=') sizeFactor *= 1.25;
  if (e.key === '-') sizeFactor /= 1.25;
  applySize();
});
addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight);
});

let info = null;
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
  if (!renderer.xr.isPresenting) controls.update();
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
class HttpError extends Error { constructor(status, text) { super(text); this.status = status; } }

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

async function fetchFrame(idx) {
  const t0 = performance.now();
  const r = await fetch(`/api/frame/${idx}`, { cache: 'no-store' });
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

// null means "settings changed or engine busy: reload info"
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

let lastHud = '';
function setHud(text) { lastHud = ''; hud.textContent = text; drawPanel(text); }   // waiting / error messages: page overlay and headset panel

(async function main() {
  let next = null;
  for (;;) {
    if (!info) {
      info = await getInfo();
      next = null;
      applySize();
    }
    if (!next) next = loadRandom();
    const f = await next;
    next = null;
    if (!f) { info = null; await sleep(500); continue; }
    const tShow = performance.now();
    showCloud(f);
    dbgLoad = `frame ${f.idx}: download ${(f.ms - f.decodeMs).toFixed(0)} ms, decode ${f.decodeMs.toFixed(0)} ms, build geometry ${(performance.now() - tShow).toFixed(0)} ms`;
    if (debug) console.log('[xr]', dbgLoad, `${f.n} points`);
    panel.visible = false;
    lastHud = (`${info.svo}   frame ${f.idx} (${(f.idx / info.fps).toFixed(1)} s)   ${f.n.toLocaleString()} points   `
         + `${f.kb.toFixed(0)} KB in ${f.ms.toFixed(0)} ms\ncalibration: ${info.calibration}   depth: ${info.depth_mode}\n`
         + `mouse: orbit   Space: next frame   +/-: point size`);
    hud.textContent = lastHud + debugText();
    next = loadRandom();                             // fetch the next one while this one is on screen
    const interval = parseFloat(params.get('interval')) || info.interval_s;
    await sleepOrSkip(interval * 1000);
  }
})();
