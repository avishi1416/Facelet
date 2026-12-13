// Facelet avatar page: receives 61-byte face frames from Python and moves a 3D avatar.
// No video or image of the user arrives over the network — only numbers.
// (The camera picture on the left comes from /camera.mjpg, which Python serves to this laptop only.)
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';

// Shared with the browser tracker; same order as facelet/protocol.py.
import {
  BLENDSHAPE_NAMES, Smoother, applyGains, blendshapesFromCategories, faceBox, matrixToAngles, mirrorFace,
} from 'facelet-tracking';

const EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral'];
const NO_EMOTION = 255;
const idx = (name) => BLENDSHAPE_NAMES.indexOf(name);

// --- Avatars and skin tones the user can pick ---
const AVATARS = {
  // restyle: material-name pattern -> new colour, or null to hide it (the uniform's bow/tie).
  girl: { file: 'models/vrm/girl.vrm', vrm: true, restyle: { HAIR: '#7a5236', Tops: '#d2b48c', EyeIris: '#7a4a2a', Accessory: null } },
  boy: { file: 'models/vrm/boy.vrm', vrm: true, restyle: { HAIR: '#4a423c', Tops: '#26262a', EyeIris: '#5a3a24', Accessory: null } },
  head: { file: 'models/face.glb', vrm: false },
};
// Skin colour is the model's own skin texture multiplied by this colour ("original" = unchanged).
const SKIN_TONES = { original: '#ffffff', light: '#f1d2bd', wheat: '#dcae8c', medium: '#bf8a64', brown: '#9a6545', deep: '#6e4430' };

// Where face data comes from:
//   website (default)   - this browser tracks the camera itself; nothing is sent anywhere
//   ?source=python      - the Python server (run.bat) tracks and sends frames; camera picture from /camera.mjpg
//   ?role=viewer        - avatar only, frames from another laptop's Python server (the "call" view)
const params = new URLSearchParams(location.search);
const isViewer = params.get('role') === 'viewer';
const mode = isViewer ? 'viewer' : params.get('source') === 'python' ? 'python' : 'website';
if (isViewer) document.body.classList.add('viewer');
if (mode === 'python') {
  const cam = document.getElementById('cam');
  cam.src = '/camera.mjpg';
  cam.hidden = false;
}

// --- 3D scene: renderer sized to the avatar pane, camera, lights ---
const pane = document.getElementById('avatar-pane');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
pane.prepend(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1d1f24);
const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 20);
scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 2));
const sun = new THREE.DirectionalLight(0xffffff, 2);
sun.position.set(1, 1, 2);
scene.add(sun);

function resize() {
  const w = pane.clientWidth, h = pane.clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(pane);

// --- Loader: handles the compressed realistic head (KTX2 + meshopt) and VRM avatars ---
const ktx2 = new KTX2Loader().setTranscoderPath('vendor/addons/libs/basis/').detectSupport(renderer);
const loader = new GLTFLoader().setKTX2Loader(ktx2).setMeshoptDecoder(MeshoptDecoder);
loader.register((parser) => new VRMLoaderPlugin(parser));

let current = null;  // { kind, root, vrm?, morphIndex?, flip? }
let skinTone = localStorage.getItem('facelet-skin') || 'original';

// The realistic head names left/right shapes "eyeBlink_L"; MediaPipe says "eyeBlinkLeft".
function modelName(dict, name) {
  if (name in dict) return name;
  const alt = name.replace(/Left$/, '_L').replace(/Right$/, '_R');
  return alt in dict ? alt : null;
}

function loadAvatar(kind) {
  const status = document.getElementById('status');
  status.textContent = 'Loading avatar…';
  loader.load(AVATARS[kind].file, (gltf) => {
    if (current) {  // remove the previous avatar and free its GPU memory
      scene.remove(current.root);
      VRMUtils.deepDispose(current.root);
    }
    current = AVATARS[kind].vrm ? setupVrm(gltf) : setupHead(gltf);
    current.kind = kind;
    restyle(current.root, AVATARS[kind].restyle || {});
    applySkinTone();
    status.textContent = '';
    console.log(`Avatar loaded: ${kind}`);
  }, undefined, (err) => { status.textContent = 'Could not load avatar'; console.error('Avatar load failed:', kind, err); });
}

// VRoid avatar (girl/boy): face camera, drop arms from T-pose, frame head and shoulders.
// VRoid face shapes we drive directly ("Fcl_" names). Using shapes instead of VRoid's preset
// expressions keeps a closed-mouth smile closed (the "happy" preset always opens the mouth).
const VROID_SHAPES = ['EYE_Close_L', 'EYE_Close_R', 'EYE_Surprised', 'MTH_A', 'MTH_Fun', 'MTH_U', 'MTH_O',
  'MTH_E', 'MTH_Sorrow', 'BRW_Surprised', 'BRW_Angry', 'BRW_Sorrow'];

// Find the face mesh(es) and the index of each shape. VRoid stores shape names per primitive,
// which three.js doesn't read, so look them up in the file's JSON.
function findVroidFace(gltf) {
  const meshes = gltf.parser.json.meshes;
  const faceIndex = meshes.findIndex((m) => (m.primitives[0].extras?.targetNames || []).some((n) => n.endsWith('Fcl_MTH_A')));
  if (faceIndex < 0) return null;
  const names = meshes[faceIndex].primitives[0].extras.targetNames;
  const shapes = Object.fromEntries(VROID_SHAPES.map((k) => [k, names.findIndex((n) => n.endsWith(`Fcl_${k}`))]));
  const objects = [];
  gltf.scene.traverse((o) => {
    if (o.morphTargetInfluences && gltf.parser.associations.get(o)?.meshes === faceIndex) objects.push(o);
  });
  return { objects, shapes };
}

function setupVrm(gltf) {
  const vrm = gltf.userData.vrm;
  const face = findVroidFace(gltf);  // before the clean-up below changes the scene
  VRMUtils.removeUnnecessaryVertices(gltf.scene);
  VRMUtils.combineSkeletons(gltf.scene);
  VRMUtils.rotateVRM0(vrm);  // older VRM 0.x models face away from the camera by default
  scene.add(vrm.scene);
  // VRM 0.x bones have their x and z axes flipped compared to VRM 1.0.
  const flip = vrm.meta.metaVersion === '0' ? -1 : 1;
  const bone = (name) => vrm.humanoid.getNormalizedBoneNode(name);
  bone('leftUpperArm').rotation.z = -1.2 * flip;   // arms down by the sides
  bone('rightUpperArm').rotation.z = 1.2 * flip;
  // Head-and-shoulders framing, like a profile picture: from just below the shoulders to above the hair.
  const headY = bone('head').getWorldPosition(new THREE.Vector3()).y;
  camera.position.set(0, headY + 0.02, 0.95);
  camera.lookAt(0, headY + 0.02, 0);
  return { root: vrm.scene, vrm, flip, face, lastFrame: null };
}

// Set VRoid face shapes from MediaPipe's 52 scores. Runs after vrm.update(), which resets shapes.
function applyVroidFace(face, b) {
  const set = (key, v) => {
    const i = face.shapes[key];
    if (i < 0) return;
    for (const o of face.objects) o.morphTargetInfluences[i] = Math.min(1, Math.max(0, v));
  };
  const smile = avg(b, 'mouthSmileLeft', 'mouthSmileRight');
  const browUp = avg(b, 'browOuterUpLeft', 'browOuterUpRight');
  set('EYE_Close_L', b[idx('eyeBlinkLeft')]);
  set('EYE_Close_R', b[idx('eyeBlinkRight')]);
  set('EYE_Surprised', avg(b, 'eyeWideLeft', 'eyeWideRight'));
  set('MTH_A', b[idx('jawOpen')]);                        // mouth opens only when the jaw opens
  set('MTH_Fun', smile);                                  // closed-mouth smile
  set('MTH_U', b[idx('mouthPucker')]);
  set('MTH_O', b[idx('mouthFunnel')]);
  set('MTH_E', avg(b, 'mouthStretchLeft', 'mouthStretchRight'));
  set('MTH_Sorrow', avg(b, 'mouthFrownLeft', 'mouthFrownRight'));
  set('BRW_Surprised', browUp);
  set('BRW_Angry', avg(b, 'browDownLeft', 'browDownRight'));
  set('BRW_Sorrow', b[idx('browInnerUp')] - browUp);      // inner brows up, outer not = worried
}

// Realistic head: 52 shapes, matched by name.
function setupHead(gltf) {
  const root = gltf.scene;
  scene.add(root);
  const meshes = [];
  root.traverse((o) => { if (o.morphTargetDictionary) meshes.push(o); });
  const morphIndex = BLENDSHAPE_NAMES.map((name) => meshes
    .map((m) => [m, modelName(m.morphTargetDictionary, name)])
    .filter(([, n]) => n !== null)
    .map(([m, n]) => [m, m.morphTargetDictionary[n]]));
  camera.position.set(0, 0, 6.5);
  camera.lookAt(0, 0, 0);
  return { root, morphIndex };
}

// Repaint a texture in a new colour while keeping its light and shadow (hair strands, fabric folds):
// each pixel's brightness, normalised so the texture's average brightness becomes ~0.8, times the colour.
function recolorTexture(tex, hex) {
  const img = tex.image;
  const canvas = document.createElement('canvas');
  canvas.width = img.width; canvas.height = img.height;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(img, 0, 0);
  const data = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const px = data.data;
  let sum = 0, count = 0;
  for (let i = 0; i < px.length; i += 4) {
    if (px[i + 3] < 16) continue;  // ignore transparent pixels
    sum += 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
    count++;
  }
  const gain = count ? 0.8 * 255 / Math.max(sum / count, 1) : 1;
  const c = new THREE.Color(hex);
  for (let i = 0; i < px.length; i += 4) {
    const l = Math.min(1, (0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2]) * gain / 255);
    px[i] = 255 * c.r * l; px[i + 1] = 255 * c.g * l; px[i + 2] = 255 * c.b * l;
  }
  ctx.putImageData(data, 0, 0);
  const out = new THREE.CanvasTexture(canvas);
  for (const k of ['flipY', 'colorSpace', 'wrapS', 'wrapT', 'magFilter', 'minFilter', 'channel']) out[k] = tex[k];
  out.offset.copy(tex.offset); out.repeat.copy(tex.repeat);
  return out;
}

function restyle(root, rules) {
  root.traverse((o) => {
    if (!o.isMesh) return;
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
      const rule = Object.keys(rules).find((pattern) => m.name.includes(pattern));
      if (!rule) continue;
      if (rules[rule] === null) { m.visible = false; continue; }
      // Base colour, shadow colour and the shiny "matcap" highlight all get the new colour.
      for (const key of ['map', 'shadeMultiplyTexture', 'matcapTexture']) {
        if (m[key]?.image) m[key] = recolorTexture(m[key], rules[rule]);
      }
      if (m.emissive) m.emissive.set(0x000000);  // VRoid hair glows in its old colour; switch that off
      if (m.color) m.color.set(0xffffff);
      if (m.shadeColorFactor) m.shadeColorFactor.set(0xb0b0b0);  // gentle shadow tone
      m.needsUpdate = true;
    }
  });
}

// Tint skin materials. VRoid names them "..._SKIN"; on the realistic head the face is all skin.
function applySkinTone() {
  if (!current) return;
  const color = new THREE.Color(SKIN_TONES[skinTone]);
  current.root.traverse((o) => {
    if (!o.isMesh) return;
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
      const isSkin = current.vrm ? /SKIN/.test(m.name) : o.morphTargetDictionary !== undefined;
      if (!isSkin || !m.color) continue;
      if (!m.userData.baseColor) m.userData.baseColor = m.color.clone();
      m.color.copy(m.userData.baseColor).multiply(color);
      if (m.shadeColorFactor) {  // VRoid toon shading also has a shadow colour
        if (!m.userData.baseShade) m.userData.baseShade = m.shadeColorFactor.clone();
        m.shadeColorFactor.copy(m.userData.baseShade).multiply(color);
      }
    }
  });
}

// --- Controls: avatar choice and skin tone, remembered between visits ---
const select = document.getElementById('avatar-select');
// ?avatar=girl|boy|head in the address picks the avatar (handy for the call viewer); otherwise last choice.
const fromUrl = new URLSearchParams(location.search).get('avatar');
select.value = (fromUrl in AVATARS && fromUrl) || localStorage.getItem('facelet-avatar') || 'girl';
select.onchange = () => { localStorage.setItem('facelet-avatar', select.value); loadAvatar(select.value); };
const tones = document.getElementById('tones');
for (const [name, hex] of Object.entries(SKIN_TONES)) {
  const b = document.createElement('button');
  b.className = 'tone';
  b.title = `Skin: ${name}`;
  b.setAttribute('aria-label', `Skin tone ${name}`);
  b.style.background = name === 'original' ? 'conic-gradient(#f6d7c3 0 50%, #ddd 0)' : hex;
  b.setAttribute('aria-pressed', String(name === skinTone));
  b.onclick = () => {
    skinTone = name;
    localStorage.setItem('facelet-skin', name);
    tones.querySelectorAll('.tone').forEach((t) => t.setAttribute('aria-pressed', String(t === b)));
    applySkinTone();
  };
  tones.append(b);
}
loadAvatar(select.value);

// --- Decode one frame. Must match struct format "<B52B3bBI" in protocol.py. ---
function unpack(buffer) {
  const v = new DataView(buffer);
  const blendshapes = [];
  for (let i = 0; i < 52; i++) blendshapes.push(v.getUint8(1 + i) / 255);  // bytes 1-52
  return {
    blendshapes,
    yaw: v.getInt8(53), pitch: v.getInt8(54), roll: v.getInt8(55),  // whole degrees
    emotion: v.getUint8(56),
    tMs: v.getUint32(57, true),  // little-endian sender time, for latency
  };
}

// --- Apply a frame to whichever avatar is showing ---
const DEG = Math.PI / 180;
const avg = (b, a, c) => (b[idx(a)] + b[idx(c)]) / 2;

function applyFrame(f) {
  if (!current) return;  // avatar still loading
  const b = f.blendshapes;
  if (current.vrm) {
    current.lastFrame = b;  // face shapes are applied in the draw loop, after vrm.update()
    // Head turn shared between neck (40%) and head (60%); signs make it move like a mirror.
    const s = current.flip;
    const bone = (n) => current.vrm.humanoid.getNormalizedBoneNode(n);
    for (const [name, share] of [['neck', 0.4], ['head', 0.6]]) {
      bone(name).rotation.set(-f.pitch * DEG * share * s, f.yaw * DEG * share, -f.roll * DEG * share * s);
    }
  } else {
    f.blendshapes.forEach((value, i) => {
      for (const [mesh, k] of current.morphIndex[i]) mesh.morphTargetInfluences[k] = value;
    });
    current.root.rotation.set(-f.pitch * DEG, f.yaw * DEG, -f.roll * DEG);
  }
  document.getElementById('emotion').textContent = f.emotion === NO_EMOTION ? '' : EMOTIONS[f.emotion];
}

// --- Stats: bytes received in the last second, and latency from camera grab to frame drawn
//     (clocks only agree when sender and page are on the same laptop) ---
let bytesThisSecond = 0, lastLatency = 0, drawnFrameTime = null;
setInterval(() => {
  document.getElementById('stats').textContent =
    `${mode === 'website' ? 'Data a call would send' : 'Data'}: ${(bytesThisSecond / 1024).toFixed(2)} KB/s   ` +
    `Latency (camera to screen): ${lastLatency} ms`;
  bytesThisSecond = 0;
}, 1000);

// --- WebSocket: connect to the Python sender on the same host; retry if it drops ---
function connect() {
  const status = document.getElementById('status');
  const wsPort = new URLSearchParams(location.search).get('ws') || 8765;  // ?ws= only for testing
  const ws = new WebSocket(`ws://${location.hostname}:${wsPort}`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => { if (status.textContent.startsWith('Disconnected')) status.textContent = ''; };
  ws.onmessage = (e) => {
    bytesThisSecond += e.data.byteLength;
    const f = unpack(e.data);
    applyFrame(f);
    drawnFrameTime = f.tMs;  // latency is measured once this frame is actually rendered
  };
  ws.onclose = () => { status.textContent = 'Disconnected — retrying'; setTimeout(connect, 2000); };
}
if (mode === 'website') setupWebsiteCamera();
else connect();

// --- Website mode: track the face in this browser with MediaPipe (same models as the Python version) ---
const FRAME_BYTES = 61;  // what one frame would cost in a call (see facelet/protocol.py)

function setupWebsiteCamera() {
  const start = document.getElementById('start');
  const note = document.getElementById('cam-note');
  const status = document.getElementById('status');
  status.textContent = '';
  // Start straight away (the browser asks for permission); the button is only for retrying.
  const begin = async () => {
    start.hidden = true;
    note.textContent = 'Starting camera…';
    let video;
    try {
      video = document.getElementById('video');
      video.srcObject?.getTracks().forEach((t) => t.stop());  // a retry must not leave the old camera stream open
      video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' } });
      await video.play();
      video.hidden = false;
    } catch (err) {
      start.hidden = false;
      note.textContent = 'Camera blocked or busy. Allow camera access for this site (and close other apps using it), then try again.';
      console.error(err);
      return;
    }
    note.textContent = 'Loading face tracker…';
    let landmarker;
    try {
      landmarker = await createLandmarker();
    } catch (err) {
      start.hidden = false;
      note.textContent = 'Could not load the face tracker. Check your internet and try again.';
      console.error(err);
      return;
    }
    // Emotion is optional: if its model fails to load, the avatar still works without the label.
    const emotion = await loadBrowserEmotionModel().catch((err) => (console.error(err), null));
    note.textContent = '';
    trackLoop(video, landmarker, emotion);
  };
  start.onclick = begin;
  begin();
}

async function createLandmarker() {
  const { FilesetResolver, FaceLandmarker } = await import('./vendor/mediapipe/vision_bundle.mjs');
  const files = await FilesetResolver.forVisionTasks(new URL('vendor/mediapipe/wasm', location.href).href);
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: new URL('models/face_landmarker.task', location.href).href, delegate },
    runningMode: 'VIDEO', numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
  });
  try {
    return await FaceLandmarker.createFromOptions(files, options('GPU'));  // faster where available
  } catch {
    return FaceLandmarker.createFromOptions(files, options('CPU'));
  }
}

function trackLoop(video, landmarker, emotion) {
  const blendSmoother = new Smoother(), angleSmoother = new Smoother();
  let lastVideoTime = -1, faceCount = 0, emotionId = NO_EMOTION, lastTs = 0;
  const step = () => {
    requestAnimationFrame(step);  // first, so one failed frame (e.g. GPU reset after sleep) can't stop tracking
    if (video.currentTime !== lastVideoTime) {  // only new camera frames
      lastVideoTime = video.currentTime;
      const capturedMs = Date.now();
      const ts = Math.max(performance.now(), lastTs + 1);  // MediaPipe needs increasing timestamps
      lastTs = ts;
      const result = landmarker.detectForVideo(video, ts);
      if (result.faceLandmarks.length) {
        const [yaw, pitch, roll] = matrixToAngles(result.facialTransformationMatrixes[0].data);
        const face = mirrorFace({ blendshapes: blendshapesFromCategories(result.faceBlendshapes[0].categories), yaw, pitch, roll });
        const [sYaw, sPitch, sRoll] = angleSmoother.update([face.yaw, face.pitch, face.roll]);
        if (emotion && faceCount % 5 === 0) emotionId = emotion(video, result.faceLandmarks[0]);  // emotions change slowly
        faceCount++;
        applyFrame({
          blendshapes: applyGains(blendSmoother.update(face.blendshapes)),
          yaw: sYaw, pitch: sPitch, roll: sRoll, emotion: emotionId, tMs: capturedMs % 2 ** 32,
        });
        drawnFrameTime = capturedMs % 2 ** 32;
        bytesThisSecond += FRAME_BYTES;
        if (faceCount === 1) console.log(`Face tracked: yaw ${sYaw.toFixed(0)} pitch ${sPitch.toFixed(0)} roll ${sRoll.toFixed(0)}`);
      } else {
        emotionId = NO_EMOTION;  // no face: the avatar holds its last pose
      }
    }
  };
  step();
}

// Emotion CNN in the browser (onnxruntime-web). Only if models/emotion_cnn.onnx has been trained and added.
async function loadBrowserEmotionModel() {
  const url = 'models/emotion_cnn.onnx';
  const found = await fetch(url, { method: 'HEAD' }).then((r) => r.ok).catch(() => false);
  if (!found) return null;
  const ort = await import('./vendor/ort/ort.wasm.min.mjs');
  ort.env.wasm.wasmPaths = new URL('vendor/ort/', location.href).href;
  ort.env.wasm.numThreads = 1;  // works without special server headers
  const session = await ort.InferenceSession.create(url);
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 48;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const input = new Float32Array(48 * 48);
  let busy = false, last = NO_EMOTION;
  // Same preprocessing as facelet/emotion.py: face box, grayscale, 48x48, /255.
  return (video, landmarks) => {
    if (!busy) {
      busy = true;
      const [x0, y0, x1, y1] = faceBox(landmarks, video.videoWidth, video.videoHeight);
      ctx.drawImage(video, x0, y0, x1 - x0, y1 - y0, 0, 0, 48, 48);
      const px = ctx.getImageData(0, 0, 48, 48).data;
      for (let i = 0; i < input.length; i++) input[i] = (0.299 * px[i * 4] + 0.587 * px[i * 4 + 1] + 0.114 * px[i * 4 + 2]) / 255;
      const feeds = { [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 48, 48, 1]) };
      session.run(feeds).then((out) => {
        const probs = out[session.outputNames[0]].data;
        last = probs.indexOf(Math.max(...probs));
      }).finally(() => { busy = false; });
    }
    return last;  // the previous result while the model is busy (it runs asynchronously)
  };
}

// --- Draw continuously; vrm.update applies expressions and moves hair/clothes physics ---
const clock = new THREE.Clock();
renderer.setAnimationLoop(() => {
  const dt = clock.getDelta();
  if (current?.vrm) {
    current.vrm.update(dt);  // hair/clothes physics; also resets face shapes
    if (current.face && current.lastFrame) applyVroidFace(current.face, current.lastFrame);
  }
  renderer.render(scene, camera);
  if (drawnFrameTime !== null) {
    lastLatency = ((Date.now() % 2 ** 32) - drawnFrameTime + 2 ** 32) % 2 ** 32;
    drawnFrameTime = null;
  }
});
