// Facelet avatar page: receives 61-byte face frames from Python and moves a 3D head.
// No video or image ever arrives here — only numbers.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';

// --- Same lists as facelet/protocol.py (order matters) ---
const BLENDSHAPE_NAMES = [
  '_neutral', 'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight',
  'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight', 'eyeBlinkLeft', 'eyeBlinkRight',
  'eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft',
  'eyeLookOutRight', 'eyeLookUpLeft', 'eyeLookUpRight', 'eyeSquintLeft', 'eyeSquintRight',
  'eyeWideLeft', 'eyeWideRight', 'jawForward', 'jawLeft', 'jawOpen', 'jawRight', 'mouthClose',
  'mouthDimpleLeft', 'mouthDimpleRight', 'mouthFrownLeft', 'mouthFrownRight', 'mouthFunnel',
  'mouthLeft', 'mouthLowerDownLeft', 'mouthLowerDownRight', 'mouthPressLeft', 'mouthPressRight',
  'mouthPucker', 'mouthRight', 'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower',
  'mouthShrugUpper', 'mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight',
  'mouthUpperUpLeft', 'mouthUpperUpRight', 'noseSneerLeft', 'noseSneerRight',
];
const EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral'];
const NO_EMOTION = 255;

// Sender view shows data/latency stats; ?role=viewer shows only the avatar (the "call" view).
const isViewer = new URLSearchParams(location.search).get('role') === 'viewer';
if (isViewer) document.body.classList.add('viewer');

// --- 3D scene: renderer, camera, light ---
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(innerWidth, innerHeight);
document.body.prepend(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1d1f24);
const camera = new THREE.PerspectiveCamera(30, innerWidth / innerHeight, 1, 20);
camera.position.set(0, 0, 6.5);  // far enough that the whole head fits
scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 3));

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

// --- Load the head. It is compressed (KTX2 textures + meshopt), so those decoders are needed. ---
let head = null;          // the whole model; we rotate it
const faceMeshes = [];    // meshes that have expression shapes (morph targets)
const morphIndex = [];    // for each BLENDSHAPE_NAMES entry: list of [mesh, index] to set

// The head model names left/right shapes "eyeBlink_L"; MediaPipe says "eyeBlinkLeft".
function modelName(dict, name) {
  if (name in dict) return name;
  const alt = name.replace(/Left$/, '_L').replace(/Right$/, '_R');
  return alt in dict ? alt : null;
}

const ktx2 = new KTX2Loader().setTranscoderPath('vendor/addons/libs/basis/').detectSupport(renderer);
new GLTFLoader().setKTX2Loader(ktx2).setMeshoptDecoder(MeshoptDecoder).load('models/face.glb', (gltf) => {
  head = gltf.scene;
  scene.add(head);
  head.traverse((o) => { if (o.morphTargetDictionary) faceMeshes.push(o); });

  const unmatched = [];
  BLENDSHAPE_NAMES.forEach((name, i) => {
    morphIndex[i] = [];
    for (const mesh of faceMeshes) {
      const n = modelName(mesh.morphTargetDictionary, name);
      if (n !== null) morphIndex[i].push([mesh, mesh.morphTargetDictionary[n]]);
    }
    if (morphIndex[i].length === 0) unmatched.push(name);
  });
  console.warn('Expressions with no matching shape on this model:', unmatched);
});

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

// --- Apply a frame to the head ---
const DEG = Math.PI / 180;
function applyFrame(f) {
  if (!head) return;  // model still loading
  f.blendshapes.forEach((value, i) => {
    for (const [mesh, idx] of morphIndex[i]) mesh.morphTargetInfluences[idx] = value;
  });
  // Signs chosen so the head turns like a mirror of the user (the webcam image is mirrored too).
  head.rotation.set(-f.pitch * DEG, f.yaw * DEG, -f.roll * DEG);
  document.getElementById('emotion').textContent = f.emotion === NO_EMOTION ? '' : EMOTIONS[f.emotion];
}

// --- Stats: bytes received in the last second, and latency from camera grab to frame drawn
//     (clocks only agree when sender and page are on the same laptop) ---
let bytesThisSecond = 0, lastLatency = 0, drawnFrameTime = null;
setInterval(() => {
  document.getElementById('stats').textContent =
    `Data: ${(bytesThisSecond / 1024).toFixed(2)} KB/s   Latency (camera to screen): ${lastLatency} ms`;
  bytesThisSecond = 0;
}, 1000);

// --- WebSocket: connect to the Python sender on the same host; retry if it drops ---
function connect() {
  const status = document.getElementById('status');
  const ws = new WebSocket(`ws://${location.hostname}:8765`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => { status.textContent = ''; };
  ws.onmessage = (e) => {
    bytesThisSecond += e.data.byteLength;
    const f = unpack(e.data);
    applyFrame(f);
    drawnFrameTime = f.tMs;  // latency is measured once this frame is actually rendered
  };
  ws.onclose = () => { status.textContent = 'Disconnected — retrying'; setTimeout(connect, 2000); };
}
connect();

// --- Draw continuously ---
renderer.setAnimationLoop(() => {
  renderer.render(scene, camera);
  if (drawnFrameTime !== null) {
    lastLatency = ((Date.now() % 2 ** 32) - drawnFrameTime + 2 ** 32) % 2 ** 32;
    drawnFrameTime = null;
  }
});
