// Face-tracking maths for the website version: the same as facelet/filters.py, tracker.py and emotion.py,
// so the browser and Python versions behave identically. Pure functions, tested in tests/js/.

// MediaPipe's 52 expression names, in output order (same list as facelet/protocol.py).
export const BLENDSHAPE_NAMES = [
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

// MediaPipe's smile and brow scores rarely reach 1, so boost them (same as filters.py).
export const GAINS = {
  mouthSmileLeft: 1.5, mouthSmileRight: 1.5,
  browInnerUp: 1.5, browOuterUpLeft: 1.5, browOuterUpRight: 1.5,
  browDownLeft: 1.3, browDownRight: 1.3,
};

const DEG = 180 / Math.PI;

// Head matrix -> [yaw, pitch, roll] degrees. MediaPipe for the web gives the 16 numbers column by column;
// read that way, the angles match the Python version on the same photo (see tests/js).
export function matrixToAngles(m) {
  const r = (i, j) => m[j * 4 + i];
  const yaw = Math.atan2(r(0, 2), r(2, 2));
  const pitch = Math.asin(Math.max(-1, Math.min(1, -r(1, 2))));
  const roll = Math.atan2(r(1, 0), r(1, 1));
  return [yaw * DEG, pitch * DEG, roll * DEG];
}

// Exponential moving average: stops the avatar twitching from frame-to-frame noise.
export class Smoother {
  constructor(alpha = 0.5) { this.alpha = alpha; this.value = null; }

  update(values) {
    this.value = this.value === null
      ? [...values]
      : values.map((v, i) => this.alpha * v + (1 - this.alpha) * this.value[i]);
    return this.value;
  }
}

export function applyGains(values, gains = GAINS) {
  const out = [...values];
  for (const [name, g] of Object.entries(gains)) out[BLENDSHAPE_NAMES.indexOf(name)] *= g;
  return out.map((v) => Math.min(1, Math.max(0, v)));
}

// MediaPipe categories [{categoryName, score}] -> 52 scores in BLENDSHAPE_NAMES order.
export function blendshapesFromCategories(categories) {
  const scores = Object.fromEntries(categories.map((c) => [c.categoryName, c.score]));
  return BLENDSHAPE_NAMES.map((n) => scores[n] ?? 0);
}

// The Python version flips the camera image before tracking, so the avatar acts like a mirror.
// The browser tracks the raw video instead, so mirror the result: swap Left/Right, turn the other way.
const MIRROR_INDEX = BLENDSHAPE_NAMES.map((n) => {
  const other = n.endsWith('Left') ? n.replace(/Left$/, 'Right') : n.endsWith('Right') ? n.replace(/Right$/, 'Left') : n;
  return BLENDSHAPE_NAMES.indexOf(other);
});

export function mirrorFace({ blendshapes, yaw, pitch, roll }) {
  return { blendshapes: MIRROR_INDEX.map((j) => blendshapes[j]), yaw: -yaw, pitch, roll: -roll };
}

// Pixel box [x0, y0, x1, y1] around normalised landmarks, padded and clamped inside the image
// (same as facelet/emotion.py face_box), for the emotion CNN crop.
export function faceBox(landmarks, width, height, pad = 0.1) {
  const xs = landmarks.map((p) => p.x * width), ys = landmarks.map((p) => p.y * height);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const px = (maxX - minX) * pad, py = (maxY - minY) * pad;
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const x0 = Math.trunc(clamp(minX - px, 0, width - 1));
  const y0 = Math.trunc(clamp(minY - py, 0, height - 1));
  const x1 = Math.trunc(clamp(maxX + px, x0 + 1, width));
  const y1 = Math.trunc(clamp(maxY + py, y0 + 1, height));
  return [x0, y0, x1, y1];
}
