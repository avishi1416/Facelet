// Run: node --test tests/js/tracking.test.mjs   (same cases as tests/test_filters.py, test_tracker.py, test_emotion.py)
import assert from 'node:assert/strict';
import test from 'node:test';

import {
  BLENDSHAPE_NAMES, Smoother, applyGains, blendshapesFromCategories, faceBox, matrixToAngles, mirrorFace,
} from '../../web/tracking.js';

const close = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);
// MediaPipe for the web gives the 4x4 head matrix column by column (checked against the Python
// version on the same photo: reading it row by row turned the head the wrong way).
const rowMajor = (rows) => rows[0].map((_, c) => rows.map((row) => row[c])).flat();  // rows -> column-major data

test('names: 52 in MediaPipe order', () => {
  assert.equal(BLENDSHAPE_NAMES.length, 52);
  assert.equal(BLENDSHAPE_NAMES[25], 'jawOpen');
});

test('identity matrix gives zero angles', () => {
  const [yaw, pitch, roll] = matrixToAngles(rowMajor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]));
  close(yaw, 0); close(pitch, 0); close(roll, 0);
});

test('yaw 30 degrees', () => {
  const a = (30 * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
  const [yaw, pitch, roll] = matrixToAngles(rowMajor([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]]));
  close(yaw, 30); close(pitch, 0); close(roll, 0);
});

test('smoother: first value passes, then averages', () => {
  const s = new Smoother(0.5);
  assert.deepEqual(s.update([1]), [1]);
  assert.deepEqual(s.update([0]), [0.5]);
});

test('gains multiply by name and clamp to 1', () => {
  const out = applyGains(new Array(52).fill(0.8), { jawOpen: 2 });
  assert.equal(out[25], 1);
  assert.equal(out[0], 0.8);
});

test('categories are ordered by name', () => {
  const cats = [...BLENDSHAPE_NAMES].reverse().map((n) => ({ categoryName: n, score: n === 'jawOpen' ? 0.9 : 0.1 }));
  const b = blendshapesFromCategories(cats);
  close(b[25], 0.9);
  close(b[0], 0.1);
});

test('mirror swaps left/right and turns the head the other way', () => {
  const b = new Array(52).fill(0);
  b[BLENDSHAPE_NAMES.indexOf('eyeBlinkLeft')] = 1;
  b[BLENDSHAPE_NAMES.indexOf('mouthLeft')] = 0.5;
  const m = mirrorFace({ blendshapes: b, yaw: 20, pitch: 10, roll: -5 });
  assert.equal(m.blendshapes[BLENDSHAPE_NAMES.indexOf('eyeBlinkRight')], 1);
  assert.equal(m.blendshapes[BLENDSHAPE_NAMES.indexOf('eyeBlinkLeft')], 0);
  assert.equal(m.blendshapes[BLENDSHAPE_NAMES.indexOf('mouthRight')], 0.5);
  assert.deepEqual([m.yaw, m.pitch, m.roll], [-20, 10, 5]);
});

test('face box clamped when the face is partly off the top-left', () => {
  const [x0, y0, x1, y1] = faceBox([{ x: -0.1, y: -0.1 }, { x: 0.2, y: 0.3 }], 640, 480);
  assert.ok(x0 === 0 && y0 === 0 && x1 > x0 && y1 > y0 && x1 <= 640 && y1 <= 480);
});

test('face box valid even when the face is fully outside', () => {
  const [x0, y0, x1, y1] = faceBox([{ x: 1.2, y: 1.2 }, { x: 1.3, y: 1.3 }], 640, 480);
  assert.ok(x0 >= 0 && x0 < x1 && x1 <= 640 && y0 >= 0 && y0 < y1 && y1 <= 480);
});
