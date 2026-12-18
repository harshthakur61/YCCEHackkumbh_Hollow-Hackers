import {
  FaceLandmarker,
  FilesetResolver,
  HandLandmarker,
  Matrix,
  NormalizedLandmark,
  PoseLandmarker,
} from '@mediapipe/tasks-vision';

export const FEATURE_DIM_WITH_FACE = 152;
export const FEATURE_DIM_NO_FACE = 144;
export const FEATURE_DIM = FEATURE_DIM_WITH_FACE;
export const NMM_DIM = 20;
export const NMM_MAX_YAW_DEG = 35;
export const NMM_MAX_PITCH_DEG = 30;

export function getFeatureDim(includeFace: boolean): number {
  return includeFace ? FEATURE_DIM_WITH_FACE : FEATURE_DIM_NO_FACE;
}

export const FACE_BLENDSHAPE_KEYS = [
  'browInnerUp',
  'browOuterUpLeft',
  'browOuterUpRight',
  'jawOpen',
  'mouthSmileLeft',
  'mouthSmileRight',
] as const;

export const NMM_BLENDSHAPE_KEYS = [
  'browInnerUp',
  'browOuterUpLeft',
  'browOuterUpRight',
  'browDownLeft',
  'browDownRight',
  'eyeWideLeft',
  'eyeWideRight',
  'eyeSquintLeft',
  'eyeSquintRight',
  'jawOpen',
  'mouthFrownLeft',
  'mouthFrownRight',
  'mouthSmileLeft',
  'mouthSmileRight',
  'mouthPucker',
  'cheekPuff',
] as const;

export const UPPER_POSE_INDICES = [11, 12, 13, 14, 15, 16] as const;

const WASM_ROOT =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm';
const HAND_MODEL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const POSE_MODEL_LITE =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const FACE_MODEL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

export interface HolisticFrameResult {
  hands: NormalizedLandmark[][];
  pose: NormalizedLandmark[];
  faceLandmarks: NormalizedLandmark[];
  faceBlendshapes: Map<string, number>;
  features: number[];
  nmmFeatures: number[];
}

export class MediaPipeExtractor {
  private handLandmarker: HandLandmarker | null = null;
  private poseLandmarker: PoseLandmarker | null = null;
  private faceLandmarker: FaceLandmarker | null = null;
  private initPromise: Promise<void> | null = null;
  private includeFace = true;

  async init(options?: { includeFace?: boolean }): Promise<void> {
    const wantFace = options?.includeFace ?? true;
    if (this.initPromise && this.includeFace === wantFace) {
      return this.initPromise;
    }
    this.includeFace = wantFace;
    this.initPromise = this._loadModels(wantFace);
    return this.initPromise;
  }

  private async _loadModels(includeFace: boolean): Promise<void> {
    const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);

    const handPromise = HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: HAND_MODEL, delegate: 'GPU' },
      runningMode: 'VIDEO',
      numHands: 2,
      minHandDetectionConfidence: 0.45,
      minHandPresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
    });

    const posePromise = PoseLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: POSE_MODEL_LITE, delegate: 'GPU' },
      runningMode: 'VIDEO',
      numPoses: 1,
      minPoseDetectionConfidence: 0.45,
      minPosePresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
    });

    const facePromise = includeFace
      ? FaceLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: FACE_MODEL, delegate: 'GPU' },
          runningMode: 'VIDEO',
          numFaces: 1,
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true,
          minFaceDetectionConfidence: 0.45,
          minFacePresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        })
      : Promise.resolve(null);

    const [hand, pose, face] = await Promise.all([handPromise, posePromise, facePromise]);
    this.handLandmarker = hand;
    this.poseLandmarker = pose;
    this.faceLandmarker = face;
  }

  extract(
    source: HTMLVideoElement | ImageBitmap,
    timestampMs: number
  ): HolisticFrameResult | null {
    if (!this.handLandmarker || !this.poseLandmarker) {
      return null;
    }
    if ('readyState' in source && source.readyState < 2) {
      return null;
    }

    const handRes = this.handLandmarker.detectForVideo(source, timestampMs);
    const poseRes = this.poseLandmarker.detectForVideo(source, timestampMs);
    const faceRes = this.faceLandmarker
      ? this.faceLandmarker.detectForVideo(source, timestampMs)
      : null;

    const hands = handRes.landmarks ?? [];
    const pose = poseRes.landmarks?.[0] ?? [];
    const faceLandmarks = faceRes?.faceLandmarks?.[0] ?? [];
    const faceMatrix = faceRes?.facialTransformationMatrixes?.[0];

    const blendMap = new Map<string, number>();
    const categories = faceRes?.faceBlendshapes?.[0]?.categories ?? [];
    for (const cat of categories) {
      blendMap.set(cat.categoryName, cat.score);
    }

    const features = buildNormalizedFeatureVector(
      hands,
      pose,
      faceLandmarks,
      blendMap,
      this.includeFace
    );
    const nmmFeatures = this.includeFace
      ? buildNmmFeatureVector(faceLandmarks, blendMap, faceMatrix)
      : [];
    return { hands, pose, faceLandmarks, faceBlendshapes: blendMap, features, nmmFeatures };
  }

  close(): void {
    this.handLandmarker?.close();
    this.poseLandmarker?.close();
    this.faceLandmarker?.close();
    this.handLandmarker = null;
    this.poseLandmarker = null;
    this.faceLandmarker = null;
    this.initPromise = null;
  }
}

/**
 * Extract (yawDeg, pitchDeg, rollDeg) from MediaPipe 4x4 transformation matrix.
 * Handles column-major MatrixData (default proto packing) vs row-major transparently.
 */
export function extractHeadPoseEuler(matrix?: Matrix): {
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
} {
  if (!matrix || !matrix.data || matrix.data.length < 16) {
    return { yawDeg: 0, pitchDeg: 0, rollDeg: 0 };
  }
  const d = matrix.data;
  // Detect column-major (d[3]=0, d[7]=0, d[11]=0 and translation in d[12..14])
  const isRowMajor =
    Math.abs(d[12]) < 1e-3 &&
    Math.abs(d[13]) < 1e-3 &&
    Math.abs(d[14]) < 1e-3 &&
    (Math.abs(d[3]) > 1e-3 || Math.abs(d[7]) > 1e-3 || Math.abs(d[11]) > 1e-3);
  const at = (r: number, c: number) => (isRowMajor ? d[r * 4 + c] : d[c * 4 + r]);

  const r00 = at(0, 0);
  const r10 = at(1, 0);
  const r11 = at(1, 1);
  const r12 = at(1, 2);
  const r20 = at(2, 0);
  const r21 = at(2, 1);
  const r22 = at(2, 2);

  const sy = Math.hypot(r00, r10);
  const singular = sy < 1e-6;
  const pitchRad = singular ? Math.atan2(-r12, r11) : Math.atan2(r21, r22);
  const yawRad = Math.atan2(-r20, sy);
  const rollRad = singular ? 0 : Math.atan2(r10, r00);

  const radToDeg = 180 / Math.PI;
  return {
    yawDeg: Number.isFinite(yawRad) ? yawRad * radToDeg : 0,
    pitchDeg: Number.isFinite(pitchRad) ? pitchRad * radToDeg : 0,
    rollDeg: Number.isFinite(rollRad) ? rollRad * radToDeg : 0,
  };
}

/**
 * Separate 20-dim NMM vector: 16 blendshapes + 3 Euler head angles + 1 face_present gate.
 */
export function buildNmmFeatureVector(
  faceLandmarks: NormalizedLandmark[],
  blendshapes: Map<string, number>,
  matrix?: Matrix
): number[] {
  const out = new Array<number>(NMM_DIM).fill(0);
  let offset = 0;
  for (const key of NMM_BLENDSHAPE_KEYS) {
    out[offset++] = blendshapes.get(key) ?? 0;
  }

  const { yawDeg, pitchDeg, rollDeg } = extractHeadPoseEuler(matrix);
  out[offset++] = yawDeg;
  out[offset++] = pitchDeg;
  out[offset++] = rollDeg;

  const hasFace = faceLandmarks.length > 0 && blendshapes.size > 0;
  const withinLimits =
    Math.abs(yawDeg) <= NMM_MAX_YAW_DEG && Math.abs(pitchDeg) <= NMM_MAX_PITCH_DEG;
  out[offset++] = hasFace && withinLimits ? 1.0 : 0.0;

  return out.map((v) => (Number.isFinite(v) ? v : 0));
}

/**
 * Normalize hands (21x2x3 = 126), upper-body pose (6x3 = 18), and optionally
 * facial non-manual markers (8) relative to shoulder center and torso scale.
 */
export function buildNormalizedFeatureVector(
  hands: NormalizedLandmark[][],
  pose: NormalizedLandmark[],
  faceLandmarks: NormalizedLandmark[],
  blendshapes: Map<string, number>,
  includeFace = true
): number[] {
  const dim = getFeatureDim(includeFace);
  const features = new Array<number>(dim).fill(0);

  const leftShoulder = pose[11];
  const rightShoulder = pose[12];

  const cx =
    leftShoulder && rightShoulder ? (leftShoulder.x + rightShoulder.x) * 0.5 : 0.5;
  const cy =
    leftShoulder && rightShoulder ? (leftShoulder.y + rightShoulder.y) * 0.5 : 0.5;
  const cz =
    leftShoulder && rightShoulder ? (leftShoulder.z + rightShoulder.z) * 0.5 : 0.0;

  const rawScale =
    leftShoulder && rightShoulder
      ? Math.hypot(leftShoulder.x - rightShoulder.x, leftShoulder.y - rightShoulder.y)
      : 0.25;
  const scale = Math.max(rawScale, 0.05);

  // 1. Both hands: 2 * 21 * 3 = 126
  let offset = 0;
  for (let h = 0; h < 2; h++) {
    const hand = hands[h];
    if (hand && hand.length >= 21) {
      for (let i = 0; i < 21; i++) {
        const lm = hand[i];
        features[offset++] = (lm.x - cx) / scale;
        features[offset++] = (lm.y - cy) / scale;
        features[offset++] = (lm.z - cz) / scale;
      }
    } else {
      offset += 63;
    }
  }

  // 2. Upper-body pose: 6 * 3 = 18
  for (const idx of UPPER_POSE_INDICES) {
    const lm = pose[idx];
    if (lm) {
      features[offset++] = (lm.x - cx) / scale;
      features[offset++] = (lm.y - cy) / scale;
      features[offset++] = (lm.z - cz) / scale;
    } else {
      offset += 3;
    }
  }

  if (includeFace) {
    // 3. Facial non-manual markers (8 floats)
    for (const key of FACE_BLENDSHAPE_KEYS) {
      features[offset++] = blendshapes.get(key) ?? 0;
    }

    const nose = faceLandmarks[1];
    const leftEye = faceLandmarks[33];
    const rightEye = faceLandmarks[263];
    if (nose && leftEye && rightEye) {
      const eyeMidX = (leftEye.x + rightEye.x) * 0.5;
      const eyeMidY = (leftEye.y + rightEye.y) * 0.5;
      features[offset++] = (nose.y - eyeMidY) / scale;
      features[offset++] = (nose.x - eyeMidX) / scale;
    }
  }

  return features.map((v) => (Number.isFinite(v) ? v : 0));
}

const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const UPPER_POSE_CONNECTIONS: Array<[number, number]> = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];

export interface Point3D {
  x: number;
  y: number;
  z: number;
}

const FACE_CONTOURS: Array<{ indices: number[]; stroke: string; dot: string }> = [
  // Left eyebrow
  { indices: [70, 63, 105, 66, 107], stroke: 'rgba(250, 204, 21, 0.85)', dot: '#fde047' },
  // Right eyebrow
  { indices: [300, 293, 334, 296, 336], stroke: 'rgba(250, 204, 21, 0.85)', dot: '#fde047' },
  // Left eye
  { indices: [33, 160, 158, 133, 153, 144, 33], stroke: 'rgba(56, 189, 248, 0.75)', dot: '#7dd3fc' },
  // Right eye
  { indices: [263, 387, 385, 362, 380, 373, 263], stroke: 'rgba(56, 189, 248, 0.75)', dot: '#7dd3fc' },
  // Outer lips
  { indices: [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61], stroke: 'rgba(52, 211, 153, 0.8)', dot: '#6ee7b7' },
  // Nose bridge & tip
  { indices: [168, 6, 197, 195, 5, 4, 1], stroke: 'rgba(148, 163, 184, 0.6)', dot: '#cbd5e1' },
  // Face oval
  { indices: [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10], stroke: 'rgba(148, 163, 184, 0.35)', dot: 'rgba(203, 213, 225, 0.65)' },
];

export function drawLandmarksOverlay(
  ctx: CanvasRenderingContext2D,
  result: { hands: Point3D[][]; pose: Point3D[]; faceLandmarks?: Point3D[] },
  width: number,
  height: number
): void {
  ctx.clearRect(0, 0, width, height);

  // Face contours & key NMM landmark dots
  const face = result.faceLandmarks;
  if (face && face.length > 0) {
    ctx.lineWidth = 1.5;
    for (const group of FACE_CONTOURS) {
      ctx.strokeStyle = group.stroke;
      ctx.fillStyle = group.dot;
      ctx.beginPath();
      let started = false;
      for (const idx of group.indices) {
        const pt = face[idx];
        if (!pt) continue;
        const x = pt.x * width;
        const y = pt.y * height;
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      if (started) ctx.stroke();

      for (const idx of group.indices) {
        const pt = face[idx];
        if (!pt) continue;
        ctx.beginPath();
        ctx.arc(pt.x * width, pt.y * height, 1.8, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  ctx.strokeStyle = 'rgba(52, 211, 153, 0.8)';
  ctx.lineWidth = 2;
  for (const [a, b] of UPPER_POSE_CONNECTIONS) {
    const p1 = result.pose[a];
    const p2 = result.pose[b];
    if (p1 && p2) {
      ctx.beginPath();
      ctx.moveTo(p1.x * width, p1.y * height);
      ctx.lineTo(p2.x * width, p2.y * height);
      ctx.stroke();
    }
  }

  result.hands.forEach((hand, idx) => {
    ctx.strokeStyle = idx === 0 ? '#38bdf8' : '#f472b6';
    ctx.fillStyle = idx === 0 ? '#7dd3fc' : '#f9a8d4';
    ctx.lineWidth = 2;
    for (const [a, b] of HAND_CONNECTIONS) {
      const p1 = hand[a];
      const p2 = hand[b];
      if (p1 && p2) {
        ctx.beginPath();
        ctx.moveTo(p1.x * width, p1.y * height);
        ctx.lineTo(p2.x * width, p2.y * height);
        ctx.stroke();
      }
    }
    for (const lm of hand) {
      ctx.beginPath();
      ctx.arc(lm.x * width, lm.y * height, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  });
}
