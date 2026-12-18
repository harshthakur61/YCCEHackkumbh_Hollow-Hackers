import { MediaPipeExtractor } from '../services/mediapipe';

export type WorkerInMessage =
  | { type: 'init'; includeFace: boolean }
  | { type: 'frame'; bitmap: ImageBitmap; timestamp: number; tCapture: number }
  | { type: 'close' };

export type WorkerOutMessage =
  | { type: 'ready' }
  | { type: 'gpu_failed'; error: string }
  | {
      type: 'result';
      features: number[];
      nmmFeatures: number[];
      hands: Array<Array<{ x: number; y: number; z: number }>>;
      pose: Array<{ x: number; y: number; z: number }>;
      faceLandmarks: Array<{ x: number; y: number; z: number }>;
      tCapture: number;
      tMpDone: number;
    }
  | { type: 'skipped'; tCapture: number };

const extractor = new MediaPipeExtractor();
let initialized = false;

self.onmessage = async (event: MessageEvent<WorkerInMessage>) => {
  const msg = event.data;
  if (msg.type === 'init') {
    try {
      await extractor.init({ includeFace: msg.includeFace });
      initialized = true;
      self.postMessage({ type: 'ready' } satisfies WorkerOutMessage);
    } catch (err) {
      self.postMessage({
        type: 'gpu_failed',
        error: err instanceof Error ? err.message : 'Worker MediaPipe GPU init failed',
      } satisfies WorkerOutMessage);
    }
    return;
  }

  if (msg.type === 'close') {
    extractor.close();
    initialized = false;
    return;
  }

  if (msg.type === 'frame') {
    try {
      if (!initialized) {
        self.postMessage({ type: 'skipped', tCapture: msg.tCapture } satisfies WorkerOutMessage);
        return;
      }
      const res = extractor.extract(msg.bitmap, msg.timestamp);
      const tMpDone = Date.now();
      if (!res) {
        self.postMessage({ type: 'skipped', tCapture: msg.tCapture } satisfies WorkerOutMessage);
        return;
      }
      self.postMessage({
        type: 'result',
        features: res.features,
        nmmFeatures: res.nmmFeatures,
        hands: res.hands.map((h) => h.map((lm) => ({ x: lm.x, y: lm.y, z: lm.z }))),
        pose: res.pose.map((lm) => ({ x: lm.x, y: lm.y, z: lm.z })),
        faceLandmarks: res.faceLandmarks.map((lm) => ({ x: lm.x, y: lm.y, z: lm.z })),
        tCapture: msg.tCapture,
        tMpDone,
      } satisfies WorkerOutMessage);
    } finally {
      msg.bitmap.close();
    }
  }
};
