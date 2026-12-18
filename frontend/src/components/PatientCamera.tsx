import { useEffect, useRef, useState } from 'react';
import { Eye, EyeOff, Cpu } from 'lucide-react';
import {
  drawLandmarksOverlay,
  MediaPipeExtractor,
} from '../services/mediapipe';
import { InferenceWsClient, InferenceWsStatus } from '../services/inferenceWs';
import type { WorkerOutMessage } from '../workers/mediapipe.worker';

interface PatientCameraProps {
  localStream: MediaStream | null;
  inferenceClient: InferenceWsClient | null;
  inferenceStatus: InferenceWsStatus;
  targetFps?: number;
  includeFace?: boolean;
}

const DEFAULT_FPS = Number(import.meta.env.VITE_MP_FPS ?? 15) || 15;
const DEFAULT_INCLUDE_FACE = import.meta.env.VITE_INCLUDE_FACE !== 'false';

export function PatientCamera({
  localStream,
  inferenceClient,
  inferenceStatus,
  targetFps = DEFAULT_FPS,
  includeFace = DEFAULT_INCLUDE_FACE,
}: PatientCameraProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [showOverlay, setShowOverlay] = useState(true);
  const [modelReady, setModelReady] = useState(false);
  const [modelMode, setModelMode] = useState<'worker' | 'main'>('worker');
  const [modelError, setModelError] = useState<string | null>(null);
  const [fps, setFps] = useState(0);

  const showOverlayRef = useRef(showOverlay);
  showOverlayRef.current = showOverlay;

  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.srcObject = localStream;
    }
  }, [localStream]);

  useEffect(() => {
    if (!localStream) return;

    let cancelled = false;
    let rafId = 0;
    let lastTick = 0;
    let seq = 0;
    let frameCount = 0;
    let fpsWindowStart = performance.now();
    let workerBusy = false;
    let useFallbackMain = false;

    const targetIntervalMs = 1000 / Math.max(1, targetFps);
    const mainExtractor = new MediaPipeExtractor();
    let worker: Worker | null = null;

    const startMainFallback = (reason: string) => {
      if (cancelled || useFallbackMain) return;
      useFallbackMain = true;
      workerBusy = false;
      setModelMode('main');
      console.warn('[PatientCamera] Falling back to main-thread MediaPipe:', reason);
      mainExtractor
        .init({ includeFace })
        .then(() => {
          if (!cancelled) setModelReady(true);
        })
        .catch((err) => {
          if (!cancelled) {
            setModelError(err instanceof Error ? err.message : 'MediaPipe init failed');
          }
        });
    };

    try {
      worker = new Worker(
        new URL('../workers/mediapipe.worker.ts', import.meta.url),
        { type: 'module' }
      );
      worker.onmessage = (event: MessageEvent<WorkerOutMessage>) => {
        if (cancelled) return;
        const msg = event.data;
        if (msg.type === 'ready') {
          setModelReady(true);
          setModelMode('worker');
          return;
        }
        if (msg.type === 'gpu_failed') {
          worker?.terminate();
          worker = null;
          startMainFallback(msg.error);
          return;
        }
        workerBusy = false;
        if (msg.type === 'skipped') return;

        frameCount += 1;
        const nowPerf = performance.now();
        if (nowPerf - fpsWindowStart >= 1000) {
          setFps(Math.round((frameCount * 1000) / (nowPerf - fpsWindowStart)));
          frameCount = 0;
          fpsWindowStart = nowPerf;
        }

        const canvas = canvasRef.current;
        if (canvas) {
          const ctx = canvas.getContext('2d');
          if (ctx) {
            if (showOverlayRef.current) {
              drawLandmarksOverlay(ctx, { hands: msg.hands, pose: msg.pose }, canvas.width, canvas.height);
            } else {
              ctx.clearRect(0, 0, canvas.width, canvas.height);
            }
          }
        }

        if (inferenceClient) {
          seq += 1;
          inferenceClient.sendLandmarks(seq, msg.features, {
            t_capture: msg.tCapture,
            t_mp_done: msg.tMpDone,
          });
        }
      };
      worker.onerror = (err) => {
        worker?.terminate();
        worker = null;
        startMainFallback(err.message || 'Worker runtime error');
      };
      worker.postMessage({ type: 'init', includeFace });
    } catch (err) {
      startMainFallback(err instanceof Error ? err.message : 'Worker unsupported');
    }

    const loop = (now: number) => {
      if (cancelled) return;
      rafId = requestAnimationFrame(loop);

      if (now - lastTick < targetIntervalMs) return;
      lastTick = now;

      const video = videoRef.current;
      if (!video || video.readyState < 2) return;

      if (!useFallbackMain && worker) {
        // Skip frames when behind rather than queueing
        if (workerBusy) return;
        workerBusy = true;
        const tCapture = Date.now();
        createImageBitmap(video)
          .then((bitmap) => {
            if (cancelled || !worker || useFallbackMain) {
              bitmap.close();
              workerBusy = false;
              return;
            }
            worker.postMessage(
              { type: 'frame', bitmap, timestamp: now, tCapture },
              [bitmap]
            );
          })
          .catch(() => {
            workerBusy = false;
          });
        return;
      }

      // Main-thread fallback
      const tCapture = Date.now();
      const result = mainExtractor.extract(video, now);
      if (!result) return;
      const tMpDone = Date.now();

      frameCount += 1;
      if (now - fpsWindowStart >= 1000) {
        setFps(Math.round((frameCount * 1000) / (now - fpsWindowStart)));
        frameCount = 0;
        fpsWindowStart = now;
      }

      const canvas = canvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext('2d');
        if (ctx) {
          if (showOverlayRef.current) {
            drawLandmarksOverlay(ctx, result, canvas.width, canvas.height);
          } else {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
          }
        }
      }

      if (inferenceClient) {
        seq += 1;
        inferenceClient.sendLandmarks(seq, result.features, {
          t_capture: tCapture,
          t_mp_done: tMpDone,
        });
      }
    };

    rafId = requestAnimationFrame(loop);
    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      if (worker) {
        worker.postMessage({ type: 'close' });
        worker.terminate();
      }
      mainExtractor.close();
    };
  }, [localStream, inferenceClient, targetFps, includeFace]);

  return (
    <div
      style={{
        position: 'relative',
        borderRadius: '14px',
        overflow: 'hidden',
        background: '#020617',
        border: '1px solid rgba(56, 189, 248, 0.3)',
        aspectRatio: '4 / 3',
      }}
    >
      <video
        ref={videoRef}
        autoPlay
        muted
        playsInline
        style={{
          width: '100%',
          height: '100%',
          objectFit: 'cover',
          transform: 'scaleX(-1)',
          display: 'block',
        }}
      />
      <canvas
        ref={canvasRef}
        width={640}
        height={480}
        style={{
          position: 'absolute',
          inset: 0,
          width: '100%',
          height: '100%',
          transform: 'scaleX(-1)',
          pointerEvents: 'none',
        }}
      />

      {/* Top HUD */}
      <div
        style={{
          position: 'absolute',
          top: '10px',
          left: '10px',
          right: '10px',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: '8px',
        }}
      >
        <div
          style={{
            padding: '4px 10px',
            borderRadius: '999px',
            background: 'rgba(2, 6, 23, 0.8)',
            fontSize: '12px',
            color: '#e2e8f0',
            display: 'inline-flex',
            alignItems: 'center',
            gap: '6px',
          }}
        >
          <Cpu size={13} color={modelReady ? '#22c55e' : '#eab308'} />
          <span>
            {modelError
              ? 'MediaPipe Error'
              : modelReady
                ? `MediaPipe GPU (${modelMode}) • ${fps} FPS • WS: ${inferenceStatus}`
                : 'Loading MediaPipe GPU...'}
          </span>
        </div>

        <button
          type="button"
          onClick={() => setShowOverlay((v) => !v)}
          style={{
            padding: '5px 10px',
            borderRadius: '8px',
            border: '1px solid rgba(148, 163, 184, 0.3)',
            background: 'rgba(2, 6, 23, 0.8)',
            color: '#f8fafc',
            fontSize: '12px',
            display: 'inline-flex',
            alignItems: 'center',
            gap: '5px',
          }}
        >
          {showOverlay ? <Eye size={13} /> : <EyeOff size={13} />}
          {showOverlay ? 'Hide Landmarks' : 'Show Landmarks'}
        </button>
      </div>
    </div>
  );
}
