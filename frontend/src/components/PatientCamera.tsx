import { useEffect, useRef, useState } from 'react';
import { Eye, EyeOff, RefreshCw } from 'lucide-react';
import {
  drawLandmarksOverlay,
  MediaPipeExtractor,
} from '../services/mediapipe';
import { InferenceWsClient, InferenceWsStatus } from '../services/inferenceWs';
import type { WorkerOutMessage } from '../workers/mediapipe.worker';
import { Badge, Button, StatusChip, VideoTile, type VideoTileState } from './ui';

interface PatientCameraProps {
  localStream: MediaStream | null;
  inferenceClient: InferenceWsClient | null;
  inferenceStatus: InferenceWsStatus;
  targetFps?: number;
  includeFace?: boolean;
  tileState?: VideoTileState;
  errorDetail?: string;
  onRetryCamera?: () => void;
}

const DEFAULT_FPS = Number(import.meta.env.VITE_MP_FPS ?? 15) || 15;
const DEFAULT_INCLUDE_FACE = import.meta.env.VITE_INCLUDE_FACE === 'true';

export function PatientCamera({
  localStream,
  inferenceClient,
  inferenceStatus,
  targetFps = DEFAULT_FPS,
  includeFace = DEFAULT_INCLUDE_FACE,
  tileState,
  errorDetail,
  onRetryCamera,
}: PatientCameraProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [showOverlay, setShowOverlay] = useState(true);
  const [modelReady, setModelReady] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);
  const [fps, setFps] = useState(0);
  const [recalibrating, setRecalibrating] = useState(false);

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
      console.warn('[PatientCamera] Falling back to main-thread MediaPipe:', reason);
      mainExtractor
        .init({ includeFace })
        .then(() => {
          if (!cancelled) setModelReady(true);
        })
        .catch((err) => {
          if (!cancelled) {
            setModelError(err instanceof Error ? err.message : 'Hand & upper-body tracking failed');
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

  const handleRecalibrate = () => {
    setRecalibrating(true);
    window.setTimeout(() => setRecalibrating(false), 1800);
  };

  const resolvedState: VideoTileState =
    tileState ?? (localStream ? 'ready' : 'loading');

  const trackingBadge = modelError ? (
    <StatusChip tone="error" label="Tracking paused" />
  ) : modelReady ? (
    <StatusChip
      tone={inferenceStatus === 'connected' ? 'connected' : 'connecting'}
      label={
        inferenceStatus === 'connected'
          ? 'Your signing is being understood'
          : 'Connecting translation…'
      }
    />
  ) : (
    <StatusChip tone="connecting" label="Preparing hand tracking…" />
  );

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-2)' }}>
      <VideoTile
        label="You (Patient)"
        state={resolvedState}
        errorDetail={errorDetail}
        onRetry={onRetryCamera}
        framingGuide={resolvedState === 'ready'}
        badge={trackingBadge}
        overlayTopRight={
          resolvedState === 'ready' ? (
            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
              {modelReady && fps > 0 && (
                <Badge tone="neutral">
                  <span className="mono-value">{fps} FPS</span>
                </Badge>
              )}
              <Button
                variant="secondary"
                onClick={() => setShowOverlay((v) => !v)}
                icon={showOverlay ? <Eye size={16} /> : <EyeOff size={16} />}
                aria-pressed={showOverlay}
              >
                {showOverlay ? 'Hide guide' : 'Show guide'}
              </Button>
            </div>
          ) : undefined
        }
        overlayBottom={
          includeFace && resolvedState === 'ready' ? (
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                width: '100%',
                gap: 'var(--space-2)',
                flexWrap: 'wrap',
              }}
            >
              <StatusChip
                tone={!modelReady || recalibrating ? 'warning' : 'connected'}
                label={!modelReady || recalibrating ? 'Getting ready' : 'Expression baseline ready'}
              />
              <Button
                variant="secondary"
                onClick={handleRecalibrate}
                icon={<RefreshCw size={16} />}
              >
                Recalibrate
              </Button>
            </div>
          ) : undefined
        }
      >
        <video
          ref={videoRef}
          autoPlay
          muted
          playsInline
          style={{ transform: 'scaleX(-1)' }}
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
      </VideoTile>

      <p style={{ fontSize: 'var(--text-sm)', color: 'var(--ink-secondary)' }}>
        Sit facing soft light with your shoulders and both hands visible.
      </p>
    </div>
  );
}
