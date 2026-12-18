import { useEffect, useRef, useState } from 'react';
import { Eye, EyeOff, Cpu } from 'lucide-react';
import {
  drawLandmarksOverlay,
  MediaPipeExtractor,
} from '../services/mediapipe';
import { InferenceWsClient, InferenceWsStatus } from '../services/inferenceWs';

interface PatientCameraProps {
  localStream: MediaStream | null;
  inferenceClient: InferenceWsClient | null;
  inferenceStatus: InferenceWsStatus;
  onAckStats?: (stats: {
    fps: number;
    rttMs: number;
    inferenceMs: number;
    activeGlosses: string[];
    state: string;
  }) => void;
}

const TARGET_INTERVAL_MS = 1000 / 15; // 15 FPS throttle

export function PatientCamera({
  localStream,
  inferenceClient,
  inferenceStatus,
}: PatientCameraProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [showOverlay, setShowOverlay] = useState(true);
  const [modelReady, setModelReady] = useState(false);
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

    const extractor = new MediaPipeExtractor();
    extractor
      .init()
      .then(() => {
        if (!cancelled) setModelReady(true);
      })
      .catch((err) => {
        if (!cancelled) {
          setModelError(err instanceof Error ? err.message : 'MediaPipe init failed');
        }
      });

    const loop = (now: number) => {
      if (cancelled) return;
      rafId = requestAnimationFrame(loop);

      if (now - lastTick < TARGET_INTERVAL_MS) return;
      lastTick = now;

      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (!video || video.readyState < 2) return;

      const tCapture = Date.now();
      const result = extractor.extract(video, now);
      if (!result) return;
      const tMpDone = Date.now();

      frameCount += 1;
      if (now - fpsWindowStart >= 1000) {
        setFps(Math.round((frameCount * 1000) / (now - fpsWindowStart)));
        frameCount = 0;
        fpsWindowStart = now;
      }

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
      extractor.close();
    };
  }, [localStream, inferenceClient]);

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
                ? `MediaPipe GPU • ${fps} FPS • WS: ${inferenceStatus}`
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
