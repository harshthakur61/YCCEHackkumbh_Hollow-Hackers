import { useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowLeft, Circle, Cpu, Database, Square } from 'lucide-react';
import {
  drawLandmarksOverlay,
  MediaPipeExtractor,
} from '../services/mediapipe';

const TARGET_FRAMES = 30;
const FRAME_INTERVAL_MS = 1000 / 15; // 15 FPS

const FALLBACK_LABELS = [
  'NO_SIGN',
  'I',
  'STOMACH',
  'HEAD',
  'CHEST',
  'THROAT',
  'PAIN',
  'FEVER',
  'COUGH',
  'BREATH',
  'DIFFICULT',
  'DIZZY',
  'VOMIT',
  'ALLERGY',
  'MEDICINE',
  'HELP',
];

export function Record() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [labels, setLabels] = useState<string[]>(FALLBACK_LABELS);
  const [selectedLabel, setSelectedLabel] = useState<string>('STOMACH');
  const [signerId, setSignerId] = useState<string>('signerA');
  const [modelReady, setModelReady] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [phase, setPhase] = useState<'idle' | 'countdown' | 'recording' | 'saving'>('idle');
  const [capturedCount, setCapturedCount] = useState(0);
  const [counts, setCounts] = useState<Record<string, number>>({});
  const [totalSamples, setTotalSamples] = useState(0);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const phaseRef = useRef(phase);
  phaseRef.current = phase;
  const recordedFramesRef = useRef<number[][]>([]);
  const selectedLabelRef = useRef(selectedLabel);
  selectedLabelRef.current = selectedLabel;
  const signerIdRef = useRef(signerId);
  signerIdRef.current = signerId;

  const refreshStats = useCallback(async () => {
    try {
      const res = await fetch('/dataset/stats');
      if (res.ok) {
        const data = (await res.json()) as {
          counts: Record<string, number>;
          total: number;
        };
        setCounts(data.counts ?? {});
        setTotalSamples(data.total ?? 0);
      }
    } catch {
      // ignore transient error
    }
  }, []);

  useEffect(() => {
    void refreshStats();
    fetch('/api/vocabulary')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        const vocab = (data?.gloss_vocabulary as string[] | undefined) ?? [];
        if (vocab.length > 0) {
          const withNoSign = vocab.includes('NO_SIGN') ? vocab : ['NO_SIGN', ...vocab];
          setLabels(withNoSign);
        }
      })
      .catch(() => {
        // fallback labels already set
      });
  }, [refreshStats]);

  const submitClip = useCallback(
    async (frames: number[][]) => {
      setPhase('saving');
      try {
        const res = await fetch('/dataset/save_sample', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            sign_label: selectedLabelRef.current,
            signer_id: signerIdRef.current.trim() || 'signerA',
            frames,
          }),
        });
        if (!res.ok) {
          const errText = await res.text();
          setStatusMsg(`Save failed: ${errText}`);
        } else {
          const data = (await res.json()) as { sign_label: string; label_count: number };
          setStatusMsg(`Saved ${data.sign_label} sample (#${data.label_count})`);
          await refreshStats();
        }
      } catch (err) {
        setStatusMsg(err instanceof Error ? err.message : 'Save error');
      } finally {
        setPhase('idle');
        setCapturedCount(0);
      }
    },
    [refreshStats]
  );

  useEffect(() => {
    let cancelled = false;
    let stream: MediaStream | null = null;
    let rafId = 0;
    let lastTick = 0;
    const extractor = new MediaPipeExtractor();

    async function setup() {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
        await extractor.init();
        if (!cancelled) setModelReady(true);

        const loop = (now: number) => {
          if (cancelled) return;
          rafId = requestAnimationFrame(loop);
          if (now - lastTick < FRAME_INTERVAL_MS) return;
          lastTick = now;

          const video = videoRef.current;
          const canvas = canvasRef.current;
          if (!video || video.readyState < 2) return;

          const res = extractor.extract(video, now);
          if (!res) return;

          if (canvas) {
            const ctx = canvas.getContext('2d');
            if (ctx) drawLandmarksOverlay(ctx, res, canvas.width, canvas.height);
          }

          if (phaseRef.current === 'recording') {
            recordedFramesRef.current.push(res.features);
            const count = recordedFramesRef.current.length;
            setCapturedCount(count);
            if (count >= TARGET_FRAMES) {
              const clip = recordedFramesRef.current.slice(0, TARGET_FRAMES);
              recordedFramesRef.current = [];
              phaseRef.current = 'saving';
              void submitClip(clip);
            }
          }
        };
        rafId = requestAnimationFrame(loop);
      } catch (err) {
        if (!cancelled) {
          setCameraError(err instanceof Error ? err.message : 'Camera/MediaPipe error');
        }
      }
    }

    void setup();
    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      extractor.close();
      stream?.getTracks().forEach((t) => t.stop());
    };
  }, [submitClip]);

  const startRecording = () => {
    if (!modelReady || phase !== 'idle') return;
    recordedFramesRef.current = [];
    setCapturedCount(0);
    setStatusMsg(null);
    setPhase('countdown');

    window.setTimeout(() => {
      setPhase('recording');
    }, 1000);
  };

  return (
    <main style={{ maxWidth: '1080px', margin: '0 auto', padding: '24px 16px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <header style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
        <div>
          <h1 style={{ fontSize: '22px', fontWeight: 700 }}>MED-04 Keypoint Dataset Recorder</h1>
          <p style={{ color: '#94a3b8', fontSize: '14px', marginTop: '4px' }}>
            Captures 30-frame (2s @ 15 FPS) MediaPipe normalized sequences matching <code>/patient</code> 100%.
          </p>
        </div>
        <Link
          to="/"
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '6px',
            padding: '8px 14px',
            borderRadius: '8px',
            background: '#1e293b',
            border: '1px solid rgba(148, 163, 184, 0.25)',
            fontSize: '13px',
          }}
        >
          <ArrowLeft size={15} /> Back to Home
        </Link>
      </header>

      {cameraError && (
        <div style={{ padding: '12px', borderRadius: '10px', background: 'rgba(239, 68, 68, 0.15)', color: '#fecaca' }}>
          {cameraError}
        </div>
      )}

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '18px' }}>
        {/* Camera + Overlay */}
        <div
          style={{
            position: 'relative',
            borderRadius: '14px',
            overflow: 'hidden',
            background: '#020617',
            border: phase === 'recording' ? '2px solid #ef4444' : '1px solid rgba(148, 163, 184, 0.25)',
            aspectRatio: '4 / 3',
          }}
        >
          <video
            ref={videoRef}
            autoPlay
            muted
            playsInline
            style={{ width: '100%', height: '100%', objectFit: 'cover', transform: 'scaleX(-1)', display: 'block' }}
          />
          <canvas
            ref={canvasRef}
            width={640}
            height={480}
            style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', transform: 'scaleX(-1)', pointerEvents: 'none' }}
          />
          <div
            style={{
              position: 'absolute',
              top: '12px',
              left: '12px',
              padding: '5px 10px',
              borderRadius: '999px',
              background: 'rgba(2, 6, 23, 0.8)',
              fontSize: '12px',
              display: 'inline-flex',
              alignItems: 'center',
              gap: '6px',
            }}
          >
            <Cpu size={13} color={modelReady ? '#22c55e' : '#eab308'} />
            <span>{modelReady ? 'MediaPipe GPU Ready (15 FPS)' : 'Loading MediaPipe GPU...'}</span>
          </div>

          {phase === 'countdown' && (
            <div
              style={{
                position: 'absolute',
                inset: 0,
                background: 'rgba(2, 6, 23, 0.55)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontSize: '36px',
                fontWeight: 800,
                color: '#facc15',
              }}
            >
              Get Ready...
            </div>
          )}

          {phase === 'recording' && (
            <div
              style={{
                position: 'absolute',
                bottom: '12px',
                left: '12px',
                right: '12px',
                padding: '8px 12px',
                borderRadius: '10px',
                background: 'rgba(220, 38, 38, 0.85)',
                color: '#fff',
                fontWeight: 700,
                fontSize: '14px',
                textAlign: 'center',
              }}
            >
              Recording {selectedLabel}: {capturedCount} / {TARGET_FRAMES} frames
            </div>
          )}
        </div>

        {/* Controls & Dataset Stats */}
        <section
          style={{
            padding: '18px',
            borderRadius: '14px',
            background: 'rgba(15, 23, 42, 0.88)',
            border: '1px solid rgba(148, 163, 184, 0.2)',
            display: 'flex',
            flexDirection: 'column',
            gap: '14px',
          }}
        >
          <label style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            <span style={{ fontSize: '13px', fontWeight: 600, color: '#cbd5e1' }}>Sign Label</span>
            <select
              value={selectedLabel}
              onChange={(e) => setSelectedLabel(e.target.value)}
              style={{
                padding: '10px 12px',
                borderRadius: '8px',
                background: '#020617',
                color: '#f8fafc',
                border: '1px solid rgba(148, 163, 184, 0.3)',
                fontSize: '15px',
              }}
            >
              {labels.map((lbl) => (
                <option key={lbl} value={lbl}>
                  {lbl} ({counts[lbl] ?? 0} samples)
                </option>
              ))}
            </select>
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            <span style={{ fontSize: '13px', fontWeight: 600, color: '#cbd5e1' }}>Signer ID (for signer-independent split)</span>
            <input
              type="text"
              value={signerId}
              onChange={(e) => setSignerId(e.target.value)}
              placeholder="signerA"
              style={{
                padding: '10px 12px',
                borderRadius: '8px',
                background: '#020617',
                color: '#f8fafc',
                border: '1px solid rgba(148, 163, 184, 0.3)',
                fontSize: '15px',
              }}
            />
          </label>

          <button
            type="button"
            disabled={!modelReady || phase !== 'idle'}
            onClick={startRecording}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              gap: '8px',
              padding: '13px 16px',
              borderRadius: '10px',
              border: 'none',
              background: phase === 'recording' ? '#dc2626' : '#0284c7',
              color: '#ffffff',
              fontSize: '15px',
              fontWeight: 700,
              opacity: !modelReady || phase !== 'idle' ? 0.6 : 1,
            }}
          >
            {phase === 'recording' ? <Square size={16} /> : <Circle size={16} />}
            {phase === 'idle'
              ? 'Record 2s Clip (30 frames)'
              : phase === 'countdown'
                ? 'Starting in 1s...'
                : phase === 'recording'
                  ? `Recording (${capturedCount}/30)...`
                  : 'Saving .npy...'}
          </button>

          {statusMsg && (
            <div style={{ padding: '10px 12px', borderRadius: '8px', background: 'rgba(34, 197, 94, 0.15)', color: '#86efac', fontSize: '13px' }}>
              {statusMsg}
            </div>
          )}

          <div style={{ borderTop: '1px solid rgba(148, 163, 184, 0.15)', paddingTop: '12px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '13px', fontWeight: 700, color: '#cbd5e1', marginBottom: '8px' }}>
              <Database size={14} /> Recorded Samples (Total: {totalSamples})
            </div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', maxHeight: '150px', overflowY: 'auto' }}>
              {Object.keys(counts).length === 0 ? (
                <span style={{ fontSize: '12px', color: '#64748b' }}>No samples recorded yet.</span>
              ) : (
                Object.entries(counts).map(([lbl, cnt]) => (
                  <span
                    key={lbl}
                    style={{
                      padding: '4px 8px',
                      borderRadius: '6px',
                      background: '#020617',
                      border: '1px solid rgba(148, 163, 184, 0.2)',
                      fontSize: '12px',
                      color: '#e2e8f0',
                    }}
                  >
                    {lbl}: <strong>{cnt}</strong>
                  </span>
                ))
              )}
            </div>
          </div>
        </section>
      </div>
    </main>
  );
}
