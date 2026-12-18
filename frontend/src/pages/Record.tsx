import { useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowLeft, Circle, Cpu, Database, ShieldCheck, Smile, Square } from 'lucide-react';
import {
  drawLandmarksOverlay,
  MediaPipeExtractor,
} from '../services/mediapipe';

const TARGET_FRAMES = 30;
const CALIB_FRAMES = 45; // ~3s @ 15 FPS
const MAX_NMM_FRAMES = 90; // up to 6s @ 15 FPS
const FRAME_INTERVAL_MS = 1000 / 15; // 15 FPS

interface ClinicalPhraseItem {
  id: string;
  glosses: string[];
  english: string;
}

type NmmCondition = 'statement' | 'yn_question' | 'wh_question' | 'negation';

const NMM_CONDITIONS: Array<{ key: NmmCondition; label: string; hint: string }> = [
  { key: 'statement', label: 'Statement (Neutral)', hint: 'Neutral brows, steady head' },
  { key: 'yn_question', label: 'Yes/No Question', hint: 'Sustained brow raise + slight forward tilt' },
  { key: 'wh_question', label: 'Wh-Question', hint: 'Brow furrow/lowering + head tilt' },
  { key: 'negation', label: 'Negation', hint: 'Horizontal head shake + optional frown' },
];

const FALLBACK_LABELS = ['NO_SIGN', 'I', 'SICK', 'TODAY', 'YESTERDAY', 'HOSPITAL', 'DOCTOR', 'MEDICINE'];

export function Record() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [mode, setMode] = useState<'nmm' | 'isolated'>('nmm');
  const [labels, setLabels] = useState<string[]>(FALLBACK_LABELS);
  const [phrases, setPhrases] = useState<ClinicalPhraseItem[]>([
    { id: 'cp-01', glosses: ['I', 'SICK', 'TODAY'], english: 'I am sick today.' },
  ]);
  const [selectedLabel, setSelectedLabel] = useState<string>('SICK');
  const [selectedPhraseId, setSelectedPhraseId] = useState<string>('cp-01');
  const [nmmCondition, setNmmCondition] = useState<NmmCondition>('statement');
  const [signerId, setSignerId] = useState<string>('signerA');
  const [consentGiven, setConsentGiven] = useState<boolean>(false);

  const [modelReady, setModelReady] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [phase, setPhase] = useState<'idle' | 'calibrating' | 'countdown' | 'recording' | 'saving'>('idle');
  const [capturedCount, setCapturedCount] = useState(0);
  const [counts, setCounts] = useState<Record<string, number>>({});
  const [nmmCounts, setNmmCounts] = useState<Record<string, number>>({});
  const [nmmSigners, setNmmSigners] = useState<string[]>([]);
  const [totalSamples, setTotalSamples] = useState(0);
  const [totalNmmSamples, setTotalNmmSamples] = useState(0);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const [calibMean, setCalibMean] = useState<number[] | null>(null);
  const [calibStd, setCalibStd] = useState<number[] | null>(null);

  const modeRef = useRef(mode);
  modeRef.current = mode;
  const phaseRef = useRef(phase);
  phaseRef.current = phase;
  const recordedFramesRef = useRef<number[][]>([]);
  const recordedNmmRef = useRef<number[][]>([]);
  const calibFramesRef = useRef<number[][]>([]);
  const selectedLabelRef = useRef(selectedLabel);
  selectedLabelRef.current = selectedLabel;
  const selectedPhraseIdRef = useRef(selectedPhraseId);
  selectedPhraseIdRef.current = selectedPhraseId;
  const nmmConditionRef = useRef(nmmCondition);
  nmmConditionRef.current = nmmCondition;
  const signerIdRef = useRef(signerId);
  signerIdRef.current = signerId;
  const consentRef = useRef(consentGiven);
  consentRef.current = consentGiven;
  const phrasesRef = useRef(phrases);
  phrasesRef.current = phrases;
  const calibMeanRef = useRef(calibMean);
  calibMeanRef.current = calibMean;
  const calibStdRef = useRef(calibStd);
  calibStdRef.current = calibStd;

  const refreshStats = useCallback(async () => {
    try {
      const [isoRes, nmmRes] = await Promise.all([
        fetch('/dataset/stats'),
        fetch('/dataset/nmm_stats'),
      ]);
      if (isoRes.ok) {
        const data = (await isoRes.json()) as { counts: Record<string, number>; total: number };
        setCounts(data.counts ?? {});
        setTotalSamples(data.total ?? 0);
      }
      if (nmmRes.ok) {
        const data = (await nmmRes.json()) as {
          counts: Record<string, number>;
          total: number;
          signers: string[];
        };
        setNmmCounts(data.counts ?? {});
        setTotalNmmSamples(data.total ?? 0);
        setNmmSigners(data.signers ?? []);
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
          setLabels(vocab.includes('NO_SIGN') ? vocab : ['NO_SIGN', ...vocab]);
        }
        const ph = (data?.clinical_phrases as ClinicalPhraseItem[] | undefined) ?? [];
        if (ph.length > 0) {
          setPhrases(ph);
          setSelectedPhraseId(ph[0].id);
        }
      })
      .catch(() => {});
  }, [refreshStats]);

  const submitIsoClip = useCallback(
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
          setStatusMsg(`Save failed: ${await res.text()}`);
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

  const submitNmmClip = useCallback(
    async (nmmFrames: number[][]) => {
      setPhase('saving');
      const phraseObj =
        phrasesRef.current.find((p) => p.id === selectedPhraseIdRef.current) ??
        phrasesRef.current[0];
      try {
        const res = await fetch('/dataset/save_nmm', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            phrase_id: phraseObj.id,
            glosses: phraseObj.glosses,
            condition: nmmConditionRef.current,
            signer_id: signerIdRef.current.trim() || 'signerA',
            consent_given: consentRef.current,
            nmm_frames: nmmFrames,
            calibration_mean: calibMeanRef.current,
            calibration_std: calibStdRef.current,
            fps: 15,
          }),
        });
        if (!res.ok) {
          setStatusMsg(`NMM save failed: ${await res.text()}`);
        } else {
          const data = (await res.json()) as {
            condition: string;
            phrase_id: string;
            num_frames: number;
            condition_count: number;
          };
          setStatusMsg(
            `Saved NMM ${data.condition} (${data.phrase_id}, ${data.num_frames} frames, total #${data.condition_count})`
          );
          await refreshStats();
        }
      } catch (err) {
        setStatusMsg(err instanceof Error ? err.message : 'NMM save error');
      } finally {
        setPhase('idle');
        setCapturedCount(0);
      }
    },
    [refreshStats]
  );

  const finishCalibration = useCallback((frames: number[][]) => {
    const valid = frames.filter((f) => f.length >= 20 && f[19] > 0.5);
    if (valid.length < 10) {
      setStatusMsg('Calibration failed: face not clearly visible. Look straight at the camera.');
      setPhase('idle');
      setCapturedCount(0);
      return;
    }
    const mean = new Array<number>(19).fill(0);
    for (const f of valid) {
      for (let i = 0; i < 19; i++) mean[i] += f[i];
    }
    for (let i = 0; i < 19; i++) mean[i] /= valid.length;

    const std = new Array<number>(19).fill(0);
    for (const f of valid) {
      for (let i = 0; i < 19; i++) {
        const d = f[i] - mean[i];
        std[i] += d * d;
      }
    }
    for (let i = 0; i < 19; i++) {
      const floor = i < 16 ? 0.02 : 1.5;
      std[i] = Math.max(Math.sqrt(std[i] / valid.length), floor);
    }

    setCalibMean(mean);
    setCalibStd(std);
    setStatusMsg(`Neutral baseline calibrated from ${valid.length} frames for ${signerIdRef.current}.`);
    setPhase('idle');
    setCapturedCount(0);
  }, []);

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
        if (videoRef.current) videoRef.current.srcObject = stream;
        await extractor.init({ includeFace: true });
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

          if (phaseRef.current === 'calibrating') {
            calibFramesRef.current.push(res.nmmFeatures);
            const cnt = calibFramesRef.current.length;
            setCapturedCount(cnt);
            if (cnt >= CALIB_FRAMES) {
              const collected = calibFramesRef.current.slice(0, CALIB_FRAMES);
              calibFramesRef.current = [];
              phaseRef.current = 'idle';
              finishCalibration(collected);
            }
            return;
          }

          if (phaseRef.current === 'recording') {
            if (modeRef.current === 'isolated') {
              recordedFramesRef.current.push(res.features);
              const count = recordedFramesRef.current.length;
              setCapturedCount(count);
              if (count >= TARGET_FRAMES) {
                const clip = recordedFramesRef.current.slice(0, TARGET_FRAMES);
                recordedFramesRef.current = [];
                phaseRef.current = 'saving';
                void submitIsoClip(clip);
              }
            } else {
              recordedNmmRef.current.push(res.nmmFeatures);
              const count = recordedNmmRef.current.length;
              setCapturedCount(count);
              if (count >= MAX_NMM_FRAMES) {
                const clip = recordedNmmRef.current.slice(0, MAX_NMM_FRAMES);
                recordedNmmRef.current = [];
                phaseRef.current = 'saving';
                void submitNmmClip(clip);
              }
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
  }, [finishCalibration, submitIsoClip, submitNmmClip]);

  const startCalibration = () => {
    if (!modelReady || phase !== 'idle') return;
    calibFramesRef.current = [];
    setCapturedCount(0);
    setStatusMsg('Relax your face and look straight at the camera (3s)...');
    setPhase('calibrating');
  };

  const startRecording = () => {
    if (!modelReady || phase !== 'idle') return;
    if (mode === 'nmm' && !consentGiven) {
      setStatusMsg('Please check the consent box before recording NMM features.');
      return;
    }
    recordedFramesRef.current = [];
    recordedNmmRef.current = [];
    setCapturedCount(0);
    setStatusMsg(null);
    setPhase('countdown');
    window.setTimeout(() => setPhase('recording'), 1000);
  };

  const stopNmmRecording = () => {
    if (phase !== 'recording' || mode !== 'nmm') return;
    const clip = recordedNmmRef.current.slice();
    recordedNmmRef.current = [];
    if (clip.length < 5) {
      setPhase('idle');
      setCapturedCount(0);
      setStatusMsg('Clip too short (< 5 frames); discarded.');
      return;
    }
    void submitNmmClip(clip);
  };

  const activePhrase = phrases.find((p) => p.id === selectedPhraseId) ?? phrases[0];

  return (
    <main style={{ maxWidth: '1100px', margin: '0 auto', padding: '24px 16px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <header style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
        <div>
          <h1 style={{ fontSize: '22px', fontWeight: 700 }}>MED-04 Keypoint &amp; NMM Dataset Recorder</h1>
          <p style={{ color: '#94a3b8', fontSize: '14px', marginTop: '4px' }}>
            Stores numeric keypoints/blendshapes only (never face images). Separate from INCLUDE training.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px' }}>
          <button
            type="button"
            onClick={() => setMode('nmm')}
            style={{
              padding: '8px 12px',
              borderRadius: '8px',
              border: '1px solid rgba(56, 189, 248, 0.4)',
              background: mode === 'nmm' ? '#0284c7' : '#0f172a',
              color: '#f8fafc',
              fontSize: '13px',
              fontWeight: 600,
            }}
          >
            NMM Phrase Mode
          </button>
          <button
            type="button"
            onClick={() => setMode('isolated')}
            style={{
              padding: '8px 12px',
              borderRadius: '8px',
              border: '1px solid rgba(148, 163, 184, 0.25)',
              background: mode === 'isolated' ? '#334155' : '#0f172a',
              color: '#f8fafc',
              fontSize: '13px',
              fontWeight: 600,
            }}
          >
            Isolated Sign Dev Tool
          </button>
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
            <ArrowLeft size={15} /> Home
          </Link>
        </div>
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
            border: phase === 'recording' ? '2px solid #ef4444' : phase === 'calibrating' ? '2px solid #38bdf8' : '1px solid rgba(148, 163, 184, 0.25)',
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
            <span>{modelReady ? 'MediaPipe GPU + Face Matrix Ready' : 'Loading MediaPipe GPU...'}</span>
          </div>

          {phase === 'calibrating' && (
            <div
              style={{
                position: 'absolute',
                bottom: '12px',
                left: '12px',
                right: '12px',
                padding: '10px',
                borderRadius: '10px',
                background: 'rgba(2, 132, 199, 0.88)',
                color: '#fff',
                fontWeight: 700,
                textAlign: 'center',
              }}
            >
              Relax your face &amp; look at the camera: {capturedCount} / {CALIB_FRAMES}
            </div>
          )}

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
              Recording {mode === 'nmm' ? `${activePhrase.id} (${nmmCondition})` : selectedLabel}: {capturedCount} frames
            </div>
          )}
        </div>

        {/* Controls */}
        <section
          style={{
            padding: '18px',
            borderRadius: '14px',
            background: 'rgba(15, 23, 42, 0.88)',
            border: '1px solid rgba(148, 163, 184, 0.2)',
            display: 'flex',
            flexDirection: 'column',
            gap: '12px',
          }}
        >
          <label style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            <span style={{ fontSize: '13px', fontWeight: 600, color: '#cbd5e1' }}>Signer ID (for signer-independent split)</span>
            <input
              type="text"
              value={signerId}
              onChange={(e) => {
                setSignerId(e.target.value);
                setCalibMean(null);
                setCalibStd(null);
              }}
              placeholder="signerA"
              style={{
                padding: '9px 12px',
                borderRadius: '8px',
                background: '#020617',
                color: '#f8fafc',
                border: '1px solid rgba(148, 163, 184, 0.3)',
                fontSize: '14px',
              }}
            />
          </label>

          {mode === 'nmm' ? (
            <>
              <label style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                <span style={{ fontSize: '13px', fontWeight: 600, color: '#cbd5e1' }}>Clinical Phrase (12 INCLUDE phrases)</span>
                <select
                  value={selectedPhraseId}
                  onChange={(e) => setSelectedPhraseId(e.target.value)}
                  style={{
                    padding: '9px 12px',
                    borderRadius: '8px',
                    background: '#020617',
                    color: '#f8fafc',
                    border: '1px solid rgba(148, 163, 184, 0.3)',
                    fontSize: '14px',
                  }}
                >
                  {phrases.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.id}: [{p.glosses.join(' ')}] — {p.english}
                    </option>
                  ))}
                </select>
              </label>

              <label style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                <span style={{ fontSize: '13px', fontWeight: 600, color: '#cbd5e1' }}>NMM Condition</span>
                <select
                  value={nmmCondition}
                  onChange={(e) => setNmmCondition(e.target.value as NmmCondition)}
                  style={{
                    padding: '9px 12px',
                    borderRadius: '8px',
                    background: '#020617',
                    color: '#f8fafc',
                    border: '1px solid rgba(148, 163, 184, 0.3)',
                    fontSize: '14px',
                  }}
                >
                  {NMM_CONDITIONS.map((c) => (
                    <option key={c.key} value={c.key}>
                      {c.label} ({nmmCounts[c.key] ?? 0} clips) — {c.hint}
                    </option>
                  ))}
                </select>
              </label>

              <button
                type="button"
                disabled={!modelReady || phase !== 'idle'}
                onClick={startCalibration}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: '8px',
                  padding: '10px 14px',
                  borderRadius: '8px',
                  border: '1px solid rgba(56, 189, 248, 0.4)',
                  background: calibMean ? 'rgba(34, 197, 94, 0.16)' : 'rgba(56, 189, 248, 0.14)',
                  color: calibMean ? '#86efac' : '#7dd3fc',
                  fontSize: '13px',
                  fontWeight: 600,
                }}
              >
                <Smile size={15} />
                {calibMean ? 'Neutral Face Calibrated (Re-calibrate 3s)' : 'Calibrate Neutral Face (3s)'}
              </button>

              <label
                style={{
                  display: 'flex',
                  alignItems: 'flex-start',
                  gap: '8px',
                  padding: '10px',
                  borderRadius: '8px',
                  background: 'rgba(2, 6, 23, 0.7)',
                  border: '1px solid rgba(148, 163, 184, 0.25)',
                  fontSize: '12px',
                  color: '#cbd5e1',
                  cursor: 'pointer',
                }}
              >
                <input
                  type="checkbox"
                  checked={consentGiven}
                  onChange={(e) => setConsentGiven(e.target.checked)}
                  style={{ marginTop: '2px' }}
                />
                <span>
                  <ShieldCheck size={13} style={{ verticalAlign: 'middle', marginRight: '4px', color: '#34d399' }} />
                  I consent to storing numeric facial blendshape &amp; head-pose feature arrays (no video/images) under{' '}
                  <code>backend/data/nmm/</code> for NMM evaluation.
                </span>
              </label>

              {phase === 'recording' ? (
                <button
                  type="button"
                  onClick={stopNmmRecording}
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: '8px',
                    padding: '13px 16px',
                    borderRadius: '10px',
                    border: 'none',
                    background: '#dc2626',
                    color: '#ffffff',
                    fontSize: '15px',
                    fontWeight: 700,
                  }}
                >
                  <Square size={16} /> Stop &amp; Save NMM Clip ({capturedCount} frames)
                </button>
              ) : (
                <button
                  type="button"
                  disabled={!modelReady || phase !== 'idle' || !consentGiven}
                  onClick={startRecording}
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: '8px',
                    padding: '13px 16px',
                    borderRadius: '10px',
                    border: 'none',
                    background: '#0284c7',
                    color: '#ffffff',
                    fontSize: '15px',
                    fontWeight: 700,
                    opacity: !modelReady || phase !== 'idle' || !consentGiven ? 0.55 : 1,
                  }}
                >
                  <Circle size={16} />
                  {phase === 'countdown' ? 'Starting in 1s...' : phase === 'saving' ? 'Saving...' : 'Start NMM Recording (up to 6s)'}
                </button>
              )}
            </>
          ) : (
            <>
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
            </>
          )}

          {statusMsg && (
            <div style={{ padding: '10px 12px', borderRadius: '8px', background: 'rgba(34, 197, 94, 0.15)', color: '#86efac', fontSize: '13px' }}>
              {statusMsg}
            </div>
          )}

          <div style={{ borderTop: '1px solid rgba(148, 163, 184, 0.15)', paddingTop: '10px', fontSize: '12px', color: '#cbd5e1' }}>
            {mode === 'nmm' ? (
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontWeight: 700, marginBottom: '6px' }}>
                  <Database size={14} /> NMM Clips: {totalNmmSamples} | Signers: {nmmSigners.join(', ') || 'None yet'}
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                  {Object.entries(nmmCounts).map(([c, cnt]) => (
                    <span key={c} style={{ padding: '3px 8px', borderRadius: '6px', background: '#020617', border: '1px solid rgba(148,163,184,0.2)' }}>
                      {c}: <strong>{cnt}</strong>
                    </span>
                  ))}
                </div>
              </div>
            ) : (
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontWeight: 700, marginBottom: '6px' }}>
                  <Database size={14} /> Isolated Samples (Dev): {totalSamples}
                </div>
              </div>
            )}
          </div>
        </section>
      </div>
    </main>
  );
}
