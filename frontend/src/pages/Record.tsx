import { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  ArrowLeft,
  CheckCircle2,
  Circle,
  Database,
  Smile,
  Square,
} from 'lucide-react';
import {
  AppShell,
  Badge,
  Button,
  Card,
  CheckboxField,
  InputField,
  SegmentedControl,
  SelectField,
  StatusChip,
  Toast,
  VideoTile,
  type SegmentedOption,
  type StatusChipTone,
  type VideoTileState,
} from '../components/ui';
import {
  drawLandmarksOverlay,
  FEATURE_DIM_NO_FACE,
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

type RecordMode = 'nmm' | 'isolated' | 'isl';
type NmmCondition = 'statement' | 'yn_question' | 'wh_question' | 'negation';
type RecordPhase = 'idle' | 'calibrating' | 'countdown' | 'recording' | 'saving';

const MODE_OPTIONS: SegmentedOption<RecordMode>[] = [
  { value: 'nmm', label: 'Expression Phrase Mode' },
  { value: 'isolated', label: 'Single Sign Mode' },
  { value: 'isl', label: 'Basic ISL Mode (144-d)' },
];

const NMM_CONDITIONS: Array<{ key: NmmCondition; label: string; hint: string }> = [
  { key: 'statement', label: 'Statement (Neutral)', hint: 'Neutral brows, steady head' },
  { key: 'yn_question', label: 'Yes/No Question', hint: 'Sustained brow raise + slight forward tilt' },
  { key: 'wh_question', label: 'Wh-Question', hint: 'Brow furrow/lowering + head tilt' },
  { key: 'negation', label: 'Negation', hint: 'Horizontal head shake + optional frown' },
];

const FALLBACK_LABELS = ['NO_SIGN', 'I', 'SICK', 'TODAY', 'YESTERDAY', 'HOSPITAL', 'DOCTOR', 'MEDICINE'];

// Basic ISL signs the bundled checkpoints do NOT cover; recorded as 144-d clips.
const ISL_TARGET_LABELS = [
  'YES',
  'NO',
  'HELP',
  'PAIN',
  'WATER',
  'FOOD',
  'DOCTOR',
  'MEDICINE',
  'FEVER',
  'THANKYOU',
  'NO_SIGN',
];

function isPermissionError(msg: string | null): boolean {
  if (!msg) return false;
  const lower = msg.toLowerCase();
  return lower.includes('permission') || lower.includes('notallowed') || lower.includes('denied');
}

export function Record() {
  const navigate = useNavigate();
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [mode, setMode] = useState<RecordMode>('nmm');
  const [labels, setLabels] = useState<string[]>(FALLBACK_LABELS);
  const [phrases, setPhrases] = useState<ClinicalPhraseItem[]>([
    { id: 'cp-01', glosses: ['I', 'SICK', 'TODAY'], english: 'I am sick today.' },
  ]);
  const [selectedLabel, setSelectedLabel] = useState<string>('SICK');
  const [selectedPhraseId, setSelectedPhraseId] = useState<string>('cp-01');
  const [selectedIslLabel, setSelectedIslLabel] = useState<string>('HELP');
  const [nmmCondition, setNmmCondition] = useState<NmmCondition>('statement');
  const [signerId, setSignerId] = useState<string>('signerA');
  const [consentGiven, setConsentGiven] = useState<boolean>(false);
  const [consentError, setConsentError] = useState<string | undefined>(undefined);

  const [modelReady, setModelReady] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [cameraNonce, setCameraNonce] = useState(0);
  const [phase, setPhase] = useState<RecordPhase>('idle');
  const [countdownNum, setCountdownNum] = useState<number>(3);
  const [capturedCount, setCapturedCount] = useState(0);
  const [counts, setCounts] = useState<Record<string, number>>({});
  const [nmmCounts, setNmmCounts] = useState<Record<string, number>>({});
  const [nmmSigners, setNmmSigners] = useState<string[]>([]);
  const [totalSamples, setTotalSamples] = useState(0);
  const [totalNmmSamples, setTotalNmmSamples] = useState(0);
  const [islCounts, setIslCounts] = useState<Record<string, number>>({});
  const [totalIslSamples, setTotalIslSamples] = useState(0);
  const [statusNotice, setStatusNotice] = useState<{ text: string; tone: 'success' | 'info' | 'warning' | 'error' } | null>(null);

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
  const selectedIslLabelRef = useRef(selectedIslLabel);
  selectedIslLabelRef.current = selectedIslLabel;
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
      const [isoRes, nmmRes, islRes] = await Promise.all([
        fetch('/dataset/stats'),
        fetch('/dataset/nmm_stats'),
        fetch('/dataset/isl_stats'),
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
      if (islRes.ok) {
        const data = (await islRes.json()) as {
          counts: Record<string, number>;
          total: number;
        };
        setIslCounts(data.counts ?? {});
        setTotalIslSamples(data.total ?? 0);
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
          setStatusNotice({ text: `Could not save clip: ${await res.text()}`, tone: 'error' });
        } else {
          const data = (await res.json()) as { sign_label: string; label_count: number };
          setStatusNotice({
            text: `Saved ${data.sign_label} clip (#${data.label_count}).`,
            tone: 'success',
          });
          await refreshStats();
        }
      } catch (err) {
        setStatusNotice({
          text: err instanceof Error ? err.message : 'Save error',
          tone: 'error',
        });
      } finally {
        setPhase('idle');
        setCapturedCount(0);
      }
    },
    [refreshStats]
  );

  const submitIslClip = useCallback(
    async (frames: number[][]) => {
      setPhase('saving');
      try {
        const res = await fetch('/dataset/save_isl', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            sign_label: selectedIslLabelRef.current,
            signer_id: signerIdRef.current.trim() || 'signerA',
            frames,
          }),
        });
        if (!res.ok) {
          setStatusNotice({ text: `Could not save ISL clip: ${await res.text()}`, tone: 'error' });
        } else {
          const data = (await res.json()) as {
            sign_label: string;
            num_frames: number;
            label_count: number;
          };
          setStatusNotice({
            text: `Saved ISL ${data.sign_label} clip (${data.num_frames} frames, #${data.label_count}).`,
            tone: 'success',
          });
          await refreshStats();
        }
      } catch (err) {
        setStatusNotice({
          text: err instanceof Error ? err.message : 'Save error',
          tone: 'error',
        });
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
          setStatusNotice({ text: `Could not save clip: ${await res.text()}`, tone: 'error' });
        } else {
          const data = (await res.json()) as {
            condition: string;
            phrase_id: string;
            num_frames: number;
            condition_count: number;
          };
          setStatusNotice({
            text: `Saved ${data.condition} clip (${data.phrase_id}, ${data.num_frames} frames, total #${data.condition_count}).`,
            tone: 'success',
          });
          await refreshStats();
        }
      } catch (err) {
        setStatusNotice({
          text: err instanceof Error ? err.message : 'Save error',
          tone: 'error',
        });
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
      setStatusNotice({
        text: 'Calibration did not see your face clearly. Look straight at the camera in soft light and try again.',
        tone: 'warning',
      });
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
    setStatusNotice({
      text: `Neutral baseline saved from ${valid.length} frames for ${signerIdRef.current}.`,
      tone: 'success',
    });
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
        setCameraError(null);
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
            } else if (modeRef.current === 'isl') {
              // Basic ISL mode records the 144-d hand+pose vector (no face channel).
              recordedFramesRef.current.push(res.features.slice(0, FEATURE_DIM_NO_FACE));
              const count = recordedFramesRef.current.length;
              setCapturedCount(count);
              if (count >= TARGET_FRAMES) {
                const clip = recordedFramesRef.current.slice(0, TARGET_FRAMES);
                recordedFramesRef.current = [];
                phaseRef.current = 'saving';
                void submitIslClip(clip);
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
          setCameraError(err instanceof Error ? err.message : 'Camera access error');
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
  }, [finishCalibration, submitIsoClip, submitNmmClip, submitIslClip, cameraNonce]);

  const startCalibration = () => {
    if (!modelReady || phase !== 'idle') return;
    calibFramesRef.current = [];
    setCapturedCount(0);
    setStatusNotice({
      text: 'Relax your face and look straight at the camera for 3 seconds.',
      tone: 'info',
    });
    setPhase('calibrating');
  };

  const startRecording = () => {
    if (!modelReady || phase !== 'idle') return;
    if (mode === 'nmm' && !consentGiven) {
      setConsentError('Please confirm signer consent before recording expression clips.');
      return;
    }
    setConsentError(undefined);
    recordedFramesRef.current = [];
    recordedNmmRef.current = [];
    setCapturedCount(0);
    setStatusNotice(null);
    setCountdownNum(3);
    setPhase('countdown');

    window.setTimeout(() => setCountdownNum(2), 340);
    window.setTimeout(() => setCountdownNum(1), 680);
    window.setTimeout(() => setPhase('recording'), 1000);
  };

  const stopNmmRecording = () => {
    if (phase !== 'recording' || mode !== 'nmm') return;
    const clip = recordedNmmRef.current.slice();
    recordedNmmRef.current = [];
    if (clip.length < 5) {
      setPhase('idle');
      setCapturedCount(0);
      setStatusNotice({
        text: 'Clip was too short (under 5 frames) and was discarded.',
        tone: 'warning',
      });
      return;
    }
    void submitNmmClip(clip);
  };

  const activePhrase = phrases.find((p) => p.id === selectedPhraseId) ?? phrases[0];

  const tileState: VideoTileState = cameraError
    ? isPermissionError(cameraError)
      ? 'permission_denied'
      : 'error'
    : modelReady
      ? 'ready'
      : 'loading';

  const shellTone: StatusChipTone = cameraError
    ? 'error'
    : phase === 'recording'
      ? 'warning'
      : modelReady
        ? 'connected'
        : 'connecting';

  const shellLabel = cameraError
    ? 'Camera error'
    : phase === 'recording'
      ? 'Recording'
      : phase === 'calibrating'
        ? 'Calibrating'
        : phase === 'saving'
          ? 'Saving clip…'
          : modelReady
            ? 'Recorder ready'
            : 'Preparing camera…';

  return (
    <AppShell
      role="Recorder"
      layout="cockpit"
      connectionTone={shellTone}
      connectionLabel={shellLabel}
      headerActions={
        <Button
          variant="ghost"
          icon={<ArrowLeft size={16} />}
          onClick={() => navigate('/')}
        >
          Home
        </Button>
      }
    >
      <div className="ui-cockpit ui-cockpit--record">
        {/* Left Stage: Studio Camera Monitor */}
        <div className="ui-cockpit__stage">
          <Card
            padding="md"
            title="Camera & Signing Frame"
            subtitle="Stores numeric body and expression measurements only—never video or photos."
            actions={
              <StatusChip
                tone={modelReady ? 'connected' : 'connecting'}
                label={modelReady ? 'Tracking ready' : 'Loading tracking…'}
              />
            }
          >
            <VideoTile
              label="Signer Camera"
              state={tileState}
              errorDetail={cameraError ?? undefined}
              onRetry={() => setCameraNonce((n) => n + 1)}
              framingGuide={tileState === 'ready' && phase === 'idle'}
              recording={phase === 'recording'}
              overlayTopRight={
                <Badge
                  tone={
                    phase === 'recording'
                      ? 'danger'
                      : phase === 'calibrating'
                        ? 'info'
                        : 'neutral'
                  }
                >
                  <span className="mono-value">State: {phase}</span>
                </Badge>
              }
              overlayBottom={
                phase === 'calibrating' ? (
                  <div
                    style={{
                      width: '100%',
                      padding: 'var(--space-2) var(--space-3)',
                      borderRadius: 'var(--radius-inner)',
                      backgroundColor: 'var(--video-overlay-bg)',
                      color: 'var(--video-fg)',
                      fontWeight: 600,
                      textAlign: 'center',
                    }}
                  >
                    Look straight at the camera:{' '}
                    <span className="mono-value">
                      {capturedCount} / {CALIB_FRAMES}
                    </span>
                  </div>
                ) : phase === 'recording' ? (
                  <div
                    style={{
                      width: '100%',
                      padding: 'var(--space-2) var(--space-3)',
                      borderRadius: 'var(--radius-inner)',
                      backgroundColor: 'var(--status-danger-fill)',
                      color: 'var(--on-status-danger-fill)',
                      fontWeight: 700,
                      textAlign: 'center',
                    }}
                  >
                    REC • {mode === 'nmm' ? `${activePhrase.id} (${nmmCondition})` : selectedLabel}:{' '}
                    <span className="mono-value">{capturedCount} frames</span>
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

              {phase === 'countdown' && (
                <div className="ui-record-countdown" role="status" aria-live="polite">
                  <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 'var(--space-2)' }}>
                    <span>{countdownNum}</span>
                    <span style={{ fontSize: 'var(--text-base)', fontWeight: 600 }}>
                      Get ready to sign…
                    </span>
                  </div>
                </div>
              )}
            </VideoTile>
          </Card>
        </div>

        {/* Right Stage: 4-Step Progressive Workflow Panel */}
        <aside className="ui-cockpit__rail" aria-label="Recording workflow">
          {statusNotice && (
            <Toast
              tone={statusNotice.tone}
              message={statusNotice.text}
              onDismiss={() => setStatusNotice(null)}
            />
          )}

          {/* Step 1: Signer & Mode */}
          <Card padding="md" title="01. Signer & Mode">
            <InputField
              label="Signer ID"
              value={signerId}
              onChange={(e) => {
                setSignerId(e.target.value);
                setCalibMean(null);
                setCalibStd(null);
              }}
              placeholder="signerA"
              hint="Used to keep each signer's clips grouped cleanly."
            />

            <SegmentedControl
              label="Recording Mode"
              options={MODE_OPTIONS}
              value={mode}
              onChange={setMode}
            />
          </Card>

          {/* Step 2: Phrase & Clip Type */}
          <Card
            padding="md"
            title={
              mode === 'nmm'
                ? '02. Phrase & Expression Type'
                : mode === 'isl'
                  ? '02. Basic ISL Sign Label'
                  : '02. Sign Label'
            }
          >
            {mode === 'nmm' ? (
              <>
                <SelectField
                  label="Clinical Phrase"
                  value={selectedPhraseId}
                  onChange={(e) => setSelectedPhraseId(e.target.value)}
                  options={phrases.map((p) => ({
                    value: p.id,
                    label: `${p.id}: [${p.glosses.join(' ')}] — ${p.english}`,
                  }))}
                />

                <SelectField
                  label="Clip Expression Type"
                  value={nmmCondition}
                  onChange={(e) => setNmmCondition(e.target.value as NmmCondition)}
                  options={NMM_CONDITIONS.map((c) => ({
                    value: c.key,
                    label: `${c.label} (${nmmCounts[c.key] ?? 0} clips) — ${c.hint}`,
                  }))}
                />
              </>
            ) : mode === 'isl' ? (
              <>
                <SelectField
                  label="Basic ISL Sign"
                  value={selectedIslLabel}
                  onChange={(e) => setSelectedIslLabel(e.target.value)}
                  options={ISL_TARGET_LABELS.map((lbl) => ({
                    value: lbl,
                    label: `${lbl} (${islCounts[lbl] ?? 0} clips)`,
                  }))}
                />
                <p style={{ fontSize: 'var(--text-xs)', color: 'var(--ink-tertiary)' }}>
                  Records a 144-d hand + upper-body sequence (no face). Sign the gesture naturally
                  for ~2s. Record 10-20 clips per sign, from more than one signer if possible.
                </p>
              </>
            ) : (
              <SelectField
                label="Sign Label"
                value={selectedLabel}
                onChange={(e) => setSelectedLabel(e.target.value)}
                options={labels.map((lbl) => ({
                  value: lbl,
                  label: `${lbl} (${counts[lbl] ?? 0} clips)`,
                }))}
              />
            )}
          </Card>

          {/* Step 3: Consent & Baseline (NMM mode) */}
          {mode === 'nmm' && (
            <Card
              padding="md"
              state={!consentGiven ? 'selected' : 'default'}
              title="03. Baseline & Signer Consent"
            >
              <Button
                variant="secondary"
                disabled={!modelReady || phase !== 'idle'}
                onClick={startCalibration}
                icon={calibMean ? <CheckCircle2 size={16} /> : <Smile size={16} />}
              >
                {calibMean
                  ? 'Neutral Baseline Saved (Recalibrate 3s)'
                  : 'Calibrate Neutral Baseline (3s)'}
              </Button>

              <CheckboxField
                label="I consent to storing numeric facial expression and head-pose measurements (no video or photos) for research evaluation."
                checked={consentGiven}
                error={consentError}
                onChange={(e) => {
                  setConsentGiven(e.target.checked);
                  if (e.target.checked) setConsentError(undefined);
                }}
              />
            </Card>
          )}

          {/* Step 4: Record & Saved Clips */}
          <Card
            padding="md"
            state={mode !== 'nmm' || consentGiven ? 'selected' : 'default'}
            title={mode === 'nmm' ? '04. Record & Saved Clips' : '03. Record & Saved Clips'}
          >
            {mode === 'nmm' ? (
              phase === 'recording' ? (
                <Button
                  variant="danger"
                  size="lg"
                  onClick={stopNmmRecording}
                  icon={<Square size={18} />}
                >
                  Stop &amp; Save Clip ({capturedCount} frames)
                </Button>
              ) : (
                <Button
                  variant="primary"
                  size="lg"
                  loading={phase === 'saving'}
                  disabled={!modelReady || phase !== 'idle' || !consentGiven}
                  onClick={startRecording}
                  icon={<Circle size={18} />}
                >
                  {phase === 'countdown'
                    ? `Starting in ${countdownNum}…`
                    : phase === 'saving'
                      ? 'Saving clip…'
                      : 'Start Recording (up to 6s)'}
                </Button>
              )
            ) : (
              <Button
                variant={phase === 'recording' ? 'danger' : 'primary'}
                size="lg"
                loading={phase === 'saving'}
                disabled={!modelReady || phase !== 'idle'}
                onClick={startRecording}
                icon={phase === 'recording' ? <Square size={18} /> : <Circle size={18} />}
              >
                {phase === 'idle'
                  ? mode === 'isl'
                    ? 'Record ~2s Sign Clip (30 frames)'
                    : 'Record 2s Clip (30 frames)'
                  : phase === 'countdown'
                    ? `Starting in ${countdownNum}…`
                    : phase === 'recording'
                      ? `Recording (${capturedCount}/30)…`
                      : 'Saving clip…'}
              </Button>
            )}

            <div
              style={{
                paddingTop: 'var(--space-3)',
                borderTop: '1px solid var(--border-subtle)',
                display: 'flex',
                flexDirection: 'column',
                gap: 'var(--space-2)',
              }}
            >
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 'var(--space-2)',
                  flexWrap: 'wrap',
                  fontSize: 'var(--text-sm)',
                  fontWeight: 600,
                }}
              >
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 'var(--space-2)' }}>
                  <Database size={16} aria-hidden="true" />
                  <span>
                    {mode === 'nmm'
                      ? 'Saved Expression Clips'
                      : mode === 'isl'
                        ? 'Saved Basic ISL Clips'
                        : 'Saved Single-Sign Clips'}
                  </span>
                </span>
                <span className="mono-value tabular-nums">
                  {mode === 'nmm'
                    ? totalNmmSamples
                    : mode === 'isl'
                      ? totalIslSamples
                      : totalSamples}{' '}
                  total
                </span>
              </div>

              {mode === 'nmm' && (
                <>
                  <p style={{ fontSize: 'var(--text-xs)', color: 'var(--ink-tertiary)' }}>
                    Signers: {nmmSigners.join(', ') || 'None yet'}
                  </p>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 'var(--space-2)' }}>
                    {NMM_CONDITIONS.map((c) => (
                      <Badge key={c.key} tone="neutral">
                        <span className="mono-value tabular-nums">
                          {c.key}: {nmmCounts[c.key] ?? 0}
                        </span>
                      </Badge>
                    ))}
                  </div>
                </>
              )}

              {mode === 'isl' && (
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 'var(--space-2)' }}>
                  {ISL_TARGET_LABELS.map((lbl) => (
                    <Badge key={lbl} tone={lbl === selectedIslLabel ? 'info' : 'neutral'}>
                      <span className="mono-value tabular-nums">
                        {lbl}: {islCounts[lbl] ?? 0}
                      </span>
                    </Badge>
                  ))}
                </div>
              )}
            </div>
          </Card>
        </aside>
      </div>
    </AppShell>
  );
}
