import { useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { DoctorPanel } from '../components/DoctorPanel';
import {
  computeLatencySample,
  LatencyOverlay,
  LatencySample,
} from '../components/LatencyOverlay';
import { VideoCall } from '../components/VideoCall';
import {
  FaceQuality,
  InferenceMessage,
  InferenceWsClient,
  InferenceWsStatus,
  IslPredictionPayload,
  LandmarkAckPayload,
  NmmTag,
} from '../services/inferenceWs';
import {
  DoctorSpeechRecognizer,
  isWebSpeechSupported,
  prewarmSpeechSynthesis,
  speakClinicalText,
} from '../services/speech';

export function Doctor() {
  const [searchParams] = useSearchParams();
  const roomId = searchParams.get('room')?.trim() || 'room-01';

  const clientRef = useRef<InferenceWsClient | null>(null);
  const speechRef = useRef<DoctorSpeechRecognizer | null>(null);
  const ttsEnabledRef = useRef(true);

  const [inferenceStatus, setInferenceStatus] = useState<InferenceWsStatus>('disconnected');
  const [activeGlosses, setActiveGlosses] = useState<string[]>([]);
  const [activeNmm, setActiveNmm] = useState<NmmTag[]>([]);
  const [faceQuality, setFaceQuality] = useState<FaceQuality>('uncalibrated');
  const [nmmZScores, setNmmZScores] = useState<LandmarkAckPayload['nmm_zscores']>();
  const [lastFrameNmmMs, setLastFrameNmmMs] = useState<number | null>(null);
  const [history, setHistory] = useState<IslPredictionPayload[]>([]);
  const [ttsEnabled, setTtsEnabled] = useState(true);
  const [sttListening, setSttListening] = useState(false);
  const [sttError, setSttError] = useState<string | null>(null);
  const [doctorTranscript, setDoctorTranscript] = useState('');
  const [p2dLatencyMs, setP2dLatencyMs] = useState<number | null>(null);
  const [latencySamples, setLatencySamples] = useState<LatencySample[]>([]);
  const [showLatencyOverlay, setShowLatencyOverlay] = useState(false);

  ttsEnabledRef.current = ttsEnabled;

  useEffect(() => {
    const unlock = () => prewarmSpeechSynthesis();
    window.addEventListener('pointerdown', unlock, { once: true });
    const onKeyDown = (e: KeyboardEvent) => {
      prewarmSpeechSynthesis();
      const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea') return;
      if (e.key === 'l' || e.key === 'L') {
        setShowLatencyOverlay((v) => !v);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('pointerdown', unlock);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  useEffect(() => {
    const client = new InferenceWsClient({
      roomId,
      role: 'doctor',
      onStatusChange: setInferenceStatus,
      onMessage: (msg: InferenceMessage) => {
        if (msg.type === 'landmark_ack') {
          setActiveGlosses(msg.active_glosses);
          if (msg.active_nmm) setActiveNmm(msg.active_nmm);
          if (msg.face_quality) setFaceQuality(msg.face_quality);
          if (msg.nmm_zscores) setNmmZScores(msg.nmm_zscores);
          if (msg.nmm_ms !== undefined) setLastFrameNmmMs(msg.nmm_ms);
        } else if (msg.type === 'partial_glosses') {
          setActiveGlosses(msg.glosses);
        } else if (msg.type === 'isl_prediction') {
          setActiveGlosses([]);
          setActiveNmm([]);
          if (msg.face_quality) setFaceQuality(msg.face_quality);
          if (msg.timestamps?.t_nmm_ms !== undefined) {
            setLastFrameNmmMs(msg.timestamps.t_nmm_ms);
          }
          const tRecv = Date.now();
          const doctorOffset = client.getClockOffsetMs();
          const baseTimestamps = { ...msg.timestamps, t_recv: tRecv };
          const frameId = msg.frame_id ?? 0;

          setHistory((prev) => [msg, ...prev.slice(0, 19)]);
          const initialSample = computeLatencySample(frameId, baseTimestamps, doctorOffset);
          if (initialSample) {
            setP2dLatencyMs(Math.round(initialSample.totalP2dCorr));
            setLatencySamples((prev) => [...prev.slice(-49), initialSample]);
          } else {
            setP2dLatencyMs(msg.latency_ms);
          }

          const hasPossibleMeaningNmm = Boolean(
            msg.nmm?.some(
              (t) =>
                t.possible &&
                (t.type === 'yn_question' || t.type === 'wh_question' || t.type === 'negation')
            )
          );

          if (
            (msg.status === 'confirmed_auto' ||
              (msg.status === 'needs_confirmation' && !hasPossibleMeaningNmm)) &&
            ttsEnabledRef.current
          ) {
            speakClinicalText(msg.sentence, (tTtsStart) => {
              const ttsSample = computeLatencySample(
                frameId,
                baseTimestamps,
                doctorOffset,
                tTtsStart
              );
              if (ttsSample) {
                setP2dLatencyMs(Math.round(ttsSample.totalP2dCorr));
                setLatencySamples((prev) => [...prev.slice(-49), ttsSample]);
              }
            });
          }
        }
      },
    });
    clientRef.current = client;
    client.connect();

    const speech = new DoctorSpeechRecognizer({
      onTranscript: ({ text, isFinal, speechEndTs }) => {
        setDoctorTranscript(text);
        client.sendDoctorCaption(text, isFinal, speechEndTs);
      },
      onStatusChange: setSttListening,
      onError: setSttError,
    });
    speechRef.current = speech;

    return () => {
      speech.stop();
      client.disconnect();
      clientRef.current = null;
      speechRef.current = null;
    };
  }, [roomId]);

  const handleToggleStt = () => {
    if (!speechRef.current) return;
    if (sttListening) {
      speechRef.current.stop();
    } else {
      setSttError(null);
      speechRef.current.start();
    }
  };

  const latencyBar = (
    <div
      style={{
        display: 'flex',
        flexWrap: 'wrap',
        gap: '16px',
        padding: '8px 14px',
        borderRadius: '10px',
        background: 'rgba(15, 23, 42, 0.7)',
        border: '1px solid rgba(148, 163, 184, 0.15)',
        fontSize: '12px',
        color: '#94a3b8',
      }}
    >
      <span>Inference WS: <strong style={{ color: '#e2e8f0' }}>{inferenceStatus}</strong></span>
      <span>P2D Latency: <strong style={{ color: '#34d399' }}>{p2dLatencyMs !== null ? `${p2dLatencyMs} ms` : '—'}</strong></span>
      <span>STT Engine: <strong style={{ color: '#38bdf8' }}>{sttListening ? 'Listening (en-IN)' : 'Idle'}</strong></span>
      <span style={{ color: '#64748b' }}>Press [L] for per-stage latency overlay</span>
    </div>
  );

  return (
    <main style={{ maxWidth: '1120px', margin: '0 auto', padding: '24px 16px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <header>
        <h1 style={{ fontSize: '22px', fontWeight: 700 }}>
          MED-04 Telehealth — Doctor Console
        </h1>
        <p style={{ color: '#94a3b8', fontSize: '14px', marginTop: '4px' }}>
          Live WebRTC consultation with ISL clinical reconstruction, safety confirmation, TTS, and streaming STT.
        </p>
      </header>

      <DoctorPanel
        activeGlosses={activeGlosses}
        activeNmm={activeNmm}
        faceQuality={faceQuality}
        latestPrediction={history[0] ?? null}
        history={history}
        ttsEnabled={ttsEnabled}
        onToggleTts={() => setTtsEnabled((v) => !v)}
        onConfirmPrediction={(pred) => {
          clientRef.current?.sendPredictionFeedback('confirmed', pred.sentence);
        }}
        onRequestRepeat={(pred) => {
          clientRef.current?.sendPredictionFeedback('repeat_requested', pred.sentence);
        }}
        sttListening={sttListening}
        sttSupported={isWebSpeechSupported()}
        sttError={sttError}
        doctorTranscript={doctorTranscript}
        onToggleStt={handleToggleStt}
      />

      <VideoCall roomId={roomId} role="doctor" latencyBar={latencyBar} />
      <LatencyOverlay
        visible={showLatencyOverlay}
        samples={latencySamples}
        doctorClockOffsetMs={clientRef.current?.getClockOffsetMs() ?? 0}
        nmmZScores={nmmZScores}
        nmmTags={activeNmm.length > 0 ? activeNmm : (history[0]?.nmm ?? [])}
        faceQuality={faceQuality}
        lastFrameNmmMs={lastFrameNmmMs}
        onClose={() => setShowLatencyOverlay(false)}
      />
    </main>
  );
}
