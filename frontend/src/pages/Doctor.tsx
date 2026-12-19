import { useEffect, useRef, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { Activity, ArrowLeft } from 'lucide-react';
import { DoctorPanel } from '../components/DoctorPanel';
import {
  computeLatencySample,
  LatencyOverlay,
  LatencySample,
} from '../components/LatencyOverlay';
import { AppShell, Badge, Button, type StatusChipTone } from '../components/ui';
import { VideoCall } from '../components/VideoCall';
import {
  InferenceMessage,
  InferenceWsClient,
  InferenceWsStatus,
  IslPredictionPayload,
} from '../services/inferenceWs';
import {
  DoctorSpeechRecognizer,
  isWebSpeechSupported,
  prewarmSpeechSynthesis,
  speakClinicalText,
} from '../services/speech';

export function Doctor() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const roomId = searchParams.get('room')?.trim() || 'room-01';

  const clientRef = useRef<InferenceWsClient | null>(null);
  const speechRef = useRef<DoctorSpeechRecognizer | null>(null);
  const ttsEnabledRef = useRef(true);

  const [inferenceStatus, setInferenceStatus] = useState<InferenceWsStatus>('disconnected');
  const [activeGlosses, setActiveGlosses] = useState<string[]>([]);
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
        } else if (msg.type === 'partial_glosses') {
          setActiveGlosses(msg.glosses);
        } else if (msg.type === 'isl_prediction') {
          setActiveGlosses([]);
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

          const hasUncertainNmm = Boolean(msg.nmm?.some((t) => t.possible));
          if (
            (msg.status === 'confirmed_auto' ||
              (msg.status === 'needs_confirmation' && msg.confidence >= 0.45)) &&
            !hasUncertainNmm &&
            ttsEnabledRef.current
          ) {
            speakClinicalText(
              msg.sentence,
              (tTtsStart) => {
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
              },
              false
            );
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

  const shellTone: StatusChipTone =
    inferenceStatus === 'connected'
      ? 'connected'
      : inferenceStatus === 'connecting'
        ? 'connecting'
        : inferenceStatus === 'error'
          ? 'error'
          : 'neutral';

  const shellLabel =
    inferenceStatus === 'connected'
      ? 'Translation ready'
      : inferenceStatus === 'connecting'
        ? 'Connecting translation…'
        : inferenceStatus === 'error'
          ? 'Translation offline'
          : 'Disconnected';

  const latencyBar = (
    <div
      style={{
        display: 'flex',
        flexWrap: 'wrap',
        alignItems: 'center',
        gap: 'var(--space-2)',
      }}
    >
      <Badge tone={inferenceStatus === 'connected' ? 'success' : 'neutral'}>
        Translation link: {inferenceStatus}
      </Badge>
      <Badge tone="info">
        <span className="mono-value">
          Sign to doctor: {p2dLatencyMs !== null ? `${p2dLatencyMs} ms` : '—'}
        </span>
      </Badge>
      <Badge tone={sttListening ? 'success' : 'neutral'}>
        Speech mic: {sttListening ? 'Listening' : 'Idle'}
      </Badge>
    </div>
  );

  return (
    <AppShell
      roomId={roomId}
      role="Doctor"
      layout="cockpit"
      connectionTone={shellTone}
      connectionLabel={shellLabel}
      headerActions={
        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)', flexWrap: 'wrap' }}>
          <Button
            variant="ghost"
            icon={<Activity size={16} />}
            onClick={() => setShowLatencyOverlay((v) => !v)}
            aria-pressed={showLatencyOverlay}
          >
            Timing [L]
          </Button>
          <Button
            variant="ghost"
            icon={<ArrowLeft size={16} />}
            onClick={() => navigate('/')}
          >
            Change Room
          </Button>
        </div>
      }
    >
      <div className="ui-cockpit ui-cockpit--doctor">
        <div className="ui-cockpit__stage">
          <VideoCall roomId={roomId} role="doctor" latencyBar={latencyBar} />
        </div>

        <aside className="ui-cockpit__rail" aria-label="Clinical transcript and speech controls">
          <DoctorPanel
            activeGlosses={activeGlosses}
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
        </aside>
      </div>

      <LatencyOverlay
        visible={showLatencyOverlay}
        samples={latencySamples}
        doctorClockOffsetMs={clientRef.current?.getClockOffsetMs() ?? 0}
        onClose={() => setShowLatencyOverlay(false)}
      />
    </AppShell>
  );
}
