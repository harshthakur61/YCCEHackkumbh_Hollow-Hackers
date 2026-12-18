import { useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { DoctorPanel } from '../components/DoctorPanel';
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
  const [history, setHistory] = useState<IslPredictionPayload[]>([]);
  const [ttsEnabled, setTtsEnabled] = useState(true);
  const [sttListening, setSttListening] = useState(false);
  const [sttError, setSttError] = useState<string | null>(null);
  const [doctorTranscript, setDoctorTranscript] = useState('');
  const [p2dLatencyMs, setP2dLatencyMs] = useState<number | null>(null);

  ttsEnabledRef.current = ttsEnabled;

  useEffect(() => {
    const client = new InferenceWsClient({
      roomId,
      role: 'doctor',
      onStatusChange: setInferenceStatus,
      onMessage: (msg: InferenceMessage) => {
        if (msg.type === 'landmark_ack') {
          setActiveGlosses(msg.active_glosses);
        } else if (msg.type === 'isl_prediction') {
          setHistory((prev) => [msg, ...prev.slice(0, 19)]);
          setP2dLatencyMs(msg.latency_ms);
          if (
            (msg.status === 'confirmed_auto' || msg.status === 'needs_confirmation') &&
            ttsEnabledRef.current
          ) {
            speakClinicalText(msg.sentence);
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
    </main>
  );
}
