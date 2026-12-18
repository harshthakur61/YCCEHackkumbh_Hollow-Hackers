import { useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { CaptionPanel } from '../components/CaptionPanel';
import { PatientCamera } from '../components/PatientCamera';
import { SignPlayback } from '../components/SignPlayback';
import { VideoCall } from '../components/VideoCall';
import {
  FaceQuality,
  InferenceMessage,
  InferenceWsClient,
  InferenceWsStatus,
  IslPredictionPayload,
} from '../services/inferenceWs';

export function Patient() {
  const [searchParams] = useSearchParams();
  const roomId = searchParams.get('room')?.trim() || 'room-01';

  const clientRef = useRef<InferenceWsClient | null>(null);
  const [inferenceStatus, setInferenceStatus] = useState<InferenceWsStatus>('disconnected');
  const [activeGlosses, setActiveGlosses] = useState<string[]>([]);
  const [latestPrediction, setLatestPrediction] = useState<IslPredictionPayload | null>(null);
  const [doctorNotice, setDoctorNotice] = useState<string | null>(null);
  const [interimCaption, setInterimCaption] = useState('');
  const [finalCaption, setFinalCaption] = useState('');
  const [p2dLatencyMs, setP2dLatencyMs] = useState<number | null>(null);
  const [d2pLatencyMs, setD2pLatencyMs] = useState<number | null>(null);
  const [inferenceMs, setInferenceMs] = useState<number | null>(null);
  const [faceQuality, setFaceQuality] = useState<FaceQuality>('uncalibrated');

  useEffect(() => {
    const client = new InferenceWsClient({
      roomId,
      role: 'patient',
      onStatusChange: setInferenceStatus,
      onMessage: (msg: InferenceMessage) => {
        if (msg.type === 'landmark_ack') {
          setActiveGlosses(msg.active_glosses);
          if (msg.inference_ms > 0) setInferenceMs(msg.inference_ms);
          if (msg.face_quality) setFaceQuality(msg.face_quality);
        } else if (msg.type === 'isl_prediction') {
          setLatestPrediction(msg);
          setP2dLatencyMs(msg.latency_ms);
          if (msg.face_quality) setFaceQuality(msg.face_quality);
          setDoctorNotice(null);
        } else if (msg.type === 'prediction_feedback') {
          if (msg.action === 'repeat_requested') {
            setDoctorNotice('Doctor requested you to repeat your last sign.');
          } else if (msg.action === 'confirmed') {
            setDoctorNotice('Doctor confirmed your message.');
          }
        } else if (msg.type === 'doctor_caption') {
          const patientOffset = client.getClockOffsetMs();
          const doctorOffset = msg.t_doctor_offset_ms ?? patientOffset;
          if (msg.is_final) {
            setFinalCaption(msg.text);
            setInterimCaption('');
          } else {
            setInterimCaption(msg.text);
          }
          requestAnimationFrame(() => {
            const tCaptionShown = Date.now();
            const latency = Math.max(
              0,
              Math.round(tCaptionShown + patientOffset - (msg.speech_end_ts + doctorOffset))
            );
            setD2pLatencyMs(latency);
          });
        }
      },
    });
    clientRef.current = client;
    client.connect();

    return () => {
      client.disconnect();
      clientRef.current = null;
    };
  }, [roomId]);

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
      <span>Model Window: <strong style={{ color: '#38bdf8' }}>{inferenceMs !== null ? `${inferenceMs} ms` : '—'}</strong></span>
      <span>P2D Latency: <strong style={{ color: '#34d399' }}>{p2dLatencyMs !== null ? `${p2dLatencyMs} ms` : '—'}</strong></span>
      <span>D2P Latency: <strong style={{ color: '#facc15' }}>{d2pLatencyMs !== null ? `${d2pLatencyMs} ms` : '—'}</strong></span>
      <span>Active Glosses: <strong style={{ color: '#cbd5e1' }}>{activeGlosses.join(' → ') || 'None'}</strong></span>
    </div>
  );

  return (
    <main style={{ maxWidth: '1120px', margin: '0 auto', padding: '24px 16px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <header>
        <h1 style={{ fontSize: '22px', fontWeight: 700 }}>
          MED-04 Telehealth — Patient Station
        </h1>
        <p style={{ color: '#94a3b8', fontSize: '14px', marginTop: '4px' }}>
          Direct peer-to-peer WebRTC video call with GPU MediaPipe ISL recognition &amp; high-contrast captions.
        </p>
      </header>

      <CaptionPanel
        interimText={interimCaption}
        finalText={finalCaption}
        d2pLatencyMs={d2pLatencyMs}
      />

      {doctorNotice && (
        <div
          style={{
            padding: '12px 16px',
            borderRadius: '10px',
            background: 'rgba(234, 179, 8, 0.15)',
            border: '1px solid rgba(234, 179, 8, 0.45)',
            color: '#fef08a',
            fontWeight: 600,
            fontSize: '14px',
          }}
        >
          {doctorNotice}
        </div>
      )}

      {latestPrediction && (
        <div
          style={{
            padding: '10px 14px',
            borderRadius: '10px',
            background: 'rgba(56, 189, 248, 0.1)',
            border: '1px solid rgba(56, 189, 248, 0.3)',
            fontSize: '13px',
            color: '#e0f2fe',
          }}
        >
          <strong>Sent to Doctor ({latestPrediction.status}):</strong> {latestPrediction.sentence}
        </div>
      )}

      <SignPlayback finalDoctorText={finalCaption} />

      <VideoCall
        roomId={roomId}
        role="patient"
        latencyBar={latencyBar}
        renderLocalVideo={(stream) => (
          <PatientCamera
            localStream={stream}
            inferenceClient={clientRef.current}
            inferenceStatus={inferenceStatus}
            faceQuality={faceQuality}
          />
        )}
      />
    </main>
  );
}
