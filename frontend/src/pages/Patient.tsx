import { useEffect, useRef, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { ArrowLeft } from 'lucide-react';
import { CaptionPanel } from '../components/CaptionPanel';
import { PatientCamera } from '../components/PatientCamera';
import { SignPlayback } from '../components/SignPlayback';
import { Badge, Button, Card, Toast, AppShell, type StatusChipTone } from '../components/ui';
import { VideoCall } from '../components/VideoCall';
import {
  InferenceMessage,
  InferenceWsClient,
  InferenceWsStatus,
  IslPredictionPayload,
  PredictionStatus,
} from '../services/inferenceWs';

const PREDICTION_STATUS_META: Record<
  PredictionStatus,
  { label: string; tone: 'success' | 'warning' | 'danger' }
> = {
  confirmed_auto: { label: 'Confirmed', tone: 'success' },
  needs_confirmation: { label: 'Needs doctor confirmation', tone: 'warning' },
  unknown: { label: 'Unclear — please repeat', tone: 'danger' },
};

const REC_STATE_LABEL: Record<string, string> = {
  no_sign: 'Waiting for a sign',
  signing: 'Sign detected — keep going',
  phrase_ready: 'Sign captured',
};

export function Patient() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const roomId = searchParams.get('room')?.trim() || 'room-01';

  const clientRef = useRef<InferenceWsClient | null>(null);
  const [inferenceStatus, setInferenceStatus] = useState<InferenceWsStatus>('disconnected');
  const [activeGlosses, setActiveGlosses] = useState<string[]>([]);
  const [latestPrediction, setLatestPrediction] = useState<IslPredictionPayload | null>(null);
  const [recState, setRecState] = useState<string>('no_sign');
  const [doctorNotice, setDoctorNotice] = useState<{ text: string; tone: 'warning' | 'success' } | null>(null);
  const [interimCaption, setInterimCaption] = useState('');
  const [finalCaption, setFinalCaption] = useState('');
  const [p2dLatencyMs, setP2dLatencyMs] = useState<number | null>(null);
  const [d2pLatencyMs, setD2pLatencyMs] = useState<number | null>(null);
  const [inferenceMs, setInferenceMs] = useState<number | null>(null);

  useEffect(() => {
    const client = new InferenceWsClient({
      roomId,
      role: 'patient',
      onStatusChange: setInferenceStatus,
      onMessage: (msg: InferenceMessage) => {
        if (msg.type === 'landmark_ack') {
          setActiveGlosses(msg.active_glosses);
          setRecState(msg.state);
          if (msg.inference_ms > 0) setInferenceMs(msg.inference_ms);
        } else if (msg.type === 'isl_prediction') {
          setLatestPrediction(msg);
          setP2dLatencyMs(msg.latency_ms);
          setDoctorNotice(null);
        } else if (msg.type === 'prediction_feedback') {
          if (msg.action === 'repeat_requested') {
            setDoctorNotice({
              text: 'Your doctor asked you to repeat your last sign.',
              tone: 'warning',
            });
          } else if (msg.action === 'confirmed') {
            setDoctorNotice({
              text: 'Your doctor confirmed your message.',
              tone: 'success',
            });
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
      <Badge tone={recState === 'no_sign' ? 'neutral' : 'info'}>
        ISL: {REC_STATE_LABEL[recState] ?? recState}
      </Badge>
      <Badge tone="info">
        <span className="mono-value">
          Processing: {inferenceMs !== null ? `${inferenceMs} ms` : '—'}
        </span>
      </Badge>
      <Badge tone="neutral">
        <span className="mono-value">
          Sign to doctor: {p2dLatencyMs !== null ? `${p2dLatencyMs} ms` : '—'}
        </span>
      </Badge>
      <Badge tone="neutral">
        <span className="mono-value">
          Doctor to captions: {d2pLatencyMs !== null ? `${d2pLatencyMs} ms` : '—'}
        </span>
      </Badge>
      <Badge tone="neutral">
        <span className="break-ui">
          Active signs: {activeGlosses.join(' → ') || 'None'}
        </span>
      </Badge>
    </div>
  );

  return (
    <AppShell
      roomId={roomId}
      role="Patient"
      layout="cockpit"
      connectionTone={shellTone}
      connectionLabel={shellLabel}
      headerActions={
        <Button
          variant="ghost"
          icon={<ArrowLeft size={16} />}
          onClick={() => navigate('/')}
        >
          Change Room
        </Button>
      }
    >
      <div className="ui-cockpit ui-cockpit--patient">
        <div className="ui-cockpit__stage">
          <VideoCall
            roomId={roomId}
            role="patient"
            latencyBar={latencyBar}
            renderLocalVideo={(stream, tileState, errorDetail, onRetry) => (
              <PatientCamera
                localStream={stream}
                inferenceClient={clientRef.current}
                inferenceStatus={inferenceStatus}
                tileState={tileState}
                errorDetail={errorDetail}
                onRetryCamera={onRetry}
              />
            )}
          />
        </div>

        <aside className="ui-cockpit__rail" aria-label="Doctor captions and sign translation">
          <CaptionPanel
            interimText={interimCaption}
            finalText={finalCaption}
            d2pLatencyMs={d2pLatencyMs}
          />

          {doctorNotice && (
            <Toast
              tone={doctorNotice.tone}
              message={doctorNotice.text}
              onDismiss={() => setDoctorNotice(null)}
            />
          )}

          {latestPrediction && (() => {
            const statusMeta = PREDICTION_STATUS_META[latestPrediction.status];
            const confPct = Math.round(latestPrediction.confidence * 100);
            const recognizedSign =
              latestPrediction.sign ??
              latestPrediction.glosses[latestPrediction.glosses.length - 1] ??
              '—';
            const showTop3 =
              latestPrediction.status !== 'confirmed_auto' &&
              (latestPrediction.top3?.length ?? 0) > 1;
            return (
              <Card padding="md" state="selected">
                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 'var(--space-2)',
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)', flexWrap: 'wrap' }}>
                    <Badge tone={statusMeta.tone}>{statusMeta.label}</Badge>
                    <Badge tone="neutral">
                      <span className="mono-value">Confidence: {confPct}%</span>
                    </Badge>
                    <Badge tone="neutral">
                      <span className="mono-value">{latestPrediction.latency_ms} ms</span>
                    </Badge>
                  </div>
                  <span className="mono-value" style={{ fontSize: 'var(--text-xs)', color: 'var(--ink-tertiary)' }}>
                    {new Date(latestPrediction.timestamp).toLocaleTimeString()}
                  </span>
                </div>

                <p
                  className="break-ui"
                  style={{ marginTop: 'var(--space-2)', fontSize: 'var(--text-sm)', color: 'var(--ink-tertiary)' }}
                >
                  Recognized sign:{' '}
                  <span className="mono-value" style={{ color: 'var(--ink-primary)', fontWeight: 700 }}>
                    {recognizedSign}
                  </span>
                  {latestPrediction.glosses.length > 1
                    ? ` (sequence: ${latestPrediction.glosses.join(' · ')})`
                    : ''}
                </p>

                <p className="break-ui" style={{ fontWeight: 600, fontSize: 'var(--text-base)', color: 'var(--ink-primary)' }}>
                  {latestPrediction.sentence}
                </p>

                {showTop3 && (
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 'var(--space-2)', marginTop: 'var(--space-2)' }}>
                    {latestPrediction.top3!.slice(0, 3).map((p) => (
                      <Badge key={p.sign} tone="neutral">
                        <span className="mono-value">
                          {p.sign}: {Math.round(p.confidence * 100)}%
                        </span>
                      </Badge>
                    ))}
                  </div>
                )}

                {latestPrediction.status === 'unknown' && (
                  <p style={{ marginTop: 'var(--space-2)', fontSize: 'var(--text-xs)', color: 'var(--ink-tertiary)' }}>
                    Sign not recognized. Lower your hands, then sign again slowly and clearly.
                  </p>
                )}
              </Card>
            );
          })()}

          <SignPlayback finalDoctorText={finalCaption} />
        </aside>
      </div>
    </AppShell>
  );
}
