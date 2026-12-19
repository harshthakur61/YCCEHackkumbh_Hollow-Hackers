import { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  HelpCircle,
  MessageCircle,
  Mic,
  MicOff,
  RotateCcw,
  Volume2,
  VolumeX,
} from 'lucide-react';
import {
  IslPredictionPayload,
  NmmTag,
  NmmTagType,
} from '../services/inferenceWs';
import { speakClinicalText } from '../services/speech';
import { Badge, Button, Card, StatusChip, Toast, type BadgeTone } from './ui';

interface DoctorPanelProps {
  activeGlosses: string[];
  latestPrediction: IslPredictionPayload | null;
  history: IslPredictionPayload[];
  ttsEnabled: boolean;
  onToggleTts: () => void;
  onConfirmPrediction: (prediction: IslPredictionPayload) => void;
  onRequestRepeat: (prediction: IslPredictionPayload) => void;
  sttListening: boolean;
  sttSupported: boolean;
  sttError: string | null;
  doctorTranscript: string;
  onToggleStt: () => void;
}

const NMM_LABELS: Record<NmmTagType, string> = {
  yn_question: 'Question',
  wh_question: 'Question',
  negation: 'Negation',
  emphasis: 'Emphasis',
  affirmation: 'Affirmation',
};

function formatTime(ts: number): string {
  try {
    return new Date(ts).toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  } catch {
    return '';
  }
}

function nmmBadgeTone(tag: NmmTag): BadgeTone {
  if (tag.possible) return 'warning';
  if (tag.type === 'negation') return 'danger';
  if (tag.type === 'affirmation') return 'success';
  return 'info';
}

export function DoctorPanel({
  activeGlosses,
  latestPrediction,
  history,
  ttsEnabled,
  onToggleTts,
  onConfirmPrediction,
  onRequestRepeat,
  sttListening,
  sttSupported,
  sttError,
  doctorTranscript,
  onToggleStt,
}: DoctorPanelProps) {
  const [confirmedTimestamps, setConfirmedTimestamps] = useState<Record<number, boolean>>({});
  const [repeatSentTimestamp, setRepeatSentTimestamp] = useState<number | null>(null);

  const needsSafetyConfirmation = (pred: IslPredictionPayload): boolean => {
    const hasPossibleNmm = Boolean(pred.nmm?.some((t) => t.possible));
    return (
      pred.confidence < 0.45 ||
      pred.status === 'needs_confirmation' ||
      pred.status === 'unknown' ||
      hasPossibleNmm
    );
  };

  const statusBadgeFor = (pred: IslPredictionPayload) => {
    const confirmed =
      pred.status === 'confirmed_auto' || Boolean(confirmedTimestamps[pred.timestamp]);
    if (confirmed && !pred.nmm?.some((t) => t.possible)) {
      return {
        tone: 'success' as const,
        icon: <CheckCircle2 size={14} />,
        label: 'Confirmed',
      };
    }
    if (pred.confidence < 0.45 || pred.status === 'unknown' || pred.nmm?.some((t) => t.possible)) {
      return {
        tone: 'warning' as const,
        icon: <AlertTriangle size={14} />,
        label: 'Please confirm',
      };
    }
    return {
      tone: 'warning' as const,
      icon: <HelpCircle size={14} />,
      label: 'Needs review',
    };
  };

  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: 'var(--space-3)',
        height: '100%',
      }}
    >
      {/* Zone 1 & 2: Patient Said (Live Transcript, Safety Gate & History) */}
      <Card
        spotlight
        padding="md"
        title="Patient Said"
        subtitle="Live translated phrases from the patient's signing."
        actions={
          <Button
            variant="secondary"
            aria-pressed={ttsEnabled}
            onClick={onToggleTts}
            icon={ttsEnabled ? <Volume2 size={16} /> : <VolumeX size={16} />}
          >
            {ttsEnabled ? 'Voice Readout On' : 'Voice Muted'}
          </Button>
        }
      >
        {latestPrediction?.face_quality === 'unavailable' && (
          <Toast
            tone="neutral"
            message="Facial expressions are not being read right now."
          />
        )}

        {/* Active signing stream (tactile gloss tokens) */}
        <div
          style={{
            padding: 'var(--space-3)',
            borderRadius: 'var(--radius-inner)',
            backgroundColor: 'var(--surface-2)',
            border: '1px solid var(--border-subtle)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 'var(--space-2)',
            flexWrap: 'wrap',
          }}
        >
          <span style={{ fontSize: 'var(--text-xs)', color: 'var(--ink-secondary)', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
            Signing now
          </span>
          {activeGlosses.length > 0 ? (
            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-1)', flexWrap: 'wrap' }}>
              {activeGlosses.map((g, idx) => (
                <Badge key={`${g}-${idx}`} tone="info">
                  <span className="mono-value">{g}</span>
                </Badge>
              ))}
            </div>
          ) : (
            <span style={{ fontSize: 'var(--text-sm)', color: 'var(--ink-tertiary)' }}>
              Waiting for patient signs…
            </span>
          )}
        </div>

        {/* Latest Prediction / Safety Confirmation Card */}
        {latestPrediction ? (
          (() => {
            const isConfirmed =
              (latestPrediction.status === 'confirmed_auto' &&
                !latestPrediction.nmm?.some((t) => t.possible)) ||
              Boolean(confirmedTimestamps[latestPrediction.timestamp]);
            const showSafetyGate = needsSafetyConfirmation(latestPrediction) && !isConfirmed;
            const badge = statusBadgeFor(latestPrediction);
            const confPct = Math.round(latestPrediction.confidence * 100);
            const fillClass =
              confPct >= 80
                ? 'ui-confidence-fill--high'
                : confPct >= 45
                  ? 'ui-confidence-fill--mid'
                  : 'ui-confidence-fill--low';

            return (
              <div
                className={showSafetyGate ? 'ui-safety-alert' : undefined}
                style={
                  showSafetyGate
                    ? undefined
                    : {
                        padding: 'var(--space-4)',
                        borderRadius: 'var(--radius-control)',
                        backgroundColor: 'var(--surface-2)',
                        border: '1px solid var(--border-subtle)',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: 'var(--space-3)',
                      }
                }
              >
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 'var(--space-2)',
                    flexWrap: 'wrap',
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)', flexWrap: 'wrap' }}>
                    <Badge tone={badge.tone} icon={badge.icon}>
                      {badge.label}
                    </Badge>
                    {latestPrediction.nmm?.map((tag, idx) => (
                      <Badge key={`${tag.type}-${idx}`} tone={nmmBadgeTone(tag)}>
                        {NMM_LABELS[tag.type]}
                        {tag.possible ? ' (possible)' : ''}
                      </Badge>
                    ))}
                  </div>
                  <span className="mono-value" style={{ fontSize: 'var(--text-xs)', color: 'var(--ink-tertiary)' }}>
                    {formatTime(latestPrediction.timestamp)} • Delay: {latestPrediction.latency_ms} ms
                  </span>
                </div>

                <p
                  className="break-ui"
                  style={{
                    fontSize: 'var(--text-xl)',
                    fontWeight: 700,
                    lineHeight: 'var(--leading-snug)',
                    color: showSafetyGate ? 'var(--status-warning-ink)' : 'var(--ink-primary)',
                  }}
                >
                  {latestPrediction.sentence}
                </p>

                {/* Confidence meter + raw sign chips */}
                <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-1)' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 'var(--text-xs)' }}>
                    <span style={{ fontWeight: 600 }}>Confidence</span>
                    <span className="mono-value" style={{ fontWeight: 600 }}>{confPct}%</span>
                  </div>
                  <div className="ui-confidence-track" aria-hidden="true">
                    <div className={`ui-confidence-fill ${fillClass}`} style={{ width: `${Math.min(100, Math.max(0, confPct))}%` }} />
                  </div>
                </div>

                <div
                  className="mono-value break-ui"
                  style={{
                    fontSize: 'var(--text-xs)',
                    color: showSafetyGate ? 'var(--status-warning-ink)' : 'var(--ink-secondary)',
                  }}
                >
                  Recognized sign:{' '}
                  <span style={{ fontWeight: 700 }}>
                    {latestPrediction.sign ??
                      latestPrediction.glosses[latestPrediction.glosses.length - 1] ??
                      '—'}
                  </span>
                  {' · '}Sequence: {latestPrediction.glosses.join(' · ')}
                  {latestPrediction.model ? ` · Model: ${latestPrediction.model}` : ''}
                </div>

                {latestPrediction.status !== 'confirmed_auto' &&
                  (latestPrediction.top3?.length ?? 0) > 1 && (
                    <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 'var(--space-1)' }}>
                      <span style={{ fontSize: 'var(--text-xs)', fontWeight: 600, color: 'var(--ink-secondary)' }}>
                        Top-3:
                      </span>
                      {latestPrediction.top3!.slice(0, 3).map((p) => (
                        <Badge key={p.sign} tone="neutral">
                          <span className="mono-value">
                            {p.sign} {Math.round(p.confidence * 100)}%
                          </span>
                        </Badge>
                      ))}
                    </div>
                  )}

                {showSafetyGate && (
                  <div
                    style={{
                      display: 'flex',
                      flexWrap: 'wrap',
                      gap: 'var(--space-2)',
                      paddingTop: 'var(--space-1)',
                    }}
                  >
                    <Button
                      variant="primary"
                      onClick={() => {
                        setConfirmedTimestamps((prev) => ({
                          ...prev,
                          [latestPrediction.timestamp]: true,
                        }));
                        onConfirmPrediction(latestPrediction);
                        speakClinicalText(latestPrediction.sentence);
                      }}
                      icon={<CheckCircle2 size={16} />}
                    >
                      Confirm
                    </Button>
                    <Button
                      variant="warning"
                      onClick={() => {
                        setRepeatSentTimestamp(latestPrediction.timestamp);
                        onRequestRepeat(latestPrediction);
                      }}
                      icon={<RotateCcw size={16} />}
                    >
                      {repeatSentTimestamp === latestPrediction.timestamp
                        ? 'Repeat requested'
                        : 'Ask patient to repeat'}
                    </Button>
                  </div>
                )}
              </div>
            );
          })()
        ) : (
          <div
            style={{
              padding: 'var(--space-4)',
              borderRadius: 'var(--radius-inner)',
              backgroundColor: 'var(--surface-2)',
              border: '1px dashed var(--border-strong)',
              color: 'var(--ink-secondary)',
              fontSize: 'var(--text-sm)',
            }}
          >
            No completed patient phrases yet. Phrases will appear here as the patient signs.
          </div>
        )}

        {/* Scroll-safe timestamped transcript history (AI-07) */}
        {history.length > 1 && (
          <div
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: 'var(--space-2)',
              maxHeight: '180px',
              overflowY: 'auto',
              paddingRight: 'var(--space-1)',
            }}
          >
            <span
              style={{
                fontSize: 'var(--text-xs)',
                fontWeight: 600,
                color: 'var(--ink-tertiary)',
                textTransform: 'uppercase',
                letterSpacing: '0.04em',
              }}
            >
              Earlier in this consultation
            </span>
            {history.slice(1, 10).map((item) => (
              <div
                key={item.timestamp}
                style={{
                  padding: 'var(--space-2) var(--space-3)',
                  borderRadius: 'var(--radius-inner)',
                  backgroundColor: 'var(--surface-2)',
                  border: '1px solid var(--border-subtle)',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'baseline',
                  gap: 'var(--space-2)',
                }}
              >
                <span className="break-ui" style={{ fontSize: 'var(--text-sm)', color: 'var(--ink-primary)' }}>
                  {item.sentence}
                </span>
                <span className="mono-value" style={{ fontSize: 'var(--text-xs)', color: 'var(--ink-tertiary)', flexShrink: 0 }}>
                  {formatTime(item.timestamp)}
                </span>
              </div>
            ))}
          </div>
        )}
      </Card>

      {/* Right Card: Doctor Speech -> Patient Captions & Sign Playback */}
      <Card
        spotlight
        padding="md"
        title={
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 'var(--space-2)' }}>
            <MessageCircle size={18} aria-hidden="true" />
            <span>Your Speech to Patient Captions</span>
          </span>
        }
        subtitle="Speak naturally to send live high-contrast captions and sign playback to the patient."
        actions={
          <StatusChip
            tone={!sttSupported ? 'error' : sttListening ? 'connected' : 'neutral'}
            label={!sttSupported ? 'Speech unsupported' : sttListening ? 'Listening' : 'Mic idle'}
          />
        }
      >
        {!sttSupported && (
          <Toast
            tone="warning"
            message="Live speech captions require Google Chrome or a browser with Web Speech support."
          />
        )}

        {sttError && (
          <Toast
            tone="error"
            message={sttError}
          />
        )}

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 'var(--space-2)' }}>
          <Button
            variant={sttListening ? 'danger' : 'primary'}
            size="lg"
            disabled={!sttSupported}
            onClick={onToggleStt}
            icon={sttListening ? <MicOff size={18} /> : <Mic size={18} />}
          >
            {sttListening ? 'Stop Live Captions' : 'Start Live Captions'}
          </Button>
        </div>

        <div
          aria-live="polite"
          className="break-ui"
          style={{
            minHeight: '120px',
            padding: 'var(--space-4)',
            borderRadius: 'var(--radius-inner)',
            backgroundColor: 'var(--surface-2)',
            border: '1px solid var(--border-subtle)',
            fontSize: 'var(--text-base)',
            lineHeight: 'var(--leading-normal)',
            color: doctorTranscript ? 'var(--ink-primary)' : 'var(--ink-tertiary)',
          }}
        >
          {doctorTranscript ||
            'Select "Start Live Captions" and speak naturally. Your words will appear on the patient’s screen.'}
        </div>
      </Card>
    </div>
  );
}
