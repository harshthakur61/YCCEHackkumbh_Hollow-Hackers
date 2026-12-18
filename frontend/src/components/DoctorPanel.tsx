import { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  HelpCircle,
  Mic,
  MicOff,
  RotateCcw,
  Volume2,
  VolumeX,
} from 'lucide-react';
import {
  FaceQuality,
  IslPredictionPayload,
  NmmTag,
  NmmTagType,
} from '../services/inferenceWs';
import { speakClinicalText } from '../services/speech';

function nmmBadgeInfo(tag: NmmTag): {
  title: string;
  bg: string;
  border: string;
  color: string;
} {
  const possible = Boolean(tag.possible);
  const labels: Record<NmmTagType, string> = {
    yn_question: possible ? 'Possible question detected' : 'Question detected',
    wh_question: possible ? 'Possible WH-question detected' : 'WH-question detected',
    negation: possible ? 'Possible negation detected' : 'Negation detected',
    emphasis: 'Emphasis detected',
    affirmation: 'Affirmation (nod)',
  };
  if (tag.type === 'negation') {
    return {
      title: labels[tag.type],
      bg: possible ? '#451a03' : '#450a0a',
      border: possible ? '#f59e0b' : '#f87171',
      color: possible ? '#fde68a' : '#fecaca',
    };
  }
  if (tag.type === 'yn_question' || tag.type === 'wh_question') {
    return {
      title: labels[tag.type],
      bg: possible ? '#451a03' : '#082f49',
      border: possible ? '#f59e0b' : '#38bdf8',
      color: possible ? '#fde68a' : '#bae6fd',
    };
  }
  if (tag.type === 'affirmation') {
    return {
      title: labels[tag.type],
      bg: '#052e16',
      border: '#4ade80',
      color: '#bbf7d0',
    };
  }
  return {
    title: labels[tag.type],
    bg: '#1e1b4b',
    border: '#a78bfa',
    color: '#ddd6fe',
  };
}

interface DoctorPanelProps {
  activeGlosses: string[];
  activeNmm?: NmmTag[];
  faceQuality?: FaceQuality;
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

export function DoctorPanel({
  activeGlosses,
  activeNmm = [],
  faceQuality,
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
  const [confirmedTimestamp, setConfirmedTimestamp] = useState<number | null>(null);

  const badgeStyle = (status: IslPredictionPayload['status']) => {
    if (status === 'confirmed_auto') {
      return {
        bg: 'rgba(34, 197, 94, 0.15)',
        border: 'rgba(34, 197, 94, 0.45)',
        color: '#4ade80',
        label: 'Confirmed Auto (>= 0.80)',
      };
    }
    if (status === 'needs_confirmation') {
      return {
        bg: 'rgba(234, 179, 8, 0.15)',
        border: 'rgba(234, 179, 8, 0.45)',
        color: '#facc15',
        label: 'Needs Confirmation (0.45 - 0.79)',
      };
    }
    return {
      bg: 'rgba(239, 68, 68, 0.15)',
      border: 'rgba(239, 68, 68, 0.45)',
      color: '#f87171',
      label: 'Unknown (< 0.45)',
    };
  };

  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '16px' }}>
      {/* Patient ISL -> Clinical English Card */}
      <section
        style={{
          padding: '18px',
          borderRadius: '14px',
          background: 'rgba(15, 23, 42, 0.85)',
          border: '1px solid rgba(148, 163, 184, 0.2)',
          display: 'flex',
          flexDirection: 'column',
          gap: '12px',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <h2 style={{ fontSize: '15px', fontWeight: 700, color: '#e2e8f0' }}>
            Patient ISL Recognition &amp; Safety Gate
          </h2>
          <button
            type="button"
            onClick={onToggleTts}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '6px',
              padding: '5px 10px',
              borderRadius: '8px',
              border: '1px solid rgba(148, 163, 184, 0.25)',
              background: ttsEnabled ? 'rgba(56, 189, 248, 0.15)' : '#1e293b',
              color: ttsEnabled ? '#38bdf8' : '#94a3b8',
              fontSize: '12px',
            }}
          >
            {ttsEnabled ? <Volume2 size={14} /> : <VolumeX size={14} />}
            {ttsEnabled ? 'Auto TTS On' : 'TTS Muted'}
          </button>
        </div>

        {/* Live Gloss Stream + Live Face/NMM Status */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px', fontSize: '12px', color: '#cbd5e1' }}>
          <div>
            Active Gloss Stream:{' '}
            <span style={{ color: '#38bdf8', fontFamily: 'monospace', fontWeight: 600 }}>
              {activeGlosses.length > 0 ? activeGlosses.join(' → ') : 'Waiting for patient signs...'}
            </span>
          </div>
          {faceQuality && faceQuality !== 'ok' && (
            <span
              style={{
                padding: '2px 8px',
                borderRadius: '999px',
                background: faceQuality === 'unavailable' ? '#450a0a' : '#451a03',
                border: faceQuality === 'unavailable' ? '1px solid #f87171' : '1px solid #f59e0b',
                color: faceQuality === 'unavailable' ? '#fecaca' : '#fde68a',
                fontWeight: 600,
              }}
            >
              {faceQuality === 'unavailable'
                ? 'Face unavailable (no NMM tags)'
                : 'Face uncalibrated (recalibrate on Patient)'}
            </span>
          )}
        </div>

        {activeNmm.length > 0 && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
            {activeNmm.map((tag, idx) => {
              const info = nmmBadgeInfo(tag);
              return (
                <span
                  key={`${tag.type}-${idx}`}
                  style={{
                    padding: '3px 8px',
                    borderRadius: '8px',
                    background: info.bg,
                    border: `1px solid ${info.border}`,
                    color: info.color,
                    fontSize: '11px',
                    fontWeight: 700,
                  }}
                >
                  Live NMM: {info.title} ({Math.round(tag.confidence * 100)}%)
                </span>
              );
            })}
          </div>
        )}

        {latestPrediction ? (
          (() => {
            const badge = badgeStyle(latestPrediction.status);
            const hasPossibleMeaningNmm = Boolean(
              latestPrediction.nmm?.some(
                (t) =>
                  t.possible &&
                  (t.type === 'yn_question' || t.type === 'wh_question' || t.type === 'negation')
              )
            );
            const isConfirmed =
              latestPrediction.status === 'confirmed_auto' ||
              confirmedTimestamp === latestPrediction.timestamp;
            const showSafetyControls =
              (latestPrediction.confidence < 0.45 || hasPossibleMeaningNmm) && !isConfirmed;
            const rawGlosses = latestPrediction.raw_glosses ?? latestPrediction.glosses;
            const nmmList = latestPrediction.nmm ?? [];

            return (
              <div
                style={{
                  padding: '14px',
                  borderRadius: '12px',
                  background: badge.bg,
                  border: `1px solid ${badge.border}`,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '10px',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px' }}>
                  <span
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '6px',
                      fontSize: '12px',
                      fontWeight: 700,
                      color: badge.color,
                    }}
                  >
                    {latestPrediction.status === 'confirmed_auto' ? (
                      <CheckCircle2 size={14} />
                    ) : latestPrediction.status === 'needs_confirmation' ? (
                      <AlertTriangle size={14} />
                    ) : (
                      <HelpCircle size={14} />
                    )}
                    {badge.label}
                  </span>
                  <span style={{ fontSize: '12px', color: '#e2e8f0' }}>
                    Conf: {(latestPrediction.confidence * 100).toFixed(0)}% • {latestPrediction.latency_ms} ms
                  </span>
                </div>

                {nmmList.length > 0 && (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                    {nmmList.map((tag, idx) => {
                      const info = nmmBadgeInfo(tag);
                      return (
                        <div
                          key={`${tag.type}-${idx}`}
                          style={{
                            padding: '6px 10px',
                            borderRadius: '8px',
                            background: info.bg,
                            border: `1px solid ${info.border}`,
                            color: info.color,
                            display: 'flex',
                            justifyContent: 'space-between',
                            alignItems: 'center',
                            flexWrap: 'wrap',
                            gap: '8px',
                            fontSize: '12px',
                          }}
                        >
                          <strong>
                            {info.title} ({Math.round(tag.confidence * 100)}%)
                          </strong>
                          <span style={{ fontFamily: 'monospace', color: '#f8fafc' }}>
                            {tag.evidence}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                )}

                <div style={{ fontSize: '19px', fontWeight: 700, color: '#ffffff', lineHeight: 1.4 }}>
                  {latestPrediction.sentence}
                </div>

                {latestPrediction.statement_sentence &&
                  latestPrediction.statement_sentence !== latestPrediction.sentence && (
                    <div style={{ fontSize: '13px', color: '#e2e8f0' }}>
                      Base reading: <strong>{latestPrediction.statement_sentence}</strong>
                    </div>
                  )}

                <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: '8px', fontSize: '12px', color: '#e2e8f0', fontFamily: 'monospace' }}>
                  <span>Glosses: [{rawGlosses.join(', ')}]</span>
                  {latestPrediction.face_quality && (
                    <span>Face: {latestPrediction.face_quality}</span>
                  )}
                </div>

                {showSafetyControls && (
                  <div style={{ display: 'flex', gap: '8px', marginTop: '4px' }}>
                    <button
                      type="button"
                      onClick={() => {
                        setConfirmedTimestamp(latestPrediction.timestamp);
                        onConfirmPrediction(latestPrediction);
                        speakClinicalText(latestPrediction.sentence);
                      }}
                      style={{
                        padding: '7px 12px',
                        borderRadius: '8px',
                        border: 'none',
                        background: '#16a34a',
                        color: '#ffffff',
                        fontSize: '13px',
                        fontWeight: 600,
                      }}
                    >
                      Confirm &amp; Speak
                    </button>
                    <button
                      type="button"
                      onClick={() => onRequestRepeat(latestPrediction)}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '5px',
                        padding: '7px 12px',
                        borderRadius: '8px',
                        border: '1px solid rgba(248, 113, 113, 0.5)',
                        background: 'rgba(239, 68, 68, 0.15)',
                        color: '#fecaca',
                        fontSize: '13px',
                        fontWeight: 600,
                      }}
                    >
                      <RotateCcw size={13} /> Request Repeat
                    </button>
                  </div>
                )}
              </div>
            );
          })()
        ) : (
          <div
            style={{
              padding: '16px',
              borderRadius: '10px',
              background: '#020617',
              color: '#64748b',
              fontSize: '14px',
            }}
          >
            No completed patient sign phrases yet.
          </div>
        )}

        {history.length > 1 && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', maxHeight: '110px', overflowY: 'auto' }}>
            <span style={{ fontSize: '11px', color: '#64748b', textTransform: 'uppercase' }}>
              Recent Clinical Log
            </span>
            {history.slice(1, 5).map((item) => (
              <div key={item.timestamp} style={{ fontSize: '12px', color: '#cbd5e1' }}>
                • {item.sentence} <span style={{ color: '#64748b' }}>({item.status})</span>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Doctor Streaming Speech-to-Text -> Patient Captions & ISL Playback */}
      <section
        style={{
          padding: '18px',
          borderRadius: '14px',
          background: 'rgba(15, 23, 42, 0.85)',
          border: '1px solid rgba(148, 163, 184, 0.2)',
          display: 'flex',
          flexDirection: 'column',
          gap: '12px',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <h2 style={{ fontSize: '15px', fontWeight: 700, color: '#e2e8f0' }}>
            Doctor Speech → Patient Captions &amp; ISL
          </h2>
          <button
            type="button"
            disabled={!sttSupported}
            onClick={onToggleStt}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '6px',
              padding: '7px 12px',
              borderRadius: '8px',
              border: 'none',
              background: sttListening ? '#dc2626' : '#0284c7',
              color: '#ffffff',
              fontSize: '13px',
              fontWeight: 600,
              opacity: sttSupported ? 1 : 0.5,
            }}
          >
            {sttListening ? <MicOff size={14} /> : <Mic size={14} />}
            {sttListening ? 'Stop Speech STT' : 'Start Speech STT (en-IN)'}
          </button>
        </div>

        {!sttSupported && (
          <div style={{ fontSize: '12px', color: '#fbbf24' }}>
            Web Speech API is unavailable in this browser. Open in Google Chrome for streaming STT.
          </div>
        )}
        {sttError && <div style={{ fontSize: '12px', color: '#f87171' }}>{sttError}</div>}

        <div
          style={{
            flex: 1,
            minHeight: '110px',
            padding: '14px',
            borderRadius: '10px',
            background: '#020617',
            border: '1px solid rgba(148, 163, 184, 0.15)',
            fontSize: '15px',
            lineHeight: 1.5,
            color: doctorTranscript ? '#f8fafc' : '#64748b',
          }}
        >
          {doctorTranscript || 'Click "Start Speech STT (en-IN)" and speak naturally to stream live captions and ISL playback to the Patient.'}
        </div>
      </section>
    </div>
  );
}
