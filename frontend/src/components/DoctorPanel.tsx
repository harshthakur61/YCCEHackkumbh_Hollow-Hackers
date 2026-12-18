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
import { IslPredictionPayload } from '../services/inferenceWs';
import { speakClinicalText } from '../services/speech';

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
        label: 'Needs Confirmation (0.55 - 0.79)',
      };
    }
    return {
      bg: 'rgba(239, 68, 68, 0.15)',
      border: 'rgba(239, 68, 68, 0.45)',
      color: '#f87171',
      label: 'Unknown (< 0.55)',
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

        {/* Live Gloss Stream */}
        <div style={{ fontSize: '12px', color: '#94a3b8' }}>
          Active Gloss Stream:{' '}
          <span style={{ color: '#38bdf8', fontFamily: 'monospace', fontWeight: 600 }}>
            {activeGlosses.length > 0 ? activeGlosses.join(' → ') : 'Waiting for patient signs...'}
          </span>
        </div>

        {latestPrediction ? (
          (() => {
            const badge = badgeStyle(latestPrediction.status);
            const isConfirmed =
              latestPrediction.status === 'confirmed_auto' ||
              confirmedTimestamp === latestPrediction.timestamp;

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
                  <span style={{ fontSize: '12px', color: '#cbd5e1' }}>
                    Conf: {(latestPrediction.confidence * 100).toFixed(0)}% • {latestPrediction.latency_ms} ms
                  </span>
                </div>

                <div style={{ fontSize: '18px', fontWeight: 700, color: '#ffffff', lineHeight: 1.4 }}>
                  {latestPrediction.sentence}
                </div>

                <div style={{ fontSize: '12px', color: '#cbd5e1', fontFamily: 'monospace' }}>
                  Glosses: [{latestPrediction.glosses.join(', ')}]
                </div>

                {latestPrediction.status === 'needs_confirmation' && !isConfirmed && (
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
