import {
  FaceQuality,
  FrameTimestamps,
  LandmarkAckPayload,
  NmmTag,
} from '../services/inferenceWs';

export interface LatencySample {
  frameId: number;
  captureToMp: number;
  mpToWsSend: number;
  wsUpCorr: number;
  modelMs: number;
  nmmMs: number;
  clinicalMs: number;
  wsDownCorr: number;
  doctorToTts: number | null;
  totalP2dCorr: number;
}

export function computeLatencySample(
  frameId: number,
  ts: FrameTimestamps,
  doctorClockOffsetMs: number,
  tTtsStart?: number
): LatencySample | null {
  const {
    t_capture,
    t_mp_done,
    t_ws_send,
    t_clock_offset_ms = 0,
    t_ws_recv,
    t_model_start,
    t_model_end,
    t_nmm_ms,
    t_gloss_emit,
    t_clinical_done,
    t_recv,
  } = ts;

  if (
    t_capture === undefined ||
    t_mp_done === undefined ||
    t_ws_send === undefined ||
    t_ws_recv === undefined ||
    t_clinical_done === undefined ||
    t_recv === undefined
  ) {
    return null;
  }

  const captureToMp = Math.max(0, t_mp_done - t_capture);
  const mpToWsSend = Math.max(0, t_ws_send - t_mp_done);
  const wsUpCorr = Math.max(0, t_ws_recv - (t_ws_send + t_clock_offset_ms));
  const modelMs =
    t_model_start !== undefined && t_model_end !== undefined
      ? Math.max(0, t_model_end - t_model_start)
      : 0;
  const nmmMs = t_nmm_ms !== undefined ? Math.max(0, t_nmm_ms) : 0;
  const clinicalMs =
    t_gloss_emit !== undefined ? Math.max(0, t_clinical_done - t_gloss_emit) : 0;
  const wsDownCorr = Math.max(0, t_recv + doctorClockOffsetMs - t_clinical_done);
  const doctorToTts = tTtsStart !== undefined ? Math.max(0, tTtsStart - t_recv) : null;

  const endServerTime =
    (tTtsStart ?? t_recv) + doctorClockOffsetMs;
  const startServerTime = t_capture + t_clock_offset_ms;
  const totalP2dCorr = Math.max(0, endServerTime - startServerTime);

  return {
    frameId,
    captureToMp,
    mpToWsSend,
    wsUpCorr,
    modelMs,
    nmmMs,
    clinicalMs,
    wsDownCorr,
    doctorToTts,
    totalP2dCorr,
  };
}

function statsFor(values: number[]): { last: string; mean: string; p95: string } {
  if (values.length === 0) return { last: '—', mean: '—', p95: '—' };
  const last = values[values.length - 1];
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const sorted = [...values].sort((a, b) => a - b);
  const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
  return {
    last: last.toFixed(1),
    mean: mean.toFixed(1),
    p95: p95.toFixed(1),
  };
}

interface LatencyOverlayProps {
  visible: boolean;
  samples: LatencySample[];
  doctorClockOffsetMs: number;
  nmmZScores?: LandmarkAckPayload['nmm_zscores'];
  nmmTags?: NmmTag[];
  faceQuality?: FaceQuality;
  lastFrameNmmMs?: number | null;
  onClose: () => void;
}

export function LatencyOverlay({
  visible,
  samples,
  doctorClockOffsetMs,
  nmmZScores,
  nmmTags = [],
  faceQuality = 'uncalibrated',
  lastFrameNmmMs = null,
  onClose,
}: LatencyOverlayProps) {
  if (!visible) return null;

  const rows: Array<{ label: string; vals: number[] }> = [
    { label: 'Capture → MP', vals: samples.map((s) => s.captureToMp) },
    { label: 'MP → WS Send', vals: samples.map((s) => s.mpToWsSend) },
    { label: 'WS Up (corr.)', vals: samples.map((s) => s.wsUpCorr) },
    { label: 'Model Inference', vals: samples.map((s) => s.modelMs) },
    { label: 'NMM Module', vals: samples.map((s) => s.nmmMs) },
    { label: 'Clinical + Gate', vals: samples.map((s) => s.clinicalMs) },
    { label: 'WS Down (corr.)', vals: samples.map((s) => s.wsDownCorr) },
    {
      label: 'Doctor → TTS',
      vals: samples.map((s) => s.doctorToTts).filter((v): v is number => v !== null),
    },
    { label: 'Total P2D (corr.)', vals: samples.map((s) => s.totalP2dCorr) },
  ];

  return (
    <aside
      style={{
        position: 'fixed',
        bottom: '16px',
        right: '16px',
        zIndex: 50,
        width: '380px',
        padding: '14px',
        borderRadius: '12px',
        background: 'rgba(2, 6, 23, 0.94)',
        border: '1px solid rgba(56, 189, 248, 0.45)',
        boxShadow: '0 16px 40px rgba(0, 0, 0, 0.6)',
        fontSize: '12px',
        color: '#e2e8f0',
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
        <strong style={{ color: '#38bdf8' }}>
          Per-Stage Latency (n={samples.length}) • Offset: {doctorClockOffsetMs} ms
        </strong>
        <button
          type="button"
          onClick={onClose}
          style={{
            border: 'none',
            background: 'transparent',
            color: '#94a3b8',
            fontSize: '12px',
          }}
        >
          [L] Close
        </button>
      </div>

      <table style={{ width: '100%', borderCollapse: 'collapse', fontFamily: 'monospace' }}>
        <thead>
          <tr style={{ color: '#94a3b8', borderBottom: '1px solid rgba(148, 163, 184, 0.2)' }}>
            <th style={{ textAlign: 'left', padding: '4px 0' }}>Stage (ms)</th>
            <th style={{ textAlign: 'right', padding: '4px 4px' }}>Last</th>
            <th style={{ textAlign: 'right', padding: '4px 4px' }}>Mean</th>
            <th style={{ textAlign: 'right', padding: '4px 0' }}>P95</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const st = statsFor(r.vals);
            const isTotal = r.label.startsWith('Total');
            return (
              <tr
                key={r.label}
                style={{
                  borderBottom: '1px solid rgba(148, 163, 184, 0.1)',
                  fontWeight: isTotal ? 700 : 400,
                  color: isTotal ? '#34d399' : '#e2e8f0',
                }}
              >
                <td style={{ padding: '4px 0' }}>{r.label}</td>
                <td style={{ textAlign: 'right', padding: '4px 4px' }}>{st.last}</td>
                <td style={{ textAlign: 'right', padding: '4px 4px' }}>{st.mean}</td>
                <td style={{ textAlign: 'right', padding: '4px 0' }}>{st.p95}</td>
              </tr>
            );
          })}
        </tbody>
      </table>

      <div
        style={{
          marginTop: '10px',
          paddingTop: '8px',
          borderTop: '1px solid rgba(148, 163, 184, 0.2)',
          fontFamily: 'monospace',
          fontSize: '11px',
          display: 'flex',
          flexDirection: 'column',
          gap: '4px',
        }}
      >
        <div style={{ color: '#38bdf8', fontWeight: 700 }}>
          NMM Telemetry ({faceQuality}) {lastFrameNmmMs !== null ? `• ${lastFrameNmmMs.toFixed(2)} ms/frame` : ''}
        </div>
        {nmmZScores ? (
          <div style={{ color: '#cbd5e1' }}>
            brow+={nmmZScores.browRaise.toFixed(2)} brow-={nmmZScores.browFurrow.toFixed(2)} eye={nmmZScores.eyeWide.toFixed(2)} jaw={nmmZScores.jawOpen.toFixed(2)} | yaw={nmmZScores.yawDeg.toFixed(1)}° pitch={nmmZScores.pitchDeg.toFixed(1)}°
          </div>
        ) : (
          <div style={{ color: '#64748b' }}>Awaiting live facial z-score frames...</div>
        )}
        <div style={{ color: nmmTags.length > 0 ? '#fde68a' : '#64748b' }}>
          Tags: {nmmTags.length > 0 ? nmmTags.map((t) => `${t.type}(${t.confidence.toFixed(2)}${t.possible ? ',possible' : ''})`).join(', ') : 'none'}
        </div>
      </div>
    </aside>
  );
}
