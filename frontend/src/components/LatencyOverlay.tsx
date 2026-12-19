import { X } from 'lucide-react';
import { FrameTimestamps } from '../services/inferenceWs';
import { Button } from './ui';

export interface LatencySample {
  frameId: number;
  captureToMp: number;
  mpToWsSend: number;
  wsUpCorr: number;
  modelMs: number;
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
  const clinicalMs =
    t_gloss_emit !== undefined ? Math.max(0, t_clinical_done - t_gloss_emit) : 0;
  const wsDownCorr = Math.max(0, t_recv + doctorClockOffsetMs - t_clinical_done);
  const doctorToTts = tTtsStart !== undefined ? Math.max(0, tTtsStart - t_recv) : null;

  const endServerTime = (tTtsStart ?? t_recv) + doctorClockOffsetMs;
  const startServerTime = t_capture + t_clock_offset_ms;
  const totalP2dCorr = Math.max(0, endServerTime - startServerTime);

  return {
    frameId,
    captureToMp,
    mpToWsSend,
    wsUpCorr,
    modelMs,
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
  onClose: () => void;
}

export function LatencyOverlay({
  visible,
  samples,
  doctorClockOffsetMs,
  onClose,
}: LatencyOverlayProps) {
  if (!visible) return null;

  const rows: Array<{ label: string; vals: number[] }> = [
    { label: 'Capture to Tracking', vals: samples.map((s) => s.captureToMp) },
    { label: 'Tracking to Send', vals: samples.map((s) => s.mpToWsSend) },
    { label: 'Upload (corr.)', vals: samples.map((s) => s.wsUpCorr) },
    { label: 'Translation Model', vals: samples.map((s) => s.modelMs) },
    { label: 'Phrase Gate', vals: samples.map((s) => s.clinicalMs) },
    { label: 'Download (corr.)', vals: samples.map((s) => s.wsDownCorr) },
    {
      label: 'Doctor to Voice',
      vals: samples.map((s) => s.doctorToTts).filter((v): v is number => v !== null),
    },
    { label: 'Total End-to-End (corr.)', vals: samples.map((s) => s.totalP2dCorr) },
  ];

  return (
    <aside
      aria-label="Per-Stage Timing Telemetry"
      className="ui-telemetry-drawer"
    >
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: 'var(--space-2)',
          paddingBottom: 'var(--space-3)',
          borderBottom: '1px solid var(--border-subtle)',
        }}
      >
        <div>
          <strong style={{ fontFamily: 'var(--font-display)', fontSize: 'var(--text-base)', color: 'var(--accent-primary)' }}>
            Timing Breakdown
          </strong>
          <div className="mono-value" style={{ fontSize: 'var(--text-xs)', color: 'var(--ink-tertiary)' }}>
            n={samples.length} • Offset: {doctorClockOffsetMs} ms
          </div>
        </div>
        <Button
          variant="ghost"
          onClick={onClose}
          aria-label="Close timing overlay"
          icon={<X size={16} />}
        >
          [L]
        </Button>
      </div>

      <table
        className="mono-value"
        style={{
          width: '100%',
          borderCollapse: 'collapse',
          fontSize: 'var(--text-xs)',
        }}
      >
        <thead>
          <tr
            style={{
              color: 'var(--ink-tertiary)',
              borderBottom: '1px solid var(--border-subtle)',
            }}
          >
            <th style={{ textAlign: 'left', padding: 'var(--space-2) 0' }}>Stage (ms)</th>
            <th style={{ textAlign: 'right', padding: 'var(--space-2)' }}>Last</th>
            <th style={{ textAlign: 'right', padding: 'var(--space-2)' }}>Mean</th>
            <th style={{ textAlign: 'right', padding: 'var(--space-2) 0' }}>P95</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const st = statsFor(r.vals);
            const isTotal = r.label.startsWith('Total');
            const meanVal = r.vals.length > 0 ? r.vals.reduce((a, b) => a + b, 0) / r.vals.length : 0;
            const heatColor =
              isTotal && meanVal > 1500
                ? 'var(--status-danger-ink)'
                : isTotal && meanVal > 1000
                  ? 'var(--status-warning-ink)'
                  : isTotal
                    ? 'var(--accent-secondary)'
                    : 'var(--ink-primary)';
            return (
              <tr
                key={r.label}
                style={{
                  borderBottom: '1px solid var(--border-subtle)',
                  fontWeight: isTotal ? 700 : 500,
                  color: heatColor,
                }}
              >
                <td style={{ padding: 'var(--space-2) 0' }}>{r.label}</td>
                <td style={{ textAlign: 'right', padding: 'var(--space-2)' }}>{st.last}</td>
                <td style={{ textAlign: 'right', padding: 'var(--space-2)' }}>{st.mean}</td>
                <td style={{ textAlign: 'right', padding: 'var(--space-2) 0' }}>{st.p95}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </aside>
  );
}
