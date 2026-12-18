interface CaptionPanelProps {
  interimText: string;
  finalText: string;
  d2pLatencyMs: number | null;
}

export function CaptionPanel({
  interimText,
  finalText,
  d2pLatencyMs,
}: CaptionPanelProps) {
  const displayInterim = interimText.trim();
  const displayFinal = finalText.trim();

  return (
    <section
      aria-live="polite"
      style={{
        padding: '20px 24px',
        borderRadius: '14px',
        backgroundColor: '#000000',
        border: '2px solid #facc15',
        display: 'flex',
        flexDirection: 'column',
        gap: '8px',
        minHeight: '116px',
      }}
    >
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          fontSize: '12px',
          fontWeight: 700,
          letterSpacing: '0.06em',
          textTransform: 'uppercase',
          color: '#facc15',
        }}
      >
        <span>Doctor Live Captions (High Contrast)</span>
        {d2pLatencyMs !== null && <span>D2P: {d2pLatencyMs} ms</span>}
      </div>

      <div
        style={{
          fontSize: '24px',
          fontWeight: 700,
          lineHeight: 1.35,
          color: '#ffffff',
        }}
      >
        {displayFinal || (!displayInterim ? 'Waiting for doctor speech...' : '')}
        {displayInterim && (
          <span style={{ color: '#facc15', marginLeft: displayFinal ? '8px' : '0' }}>
            {displayInterim}
          </span>
        )}
      </div>
    </section>
  );
}
