import { useState } from 'react';
import { Captions } from 'lucide-react';
import { Badge, Card, SegmentedControl, type SegmentedOption } from './ui';

type CaptionFontSize = '24px' | '30px' | '36px';

const FONT_SIZE_OPTIONS: SegmentedOption<CaptionFontSize>[] = [
  { value: '24px', label: '24px' },
  { value: '30px', label: '30px' },
  { value: '36px', label: '36px' },
];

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
  const [fontSize, setFontSize] = useState<CaptionFontSize>('24px');
  const displayInterim = interimText.trim();
  const displayFinal = finalText.trim();
  const hasSpeech = Boolean(displayFinal || displayInterim);

  return (
    <Card
      spotlight
      padding="md"
      title={
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 'var(--space-2)' }}>
          <Captions size={20} aria-hidden="true" />
          <span>Doctor Live Captions</span>
        </span>
      }
      subtitle="High-contrast captions update automatically as your doctor speaks."
      actions={
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 'var(--space-3)',
            flexWrap: 'wrap',
          }}
        >
          {d2pLatencyMs !== null && (
            <Badge tone="neutral">
              <span className="mono-value">Delay: {d2pLatencyMs} ms</span>
            </Badge>
          )}
          <SegmentedControl
            label="Caption text size"
            options={FONT_SIZE_OPTIONS}
            value={fontSize}
            onChange={setFontSize}
          />
        </div>
      }
    >
      <div aria-live="polite" className="ui-caption-theatre">
        <div
          className="break-ui"
          style={{
            fontSize,
            fontWeight: 700,
            lineHeight: 'var(--leading-snug)',
            color: 'var(--caption-fg)',
          }}
        >
          {!hasSpeech && (
            <span style={{ color: 'var(--caption-interim)', fontWeight: 600 }}>
              Waiting for your doctor to speak…
            </span>
          )}
          {displayFinal && <span>{displayFinal}</span>}
          {displayInterim && (
            <span
              style={{
                color: 'var(--caption-interim)',
                marginLeft: displayFinal ? 'var(--space-2)' : 0,
                textDecoration: 'underline',
                textUnderlineOffset: '4px',
              }}
            >
              {displayInterim}
            </span>
          )}
        </div>
      </div>
    </Card>
  );
}
