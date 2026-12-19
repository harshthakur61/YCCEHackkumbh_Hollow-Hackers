import type { ReactNode } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  CircleDot,
  Loader2,
  RefreshCw,
  XCircle,
} from 'lucide-react';

export type StatusChipTone =
  | 'connected'
  | 'connecting'
  | 'reconnecting'
  | 'warning'
  | 'error'
  | 'neutral';

export interface StatusChipProps {
  tone: StatusChipTone;
  label: string;
  icon?: ReactNode;
  className?: string;
}

const DEFAULT_ICONS: Record<StatusChipTone, ReactNode> = {
  connected: <CheckCircle2 size={15} aria-hidden="true" />,
  connecting: <Loader2 size={15} className="ui-spin" aria-hidden="true" />,
  reconnecting: <RefreshCw size={15} className="ui-spin" aria-hidden="true" />,
  warning: <AlertTriangle size={15} aria-hidden="true" />,
  error: <XCircle size={15} aria-hidden="true" />,
  neutral: <CircleDot size={15} aria-hidden="true" />,
};

export function StatusChip({ tone, label, icon, className = '' }: StatusChipProps) {
  const classes = ['ui-chip', `ui-chip--${tone}`, className].filter(Boolean).join(' ');

  return (
    <span className={classes} role="status">
      {tone === 'connected' && <span className="ui-chip__dot" aria-hidden="true" />}
      <span aria-hidden="true" style={{ display: 'inline-flex', alignItems: 'center' }}>
        {icon ?? DEFAULT_ICONS[tone]}
      </span>
      <span>{label}</span>
    </span>
  );
}
