import {
  AlertTriangle,
  CheckCircle2,
  Info,
  X,
  XCircle,
} from 'lucide-react';
import type { ReactNode } from 'react';

export type ToastTone = 'info' | 'success' | 'warning' | 'error' | 'neutral';

export interface ToastProps {
  message: string;
  tone?: ToastTone;
  onDismiss?: () => void;
  className?: string;
}

const TONE_ICONS: Record<ToastTone, ReactNode> = {
  info: <Info size={18} aria-hidden="true" />,
  success: <CheckCircle2 size={18} aria-hidden="true" />,
  warning: <AlertTriangle size={18} aria-hidden="true" />,
  error: <XCircle size={18} aria-hidden="true" />,
  neutral: <Info size={18} aria-hidden="true" />,
};

export function Toast({ message, tone = 'info', onDismiss, className = '' }: ToastProps) {
  const classes = ['ui-toast', `ui-toast--${tone}`, className].filter(Boolean).join(' ');

  return (
    <div className={classes} role="status" aria-live="polite">
      <div className="ui-toast__content">
        <span aria-hidden="true" style={{ display: 'inline-flex', alignItems: 'center', flexShrink: 0 }}>
          {TONE_ICONS[tone]}
        </span>
        <span className="break-ui">{message}</span>
      </div>
      {onDismiss && (
        <button
          type="button"
          className="ui-btn ui-btn--ghost"
          onClick={onDismiss}
          aria-label="Dismiss notification"
        >
          <X size={18} aria-hidden="true" />
        </button>
      )}
    </div>
  );
}
