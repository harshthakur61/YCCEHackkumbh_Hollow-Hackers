import type { ReactNode } from 'react';
import { Lock, Stethoscope } from 'lucide-react';
import { Badge } from './Badge';
import { StatusChip, type StatusChipTone } from './StatusChip';

export interface AppShellProps {
  roomId?: string;
  role?: string;
  connectionTone?: StatusChipTone;
  connectionLabel?: string;
  headerActions?: ReactNode;
  layout?: 'default' | 'cockpit';
  children: ReactNode;
  className?: string;
}

export function AppShell({
  roomId,
  role,
  connectionTone = 'neutral',
  connectionLabel = 'Ready',
  headerActions,
  layout = 'default',
  children,
  className = '',
}: AppShellProps) {
  return (
    <div
      className={[
        'ui-shell',
        layout === 'cockpit' ? 'ui-shell--cockpit' : '',
        className,
      ]
        .filter(Boolean)
        .join(' ')}
    >
      <header className="ui-shell__header">
        <div className="ui-shell__header-inner">
          <div className="ui-shell__brand-group">
            <span className="ui-shell__brand">
              <span className="ui-shell__brand-mark" aria-hidden="true">
                <Stethoscope size={16} />
              </span>
              <span>MED-04</span>
            </span>

            {role && <Badge tone="info">{role}</Badge>}

            {roomId && (
              <span className="ui-shell__room-pill" title={roomId}>
                <span>Room</span>
                <span className="ui-shell__room-id break-ui">{roomId}</span>
              </span>
            )}
          </div>

          <div className="ui-shell__privacy">
            <Lock size={13} aria-hidden="true" />
            <span>Video goes directly between you and your doctor</span>
          </div>

          <div className="ui-shell__meta-group">
            <StatusChip tone={connectionTone} label={connectionLabel} />
            {headerActions}
          </div>
        </div>
      </header>

      <main className="ui-shell__main">{children}</main>
    </div>
  );
}
