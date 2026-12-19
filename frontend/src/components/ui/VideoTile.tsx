import type { ReactNode } from 'react';
import { AlertTriangle, CameraOff, Loader2, RefreshCw, Video } from 'lucide-react';
import { Button } from './Button';

export type VideoTileState = 'ready' | 'loading' | 'empty' | 'error' | 'permission_denied';

export interface VideoTileProps {
  label: string;
  badge?: ReactNode;
  state?: VideoTileState;
  errorDetail?: string;
  onRetry?: () => void;
  framingGuide?: boolean;
  recording?: boolean;
  children?: ReactNode;
  overlayTopLeft?: ReactNode;
  overlayTopRight?: ReactNode;
  overlayBottom?: ReactNode;
  className?: string;
}

export function VideoTile({
  label,
  badge,
  state = 'ready',
  errorDetail,
  onRetry,
  framingGuide = false,
  recording = false,
  children,
  overlayTopLeft,
  overlayTopRight,
  overlayBottom,
  className = '',
}: VideoTileProps) {
  const classes = [
    'ui-video-tile',
    state === 'loading' ? 'ui-video-tile--loading' : '',
    recording ? 'ui-video-tile--recording' : '',
    className,
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <div className={classes} aria-label={label}>
      <div className="ui-video-tile__media">{children}</div>

      {state !== 'ready' && (
        <div
          className={`ui-video-tile__state ui-video-tile__state--${state}`}
          role={state === 'error' || state === 'permission_denied' ? 'alert' : 'status'}
        >
          {state === 'loading' && (
            <>
              <Loader2 size={28} className="ui-spin" aria-hidden="true" />
              <p className="ui-video-tile__state-title">Starting camera…</p>
              <p className="ui-video-tile__state-detail">
                Preparing your video feed for the consultation.
              </p>
            </>
          )}

          {state === 'empty' && (
            <>
              <Video size={28} aria-hidden="true" />
              <p className="ui-video-tile__state-title">Waiting for video</p>
              <p className="ui-video-tile__state-detail">
                {errorDetail || 'Video will appear here once the call is active.'}
              </p>
            </>
          )}

          {state === 'permission_denied' && (
            <>
              <CameraOff size={28} aria-hidden="true" />
              <p className="ui-video-tile__state-title">Camera access needed</p>
              <p className="ui-video-tile__state-detail">
                {errorDetail ||
                  'Allow camera permission in your browser address bar, then try again.'}
              </p>
              {onRetry && (
                <Button
                  variant="secondary"
                  onClick={onRetry}
                  icon={<RefreshCw size={16} />}
                >
                  Try camera again
                </Button>
              )}
            </>
          )}

          {state === 'error' && (
            <>
              <AlertTriangle size={28} aria-hidden="true" />
              <p className="ui-video-tile__state-title">Video unavailable</p>
              <p className="ui-video-tile__state-detail">
                {errorDetail || 'Could not connect the video stream.'}
              </p>
              {onRetry && (
                <Button
                  variant="secondary"
                  onClick={onRetry}
                  icon={<RefreshCw size={16} />}
                >
                  Retry video
                </Button>
              )}
            </>
          )}
        </div>
      )}

      {framingGuide && state === 'ready' && (
        <div className="ui-video-tile__guide" aria-hidden="true">
          <span className="ui-video-tile__corner ui-video-tile__corner--tl" />
          <span className="ui-video-tile__corner ui-video-tile__corner--tr" />
          <span className="ui-video-tile__corner ui-video-tile__corner--bl" />
          <span className="ui-video-tile__corner ui-video-tile__corner--br" />
          <span className="ui-video-tile__guide-text">
            Keep shoulders and both hands inside this frame
          </span>
        </div>
      )}

      <div className="ui-video-tile__overlay-top-left">
        <span className="ui-video-tile__label-pill">{label}</span>
        {badge}
        {overlayTopLeft}
      </div>

      {overlayTopRight && (
        <div className="ui-video-tile__overlay-top-right">{overlayTopRight}</div>
      )}

      {overlayBottom && (
        <div className="ui-video-tile__overlay-bottom">{overlayBottom}</div>
      )}
    </div>
  );
}
