import { ReactNode, useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  ChevronDown,
  ChevronUp,
  HelpCircle,
  MessageSquare,
  Mic,
  MicOff,
  PhoneOff,
  RefreshCw,
  Send,
  Video,
  VideoOff,
  Wifi,
} from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import { PeerRole, SignalingStatus } from '../services/signaling';
import {
  DataChannelStatus,
  DataEvent,
  WebRtcSession,
} from '../services/webrtc';
import {
  Badge,
  Button,
  InputField,
  Modal,
  StatusChip,
  Toast,
  VideoTile,
  type StatusChipTone,
  type VideoTileState,
} from './ui';

interface VideoCallProps {
  roomId: string;
  role: PeerRole;
  renderLocalVideo?: (
    localStream: MediaStream | null,
    tileState: VideoTileState,
    errorDetail?: string,
    onRetry?: () => void
  ) => ReactNode;
  latencyBar?: ReactNode;
}

interface LogEntry {
  id: string;
  text: string;
  senderRole: PeerRole;
  transport: 'datachannel' | 'websocket';
}

function isPermissionError(msg: string | null): boolean {
  if (!msg) return false;
  const lower = msg.toLowerCase();
  return (
    lower.includes('permission') ||
    lower.includes('notallowed') ||
    lower.includes('denied') ||
    lower.includes('camera') ||
    lower.includes('microphone')
  );
}

export function VideoCall({ roomId, role, renderLocalVideo, latencyBar }: VideoCallProps) {
  const navigate = useNavigate();
  const localVideoRef = useRef<HTMLVideoElement | null>(null);
  const remoteVideoRef = useRef<HTMLVideoElement | null>(null);
  const sessionRef = useRef<WebRtcSession | null>(null);

  const [localStream, setLocalStream] = useState<MediaStream | null>(null);
  const [remoteStream, setRemoteStream] = useState<MediaStream | null>(null);
  const [signalingStatus, setSignalingStatus] = useState<SignalingStatus>('disconnected');
  const [peerState, setPeerState] = useState<RTCPeerConnectionState>('new');
  const [iceState, setIceState] = useState<RTCIceConnectionState>('new');
  const [dataChannelStatus, setDataChannelStatus] = useState<DataChannelStatus>('closed');
  const [remotePresent, setRemotePresent] = useState(false);
  const [remoteRole, setRemoteRole] = useState<string | undefined>(undefined);
  const [audioOn, setAudioOn] = useState(true);
  const [videoOn, setVideoOn] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [messageInput, setMessageInput] = useState('');
  const [eventsLog, setEventsLog] = useState<LogEntry[]>([]);
  const [lastRttMs, setLastRttMs] = useState<number | null>(null);
  const [sessionNonce, setSessionNonce] = useState(0);
  const [helpOpen, setHelpOpen] = useState(false);
  const [healthOpen, setHealthOpen] = useState(false);
  const [unreadNotes, setUnreadNotes] = useState(0);
  const healthOpenRef = useRef(healthOpen);
  healthOpenRef.current = healthOpen;

  const restartSession = useCallback(() => {
    setErrorMsg(null);
    setSessionNonce((n) => n + 1);
  }, []);

  useEffect(() => {
    const session = new WebRtcSession({
      roomId,
      role,
      callbacks: {
        onLocalStream: setLocalStream,
        onRemoteStream: setRemoteStream,
        onSignalingStatus: setSignalingStatus,
        onPeerState: setPeerState,
        onIceState: setIceState,
        onDataChannelStatus: setDataChannelStatus,
        onRemotePeerPresence: (present, rRole) => {
          setRemotePresent(present);
          setRemoteRole(rRole);
        },
        onDataEvent: (event: DataEvent, transport) => {
          if (event.kind === 'ping') {
            session.sendEvent({ kind: 'pong', ts: event.ts });
            return;
          }
          if (event.kind === 'pong') {
            const rtt = Math.max(0, Date.now() - event.ts);
            setLastRttMs(rtt);
            return;
          }
          if (event.kind === 'chat' && event.text) {
            setEventsLog((prev) => [
              ...prev.slice(-14),
              {
                id: `${event.ts}-${Math.random()}`,
                text: event.text ?? '',
                senderRole: event.senderRole,
                transport,
              },
            ]);
            if (!healthOpenRef.current) {
              setUnreadNotes((n) => n + 1);
            }
          }
        },
        onError: setErrorMsg,
      },
    });

    sessionRef.current = session;
    void session.start().catch(() => {
      // Error surfaced via onError callback
    });

    return () => {
      session.stop();
      sessionRef.current = null;
    };
  }, [roomId, role, sessionNonce]);

  useEffect(() => {
    if (localVideoRef.current) {
      localVideoRef.current.srcObject = localStream;
    }
  }, [localStream]);

  useEffect(() => {
    if (remoteVideoRef.current) {
      remoteVideoRef.current.srcObject = remoteStream;
    }
  }, [remoteStream]);

  const toggleAudio = () => {
    const next = !audioOn;
    setAudioOn(next);
    sessionRef.current?.setAudioEnabled(next);
  };

  const toggleVideo = () => {
    const next = !videoOn;
    setVideoOn(next);
    sessionRef.current?.setVideoEnabled(next);
  };

  const handleSendMessage = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = messageInput.trim();
    if (!trimmed || !sessionRef.current) return;

    const now = Date.now();
    const transport = sessionRef.current.sendEvent({
      kind: 'chat',
      text: trimmed,
      ts: now,
    });
    if (transport !== 'failed') {
      setEventsLog((prev) => [
        ...prev.slice(-14),
        {
          id: `${now}-${Math.random()}`,
          text: trimmed,
          senderRole: role,
          transport,
        },
      ]);
      setMessageInput('');
    }
  };

  const handlePing = () => {
    sessionRef.current?.sendEvent({ kind: 'ping', ts: Date.now() });
  };

  const counterpartLabel = role === 'patient' ? 'Doctor' : 'Patient';

  const connectionTone: StatusChipTone =
    peerState === 'connected'
      ? 'connected'
      : peerState === 'failed' || errorMsg
        ? 'error'
        : signalingStatus === 'connected'
          ? 'connecting'
          : 'neutral';

  const connectionLabel =
    peerState === 'connected'
      ? `Connected with ${counterpartLabel}`
      : peerState === 'disconnected'
        ? `${counterpartLabel} disconnected`
        : signalingStatus === 'connected'
          ? `Waiting for ${counterpartLabel}`
          : 'Connecting call…';

  const remoteTileState: VideoTileState =
    remotePresent && remoteStream
      ? 'ready'
      : peerState === 'failed'
        ? 'error'
        : remotePresent
          ? 'loading'
          : 'empty';

  const localTileState: VideoTileState = localStream
    ? 'ready'
    : errorMsg
      ? isPermissionError(errorMsg)
        ? 'permission_denied'
        : 'error'
      : 'loading';

  const remoteTile = (
    <VideoTile
      label={
        remotePresent
          ? `${remoteRole === 'patient' ? 'Patient' : remoteRole === 'doctor' ? 'Doctor' : counterpartLabel}`
          : counterpartLabel
      }
      state={remoteTileState}
      errorDetail={
        remoteTileState === 'empty'
          ? `Waiting for the ${counterpartLabel.toLowerCase()} to join room "${roomId}".`
          : remoteTileState === 'error'
            ? 'Direct video connection was interrupted.'
            : undefined
      }
      onRetry={remoteTileState === 'error' ? restartSession : undefined}
      badge={
        <StatusChip
          tone={remotePresent && remoteStream ? 'connected' : 'connecting'}
          label={remotePresent && remoteStream ? 'Live video' : 'Waiting'}
        />
      }
    >
      <video ref={remoteVideoRef} autoPlay playsInline />
    </VideoTile>
  );

  const defaultLocalTile = (
    <VideoTile
      label={`You (${role === 'doctor' ? 'Doctor' : 'Patient'})`}
      state={localTileState}
      errorDetail={errorMsg ?? undefined}
      onRetry={restartSession}
      badge={
        !videoOn ? <Badge tone="warning">Camera off</Badge> : undefined
      }
    >
      <video
        ref={localVideoRef}
        autoPlay
        muted
        playsInline
        style={{ transform: 'scaleX(-1)' }}
      />
    </VideoTile>
  );

  const localTileContent = renderLocalVideo
    ? renderLocalVideo(localStream, localTileState, errorMsg ?? undefined, restartSession)
    : defaultLocalTile;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)', flex: 1, minHeight: 0 }}>
      {errorMsg && (
        <Toast
          tone="error"
          message={errorMsg}
          onDismiss={() => setErrorMsg(null)}
        />
      )}

      {/* Studio Video Stage + Floating Call Control Dock */}
      <section className="ui-video-stage-card" aria-label="Video Consultation">
        <div className="ui-video-stage-card__bar">
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)', flexWrap: 'wrap' }}>
            <h2 className="ui-card__title">Video Consultation</h2>
            <StatusChip tone={connectionTone} label={connectionLabel} />
          </div>

          <Button
            variant="ghost"
            icon={<HelpCircle size={16} />}
            onClick={() => setHelpOpen(true)}
          >
            Connection Help
          </Button>
        </div>

        <div className="ui-video-stage-card__canvas">
          {role === 'doctor' ? (
            <div className="ui-doctor-stage">
              {remoteTile}
              <div
                className={
                  remoteTileState === 'ready'
                    ? 'ui-doctor-pip--floating'
                    : 'ui-doctor-pip--stacked'
                }
              >
                {localTileContent}
              </div>
            </div>
          ) : (
            <div className="ui-patient-video-split">
              {remoteTile}
              {localTileContent}
            </div>
          )}
        </div>

        {/* Floating Glassmorphic Call Control Dock */}
        <div className="ui-call-dock" role="toolbar" aria-label="Call controls">
          <Button
            variant="secondary"
            size="lg"
            pill
            aria-pressed={!audioOn}
            onClick={toggleAudio}
            icon={audioOn ? <Mic size={18} /> : <MicOff size={18} />}
          >
            {audioOn ? 'Mute Mic' : 'Unmute Mic'}
          </Button>

          <Button
            variant="secondary"
            size="lg"
            pill
            aria-pressed={videoOn}
            onClick={toggleVideo}
            icon={videoOn ? <Video size={18} /> : <VideoOff size={18} />}
          >
            {videoOn ? 'Camera On' : 'Camera Off'}
          </Button>

          {errorMsg && (
            <Button
              variant="secondary"
              size="lg"
              pill
              onClick={restartSession}
              icon={<RefreshCw size={18} />}
            >
              Reconnect Call
            </Button>
          )}

          <Button
            variant="danger"
            size="lg"
            pill
            onClick={() => navigate('/')}
            icon={<PhoneOff size={18} />}
          >
            End Call
          </Button>
        </div>

        {/* Collapsible Call Health & Direct Notes Bar */}
        <div className="ui-health-bar">
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)', flexWrap: 'wrap' }}>
            <Button
              variant="ghost"
              aria-expanded={healthOpen}
              onClick={() => {
                setHealthOpen((v) => !v);
                setUnreadNotes(0);
              }}
              icon={<MessageSquare size={16} />}
            >
              <span>Call Health &amp; Direct Notes</span>
              {unreadNotes > 0 && <Badge tone="info">{unreadNotes} new</Badge>}
              {healthOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
            </Button>
            {lastRttMs !== null && (
              <Badge tone="info">
                <span className="mono-value">Ping {lastRttMs} ms</span>
              </Badge>
            )}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)', flexWrap: 'wrap' }}>
            <Badge tone={signalingStatus === 'connected' ? 'success' : 'neutral'} icon={<Wifi size={13} />}>
              Room link: {signalingStatus}
            </Badge>
            <Badge tone={peerState === 'connected' ? 'success' : 'info'} icon={<Activity size={13} />}>
              Video: {peerState} ({iceState})
            </Badge>
            <Badge tone={dataChannelStatus === 'open' ? 'success' : 'neutral'}>
              Notes: {dataChannelStatus === 'open' ? 'Direct' : 'Relay'}
            </Badge>
          </div>
        </div>

        {healthOpen && (
          <div className="ui-health-drawer">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 'var(--space-2)', flexWrap: 'wrap' }}>
              {latencyBar}
              <Button variant="secondary" onClick={handlePing}>
                Test Ping
              </Button>
            </div>

            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: 'var(--space-2)',
                padding: 'var(--space-3)',
                borderRadius: 'var(--radius-inner)',
                backgroundColor: 'var(--surface-2)',
                border: '1px solid var(--border-subtle)',
                maxHeight: '130px',
                overflowY: 'auto',
              }}
            >
              {eventsLog.length === 0 ? (
                <p style={{ fontSize: 'var(--text-sm)', color: 'var(--ink-tertiary)' }}>
                  No direct notes sent yet. Use this box to send a quick note to the{' '}
                  {counterpartLabel.toLowerCase()}.
                </p>
              ) : (
                eventsLog.map((entry) => (
                  <div key={entry.id} className="break-ui" style={{ fontSize: 'var(--text-sm)' }}>
                    <strong style={{ color: 'var(--accent-primary)' }}>
                      {entry.senderRole === role ? 'You' : counterpartLabel}:
                    </strong>{' '}
                    <span>{entry.text}</span>{' '}
                    <span className="mono-value" style={{ fontSize: 'var(--text-xs)', color: 'var(--ink-tertiary)' }}>
                      ({entry.transport === 'datachannel' ? 'direct' : 'relay'})
                    </span>
                  </div>
                ))
              )}
            </div>

            <form
              onSubmit={handleSendMessage}
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                alignItems: 'flex-end',
                gap: 'var(--space-2)',
              }}
            >
              <div style={{ flex: '1 1 240px' }}>
                <InputField
                  label="Send a direct note"
                  value={messageInput}
                  onChange={(e) => setMessageInput(e.target.value)}
                  placeholder={`Write a quick note for the ${counterpartLabel.toLowerCase()}…`}
                />
              </div>
              <Button type="submit" variant="primary" icon={<Send size={16} />}>
                Send
              </Button>
            </form>
          </div>
        )}
      </section>

      <Modal
        open={helpOpen}
        onClose={() => setHelpOpen(false)}
        title="Troubleshooting Video & Permissions"
      >
        <p style={{ lineHeight: 'var(--leading-normal)' }}>
          If video or audio is not connecting:
        </p>
        <ul
          style={{
            paddingLeft: 'var(--space-6)',
            display: 'flex',
            flexDirection: 'column',
            gap: 'var(--space-2)',
            color: 'var(--ink-primary)',
          }}
        >
          <li>
            <strong>Camera or microphone blocked:</strong> Click the lock or camera icon in
            your browser&apos;s address bar, set Camera and Microphone to <strong>Allow</strong>,
            then select <strong>Reconnect Call</strong>.
          </li>
          <li>
            <strong>Local Wi-Fi certificate warning:</strong> On a second laptop, accept the
            development HTTPS certificate when opening the page.
          </li>
          <li>
            <strong>Other person not appearing:</strong> Confirm both devices joined the exact
            same room name (<span className="mono-value break-ui">{roomId}</span>).
          </li>
        </ul>
        <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 'var(--space-2)' }}>
          <Button variant="secondary" onClick={restartSession}>
            Reconnect Call
          </Button>
          <Button variant="primary" onClick={() => setHelpOpen(false)}>
            Close
          </Button>
        </div>
      </Modal>
    </div>
  );
}
