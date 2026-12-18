import { ReactNode, useEffect, useRef, useState } from 'react';
import {
  Activity,
  Mic,
  MicOff,
  PhoneOff,
  Radio,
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

interface VideoCallProps {
  roomId: string;
  role: PeerRole;
  renderLocalVideo?: (localStream: MediaStream | null) => ReactNode;
  latencyBar?: ReactNode;
}

interface LogEntry {
  id: string;
  text: string;
  senderRole: PeerRole;
  transport: 'datachannel' | 'websocket';
  rttMs?: number;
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
  }, [roomId, role]);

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

  const statusColor =
    peerState === 'connected'
      ? '#22c55e'
      : signalingStatus === 'connected'
        ? '#eab308'
        : '#ef4444';

  const counterpartLabel = role === 'patient' ? 'Doctor' : 'Patient';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      {/* Connection Status Bar */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '12px',
          padding: '12px 16px',
          borderRadius: '12px',
          background: 'rgba(15, 23, 42, 0.85)',
          border: '1px solid rgba(148, 163, 184, 0.2)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <span
            style={{
              width: '10px',
              height: '10px',
              borderRadius: '999px',
              backgroundColor: statusColor,
              display: 'inline-block',
            }}
          />
          <strong style={{ textTransform: 'uppercase', letterSpacing: '0.04em' }}>
            {role}
          </strong>
          <span style={{ color: '#94a3b8' }}>• Room: {roomId}</span>
        </div>

        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            gap: '14px',
            fontSize: '13px',
            color: '#cbd5e1',
          }}
        >
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
            <Wifi size={14} /> Signaling: <strong>{signalingStatus}</strong>
          </span>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
            <Activity size={14} /> WebRTC: <strong>{peerState}</strong> (ICE: {iceState})
          </span>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
            <Radio size={14} /> DataChannel: <strong>{dataChannelStatus}</strong>
          </span>
          {lastRttMs !== null && (
            <span style={{ color: '#38bdf8' }}>RTT: {lastRttMs} ms</span>
          )}
          <button
            type="button"
            onClick={handlePing}
            style={{
              padding: '4px 10px',
              borderRadius: '6px',
              border: '1px solid rgba(56, 189, 248, 0.4)',
              background: 'rgba(56, 189, 248, 0.12)',
              color: '#38bdf8',
              fontSize: '12px',
            }}
          >
            Ping Peer
          </button>
        </div>
      </div>

      {errorMsg && (
        <div
          style={{
            padding: '12px 16px',
            borderRadius: '10px',
            background: 'rgba(239, 68, 68, 0.15)',
            border: '1px solid rgba(239, 68, 68, 0.4)',
            color: '#fecaca',
            fontSize: '14px',
          }}
        >
          {errorMsg}
        </div>
      )}

      {/* Video Grid */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
          gap: '16px',
        }}
      >
        {/* Remote Video */}
        <div
          style={{
            position: 'relative',
            borderRadius: '14px',
            overflow: 'hidden',
            background: '#020617',
            border: '1px solid rgba(148, 163, 184, 0.2)',
            aspectRatio: '4 / 3',
          }}
        >
          <video
            ref={remoteVideoRef}
            autoPlay
            playsInline
            style={{
              width: '100%',
              height: '100%',
              objectFit: 'cover',
              display: 'block',
            }}
          />
          <div
            style={{
              position: 'absolute',
              top: '12px',
              left: '12px',
              padding: '4px 10px',
              borderRadius: '999px',
              background: 'rgba(2, 6, 23, 0.75)',
              fontSize: '12px',
              color: '#e2e8f0',
            }}
          >
            {remotePresent
              ? `Remote (${remoteRole ?? counterpartLabel})`
              : `Waiting for ${counterpartLabel}...`}
          </div>
        </div>

        {/* Local Video */}
        {renderLocalVideo ? (
          renderLocalVideo(localStream)
        ) : (
          <div
            style={{
              position: 'relative',
              borderRadius: '14px',
              overflow: 'hidden',
              background: '#020617',
              border: '1px solid rgba(148, 163, 184, 0.2)',
              aspectRatio: '4 / 3',
            }}
          >
            <video
              ref={localVideoRef}
              autoPlay
              muted
              playsInline
              style={{
                width: '100%',
                height: '100%',
                objectFit: 'cover',
                transform: 'scaleX(-1)',
                display: 'block',
              }}
            />
            <div
              style={{
                position: 'absolute',
                top: '12px',
                left: '12px',
                padding: '4px 10px',
                borderRadius: '999px',
                background: 'rgba(2, 6, 23, 0.75)',
                fontSize: '12px',
                color: '#e2e8f0',
              }}
            >
              You ({role})
            </div>
          </div>
        )}
      </div>

      {/* Media Controls */}
      <div style={{ display: 'flex', justifyContent: 'center', gap: '12px' }}>
        <button
          type="button"
          onClick={toggleAudio}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '8px',
            padding: '10px 18px',
            borderRadius: '10px',
            border: '1px solid rgba(148, 163, 184, 0.25)',
            background: audioOn ? '#1e293b' : '#991b1b',
            color: '#f8fafc',
            fontWeight: 500,
          }}
        >
          {audioOn ? <Mic size={18} /> : <MicOff size={18} />}
          {audioOn ? 'Mute' : 'Unmute'}
        </button>

        <button
          type="button"
          onClick={toggleVideo}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '8px',
            padding: '10px 18px',
            borderRadius: '10px',
            border: '1px solid rgba(148, 163, 184, 0.25)',
            background: videoOn ? '#1e293b' : '#991b1b',
            color: '#f8fafc',
            fontWeight: 500,
          }}
        >
          {videoOn ? <Video size={18} /> : <VideoOff size={18} />}
          {videoOn ? 'Camera On' : 'Camera Off'}
        </button>

        <button
          type="button"
          onClick={() => navigate('/')}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '8px',
            padding: '10px 18px',
            borderRadius: '10px',
            border: 'none',
            background: '#dc2626',
            color: '#ffffff',
            fontWeight: 600,
          }}
        >
          <PhoneOff size={18} />
          Leave Call
        </button>
      </div>

      {latencyBar}

      {/* Low-Latency DataChannel / WS Event Sync Test */}
      <div
        style={{
          padding: '14px 16px',
          borderRadius: '12px',
          background: 'rgba(15, 23, 42, 0.75)',
          border: '1px solid rgba(148, 163, 184, 0.2)',
          display: 'flex',
          flexDirection: 'column',
          gap: '10px',
        }}
      >
        <div style={{ fontSize: '13px', color: '#94a3b8' }}>
          Low-Latency Text / Event Sync ({dataChannelStatus === 'open' ? 'WebRTC DataChannel' : 'WebSocket Fallback'})
        </div>
        <div
          style={{
            maxHeight: '140px',
            overflowY: 'auto',
            display: 'flex',
            flexDirection: 'column',
            gap: '6px',
            fontSize: '14px',
          }}
        >
          {eventsLog.length === 0 ? (
            <span style={{ color: '#64748b' }}>No messages yet. Send a test message to verify peer sync.</span>
          ) : (
            eventsLog.map((entry) => (
              <div key={entry.id}>
                <strong style={{ color: entry.senderRole === role ? '#38bdf8' : '#34d399' }}>
                  [{entry.senderRole}]
                </strong>{' '}
                <span>{entry.text}</span>{' '}
                <span style={{ fontSize: '11px', color: '#64748b' }}>
                  ({entry.transport})
                </span>
              </div>
            ))
          )}
        </div>
        <form onSubmit={handleSendMessage} style={{ display: 'flex', gap: '8px' }}>
          <input
            type="text"
            value={messageInput}
            onChange={(e) => setMessageInput(e.target.value)}
            placeholder="Type a message to test DataChannel / WS sync..."
            style={{
              flex: 1,
              padding: '9px 12px',
              borderRadius: '8px',
              border: '1px solid rgba(148, 163, 184, 0.25)',
              background: '#020617',
              color: '#f8fafc',
              fontSize: '14px',
            }}
          />
          <button
            type="submit"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '6px',
              padding: '9px 14px',
              borderRadius: '8px',
              border: 'none',
              background: '#0284c7',
              color: '#ffffff',
              fontWeight: 600,
            }}
          >
            <Send size={15} /> Send
          </button>
        </form>
      </div>
    </div>
  );
}
