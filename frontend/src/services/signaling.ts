export type PeerRole = 'patient' | 'doctor';

export interface PeerInfo {
  peerId: string;
  role: PeerRole | string;
}

export type SignalingStatus = 'disconnected' | 'connecting' | 'connected' | 'error';

export type SignalingMessage =
  | {
      type: 'room_state';
      roomId: string;
      selfPeerId: string;
      peers: PeerInfo[];
    }
  | {
      type: 'peer_joined' | 'peer_left';
      peerId: string;
      role: string;
      peers: PeerInfo[];
    }
  | {
      type: 'offer' | 'answer';
      sdp: RTCSessionDescriptionInit;
      fromPeerId?: string;
      fromRole?: string;
      targetPeerId?: string;
    }
  | {
      type: 'ice-candidate';
      candidate: RTCIceCandidateInit;
      fromPeerId?: string;
      fromRole?: string;
      targetPeerId?: string;
    }
  | {
      type: 'event' | 'chat';
      payload: unknown;
      fromPeerId?: string;
      fromRole?: string;
    }
  | {
      type: 'pong';
      ts?: number;
    }
  | {
      type: 'error';
      message: string;
    };

export function getSignalingWsUrl(roomId: string, role: PeerRole, peerId: string): string {
  const customBase = import.meta.env.VITE_WS_BASE_URL as string | undefined;
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const base = customBase ? customBase.replace(/\/$/, '') : `${protocol}//${window.location.host}`;
  const params = new URLSearchParams({ role, peer_id: peerId });
  return `${base}/ws/signaling/${encodeURIComponent(roomId)}?${params.toString()}`;
}

export class SignalingClient {
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private heartbeatTimer: number | null = null;
  private closedByUser = false;

  private readonly roomId: string;
  private readonly role: PeerRole;
  private readonly peerId: string;
  private readonly onMessage: (msg: SignalingMessage) => void;
  private readonly onStatusChange: (status: SignalingStatus) => void;

  constructor(options: {
    roomId: string;
    role: PeerRole;
    peerId: string;
    onMessage: (msg: SignalingMessage) => void;
    onStatusChange: (status: SignalingStatus) => void;
  }) {
    this.roomId = options.roomId;
    this.role = options.role;
    this.peerId = options.peerId;
    this.onMessage = options.onMessage;
    this.onStatusChange = options.onStatusChange;
  }

  connect(): void {
    this.closedByUser = false;
    this.clearReconnect();
    this.onStatusChange('connecting');

    const url = getSignalingWsUrl(this.roomId, this.role, this.peerId);
    const ws = new WebSocket(url);
    this.ws = ws;

    ws.onopen = () => {
      this.onStatusChange('connected');
      this.clearHeartbeat();
      this.heartbeatTimer = window.setInterval(() => {
        this.send({ type: 'ping', ts: Date.now() });
      }, 10000);
    };

    ws.onmessage = (event) => {
      try {
        const parsed = JSON.parse(event.data) as SignalingMessage;
        this.onMessage(parsed);
      } catch (err) {
        console.warn('Invalid signaling JSON:', err);
      }
    };

    ws.onerror = () => {
      this.onStatusChange('error');
    };

    ws.onclose = (event) => {
      this.clearHeartbeat();
      this.ws = null;
      this.onStatusChange('disconnected');
      if (!this.closedByUser && event.code !== 4000) {
        this.reconnectTimer = window.setTimeout(() => this.connect(), 1500);
      }
    };
  }

  send(payload: Record<string, unknown>): boolean {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(payload));
      return true;
    }
    return false;
  }

  disconnect(): void {
    this.closedByUser = true;
    this.clearReconnect();
    this.clearHeartbeat();
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.onStatusChange('disconnected');
  }

  private clearReconnect(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private clearHeartbeat(): void {
    if (this.heartbeatTimer !== null) {
      window.clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }
}
