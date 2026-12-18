import { PeerRole } from './signaling';

export type InferenceWsStatus = 'disconnected' | 'connecting' | 'connected' | 'error';

export type PredictionStatus = 'confirmed_auto' | 'needs_confirmation' | 'unknown';

export interface IslPredictionPayload {
  type: 'isl_prediction';
  glosses: string[];
  sentence: string;
  confidence: number;
  status: PredictionStatus;
  latency_ms: number;
  timestamp: number;
}

export interface LandmarkAckPayload {
  type: 'landmark_ack';
  sequence_number: number;
  frame_timestamp: number;
  server_timestamp: number;
  inference_ms: number;
  state: string;
  motion_energy: number;
  active_glosses: string[];
}

export interface DoctorCaptionPayload {
  type: 'doctor_caption';
  text: string;
  is_final: boolean;
  speech_end_ts: number;
  timestamp: number;
}

export interface PredictionFeedbackPayload {
  type: 'prediction_feedback';
  action: 'confirmed' | 'repeat_requested';
  sentence: string;
  timestamp: number;
}

export type InferenceMessage =
  | IslPredictionPayload
  | LandmarkAckPayload
  | DoctorCaptionPayload
  | PredictionFeedbackPayload
  | { type: 'recognizer_reset' }
  | { type: 'error'; message: string };

export function getInferenceWsUrl(roomId: string, role: PeerRole): string {
  const customBase = import.meta.env.VITE_WS_BASE_URL as string | undefined;
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const base = customBase ? customBase.replace(/\/$/, '') : `${protocol}//${window.location.host}`;
  return `${base}/ws/inference/${encodeURIComponent(roomId)}?role=${encodeURIComponent(role)}`;
}

export class InferenceWsClient {
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private heartbeatTimer: number | null = null;
  private closedByUser = false;

  private readonly roomId: string;
  private readonly role: PeerRole;
  private readonly onMessage: (msg: InferenceMessage) => void;
  private readonly onStatusChange: (status: InferenceWsStatus) => void;

  constructor(options: {
    roomId: string;
    role: PeerRole;
    onMessage: (msg: InferenceMessage) => void;
    onStatusChange: (status: InferenceWsStatus) => void;
  }) {
    this.roomId = options.roomId;
    this.role = options.role;
    this.onMessage = options.onMessage;
    this.onStatusChange = options.onStatusChange;
  }

  connect(): void {
    this.closedByUser = false;
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.onStatusChange('connecting');

    const ws = new WebSocket(getInferenceWsUrl(this.roomId, this.role));
    this.ws = ws;

    ws.onopen = () => {
      if (this.closedByUser || this.ws !== ws) return;
      this.onStatusChange('connected');
      if (this.heartbeatTimer !== null) window.clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = window.setInterval(() => {
        this.send({ type: 'ping', ts: Date.now() });
      }, 10000);
    };
    ws.onmessage = (event) => {
      try {
        const parsed = JSON.parse(event.data) as InferenceMessage;
        this.onMessage(parsed);
      } catch (err) {
        console.warn('Invalid inference WS JSON:', err);
      }
    };
    ws.onerror = () => {
      if (!this.closedByUser) this.onStatusChange('error');
    };
    ws.onclose = (event) => {
      if (this.heartbeatTimer !== null) {
        window.clearInterval(this.heartbeatTimer);
        this.heartbeatTimer = null;
      }
      if (this.ws === ws) {
        this.ws = null;
      }
      this.onStatusChange('disconnected');
      if (!this.closedByUser && event.code !== 4000) {
        this.reconnectTimer = window.setTimeout(() => this.connect(), 1500);
      }
    };
  }

  sendLandmarks(sequenceNumber: number, features: number[]): boolean {
    return this.send({
      type: 'landmarks',
      session_id: this.roomId,
      frame_timestamp: Date.now(),
      sequence_number: sequenceNumber,
      features,
    });
  }

  sendDoctorCaption(text: string, isFinal: boolean, speechEndTs: number): boolean {
    return this.send({
      type: 'doctor_caption',
      text,
      is_final: isFinal,
      speech_end_ts: speechEndTs,
      timestamp: Date.now(),
    });
  }

  sendPredictionFeedback(action: 'confirmed' | 'repeat_requested', sentence: string): boolean {
    return this.send({
      type: 'prediction_feedback',
      action,
      sentence,
      timestamp: Date.now(),
    });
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
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.heartbeatTimer !== null) {
      window.clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.onStatusChange('disconnected');
  }
}
