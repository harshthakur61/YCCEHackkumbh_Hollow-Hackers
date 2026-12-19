import { PeerRole } from './signaling';

export type InferenceWsStatus = 'disconnected' | 'connecting' | 'connected' | 'error';

export type PredictionStatus = 'confirmed_auto' | 'needs_confirmation' | 'unknown';

export type NmmTagType =
  | 'yn_question'
  | 'wh_question'
  | 'negation'
  | 'emphasis'
  | 'affirmation';

export interface NmmTag {
  type: NmmTagType;
  confidence: number;
  possible?: boolean;
  evidence: string;
  t_start: number;
  t_end: number;
}

export type FaceQuality = 'ok' | 'unavailable' | 'uncalibrated';

export interface FrameTimestamps {
  t_capture?: number;
  t_mp_done?: number;
  t_ws_send?: number;
  t_clock_offset_ms?: number;
  t_ws_recv?: number;
  t_model_start?: number;
  t_model_end?: number;
  t_nmm_ms?: number;
  t_gloss_emit?: number;
  t_clinical_done?: number;
  t_recv?: number;
  t_tts_start?: number;
}

export interface Top3Prediction {
  sign: string;
  confidence: number;
}

export interface IslPredictionPayload {
  type: 'isl_prediction';
  frame_id?: number;
  timestamps?: FrameTimestamps;
  glosses: string[];
  raw_glosses?: string[];
  sign?: string;
  statement_sentence?: string;
  sentence: string;
  confidence: number;
  status: PredictionStatus;
  should_tts?: boolean;
  top3?: Top3Prediction[];
  model?: string;
  nmm?: NmmTag[];
  face_quality?: FaceQuality;
  latency_ms: number;
  timestamp: number;
}

export interface LandmarkAckPayload {
  type: 'landmark_ack';
  frame_id?: number;
  sequence_number: number;
  frame_timestamp: number;
  server_timestamp: number;
  inference_ms: number;
  nmm_ms?: number;
  face_quality?: FaceQuality;
  nmm_zscores?: {
    browRaise: number;
    browFurrow: number;
    eyeWide: number;
    jawOpen: number;
    yawDeg: number;
    pitchDeg: number;
  };
  active_nmm?: NmmTag[];
  state: string;
  motion_energy: number;
  active_glosses: string[];
}

export interface DoctorCaptionPayload {
  type: 'doctor_caption';
  text: string;
  is_final: boolean;
  speech_end_ts: number;
  t_doctor_offset_ms?: number;
  t_server_recv?: number;
  t_server_send?: number;
  timestamp: number;
}

export interface ClockSyncAckPayload {
  type: 'clock_sync_ack';
  seq: number;
  t_client_send: number;
  t_server_recv: number;
  t_server_send: number;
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
  | ClockSyncAckPayload
  | PredictionFeedbackPayload
  | { type: 'partial_glosses'; glosses: string[] }
  | { type: 'recognizer_reset' }
  | { type: 'error'; message: string };

export function getInferenceWsUrl(roomId: string, role: PeerRole): string {
  const customBase = import.meta.env.VITE_WS_BASE_URL as string | undefined;
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const base = customBase ? customBase.replace(/\/$/, '') : `${protocol}//${window.location.host}`;
  return `${base}/ws/inference/${encodeURIComponent(roomId)}?role=${encodeURIComponent(role)}`;
}

export function encodeBinaryMed5Frame(
  sequenceNumber: number,
  features: number[],
  nmmFeatures: number[],
  timestamps: {
    t_capture: number;
    t_mp_done: number;
    t_ws_send: number;
    t_clock_offset_ms: number;
  }
): ArrayBuffer {
  const dim = features.length;
  const nmmDim = nmmFeatures.length;
  const headerBytes = 48;
  const buffer = new ArrayBuffer(headerBytes + (dim + nmmDim) * 4);
  const view = new DataView(buffer);

  view.setUint8(0, 0x4d); // 'M'
  view.setUint8(1, 0x45); // 'E'
  view.setUint8(2, 0x44); // 'D'
  view.setUint8(3, 0x35); // '5'
  view.setUint8(4, 2); // version 2
  view.setUint8(5, (dim === 152 ? 1 : 0) | (nmmDim > 0 ? 2 : 0));
  view.setUint16(6, dim, true);
  view.setUint16(8, nmmDim, true);
  view.setUint16(10, 0, true); // reserved
  view.setUint32(12, sequenceNumber >>> 0, true);
  view.setFloat64(16, timestamps.t_capture, true);
  view.setFloat64(24, timestamps.t_mp_done, true);
  view.setFloat64(32, timestamps.t_ws_send, true);
  view.setFloat64(40, timestamps.t_clock_offset_ms, true);

  const featView = new Float32Array(buffer, headerBytes, dim);
  for (let i = 0; i < dim; i++) {
    featView[i] = features[i];
  }
  if (nmmDim > 0) {
    const nmmView = new Float32Array(buffer, headerBytes + dim * 4, nmmDim);
    for (let i = 0; i < nmmDim; i++) {
      nmmView[i] = nmmFeatures[i];
    }
  }
  return buffer;
}

export function encodeBinaryLandmarks(
  sequenceNumber: number,
  features: number[],
  timestamps: {
    t_capture: number;
    t_mp_done: number;
    t_ws_send: number;
    t_clock_offset_ms: number;
  }
): ArrayBuffer {
  const dim = features.length;
  const headerBytes = 44;
  const buffer = new ArrayBuffer(headerBytes + dim * 4);
  const view = new DataView(buffer);

  view.setUint8(0, 0x4d); // 'M'
  view.setUint8(1, 0x45); // 'E'
  view.setUint8(2, 0x44); // 'D'
  view.setUint8(3, 0x34); // '4'
  view.setUint8(4, 1); // version
  view.setUint8(5, dim === 152 ? 1 : 0);
  view.setUint16(6, dim, true);
  view.setUint32(8, sequenceNumber >>> 0, true);
  view.setFloat64(12, timestamps.t_capture, true);
  view.setFloat64(20, timestamps.t_mp_done, true);
  view.setFloat64(28, timestamps.t_ws_send, true);
  view.setFloat64(36, timestamps.t_clock_offset_ms, true);

  const floatView = new Float32Array(buffer, headerBytes, dim);
  for (let i = 0; i < dim; i++) {
    floatView[i] = features[i];
  }
  return buffer;
}

export class InferenceWsClient {
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private heartbeatTimer: number | null = null;
  private syncTimer: number | null = null;
  private closedByUser = false;
  private clockSamples: number[] = [];
  private clockOffsetMs = 0;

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
      this.startClockSync();
      if (this.heartbeatTimer !== null) window.clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = window.setInterval(() => {
        this.send({ type: 'ping', ts: Date.now() });
      }, 10000);
    };
    ws.onmessage = (event) => {
      try {
        const parsed = JSON.parse(event.data) as InferenceMessage;
        if (parsed.type === 'clock_sync_ack') {
          const tClientRecv = Date.now();
          const offset =
            (parsed.t_server_recv - parsed.t_client_send + (parsed.t_server_send - tClientRecv)) /
            2;
          this.clockSamples.push(offset);
          if (this.clockSamples.length > 20) this.clockSamples.shift();
          const sorted = [...this.clockSamples].sort((a, b) => a - b);
          this.clockOffsetMs = sorted[Math.floor(sorted.length / 2)];
        }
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

  getClockOffsetMs(): number {
    return Math.round(this.clockOffsetMs * 10) / 10;
  }

  private startClockSync(): void {
    this.clockSamples = [];
    if (this.syncTimer !== null) {
      window.clearInterval(this.syncTimer);
      this.syncTimer = null;
    }
    let count = 0;
    const sendSample = () => {
      if (this.closedByUser || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
      count += 1;
      this.send({ type: 'clock_sync', seq: count, t_client_send: Date.now() });
      if (count >= 10 && this.syncTimer !== null) {
        window.clearInterval(this.syncTimer);
        this.syncTimer = null;
      }
    };
    sendSample();
    this.syncTimer = window.setInterval(sendSample, 60);
  }

  sendNmmCalibration(mean: number[], std: number[]): boolean {
    return this.send({
      type: 'nmm_calibration',
      mean,
      std,
      timestamp: Date.now(),
    });
  }

  sendLandmarks(
    sequenceNumber: number,
    features: number[],
    timestamps?: { t_capture: number; t_mp_done: number },
    useBinary = true,
    nmmFeatures: number[] = []
  ): boolean {
    const tWsSend = Date.now();
    const tsObj = {
      t_capture: timestamps?.t_capture ?? tWsSend,
      t_mp_done: timestamps?.t_mp_done ?? tWsSend,
      t_ws_send: tWsSend,
      t_clock_offset_ms: this.clockOffsetMs,
    };

    if (useBinary && this.ws && this.ws.readyState === WebSocket.OPEN) {
      const buf =
        nmmFeatures.length > 0
          ? encodeBinaryMed5Frame(sequenceNumber, features, nmmFeatures, tsObj)
          : encodeBinaryLandmarks(sequenceNumber, features, tsObj);
      this.ws.send(buf);
      return true;
    }

    return this.send({
      type: 'landmarks',
      session_id: this.roomId,
      frame_id: sequenceNumber,
      frame_timestamp: tWsSend,
      sequence_number: sequenceNumber,
      timestamps: tsObj,
      features,
      ...(nmmFeatures.length > 0 ? { nmm_features: nmmFeatures } : {}),
    });
  }

  sendDoctorCaption(text: string, isFinal: boolean, speechEndTs: number): boolean {
    return this.send({
      type: 'doctor_caption',
      text,
      is_final: isFinal,
      speech_end_ts: speechEndTs,
      t_doctor_offset_ms: this.clockOffsetMs,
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
    if (this.syncTimer !== null) {
      window.clearInterval(this.syncTimer);
      this.syncTimer = null;
    }
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.onStatusChange('disconnected');
  }
}
