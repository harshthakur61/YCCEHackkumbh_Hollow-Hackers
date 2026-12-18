import { PeerRole, SignalingClient, SignalingMessage, SignalingStatus } from './signaling';

export type DataChannelStatus = 'closed' | 'connecting' | 'open';

export interface DataEvent {
  kind: 'chat' | 'ping' | 'pong' | 'control';
  text?: string;
  ts: number;
  senderRole: PeerRole;
}

export interface WebRtcCallbacks {
  onLocalStream: (stream: MediaStream | null) => void;
  onRemoteStream: (stream: MediaStream | null) => void;
  onSignalingStatus: (status: SignalingStatus) => void;
  onPeerState: (state: RTCPeerConnectionState) => void;
  onIceState: (state: RTCIceConnectionState) => void;
  onDataChannelStatus: (status: DataChannelStatus) => void;
  onRemotePeerPresence: (present: boolean, remoteRole?: string) => void;
  onDataEvent: (event: DataEvent, transport: 'datachannel' | 'websocket') => void;
  onError: (message: string) => void;
}

const RTC_CONFIG: RTCConfiguration = {
  iceServers: [
    { urls: 'stun:stun.l.google.com:19302' },
    { urls: 'stun:stun1.l.google.com:19302' },
  ],
};

export class WebRtcSession {
  private readonly roomId: string;
  private readonly role: PeerRole;
  private readonly peerId: string;
  private readonly callbacks: WebRtcCallbacks;

  private signaling: SignalingClient | null = null;
  private pc: RTCPeerConnection | null = null;
  private dataChannel: RTCDataChannel | null = null;
  private localStream: MediaStream | null = null;
  private remoteStream: MediaStream | null = null;
  private pendingCandidates: RTCIceCandidateInit[] = [];
  private remotePeerId: string | null = null;
  private isNegotiating = false;
  private stopped = false;

  constructor(options: {
    roomId: string;
    role: PeerRole;
    callbacks: WebRtcCallbacks;
  }) {
    this.roomId = options.roomId;
    this.role = options.role;
    this.peerId = `${options.role}-${Math.random().toString(36).slice(2, 8)}`;
    this.callbacks = options.callbacks;
  }

  async start(): Promise<void> {
    this.stopped = false;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          frameRate: { ideal: 30, max: 30 },
        },
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      if (this.stopped) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      this.localStream = stream;
      this.callbacks.onLocalStream(this.localStream);
    } catch (err) {
      if (this.stopped) return;
      const msg = err instanceof Error ? err.message : 'Camera/microphone access failed';
      this.callbacks.onError(`Media error: ${msg}`);
      throw err;
    }

    if (this.stopped) return;

    this.signaling = new SignalingClient({
      roomId: this.roomId,
      role: this.role,
      peerId: this.peerId,
      onMessage: (msg) => {
        void this.handleSignalingMessage(msg);
      },
      onStatusChange: (status) => {
        this.callbacks.onSignalingStatus(status);
      },
    });
    this.signaling.connect();
  }

  stop(): void {
    this.stopped = true;
    this.closePeerConnection();
    if (this.signaling) {
      this.signaling.disconnect();
      this.signaling = null;
    }
    if (this.localStream) {
      this.localStream.getTracks().forEach((track) => track.stop());
      this.localStream = null;
      this.callbacks.onLocalStream(null);
    }
  }

  setAudioEnabled(enabled: boolean): void {
    this.localStream?.getAudioTracks().forEach((track) => {
      track.enabled = enabled;
    });
    this.pc?.getSenders().forEach((sender) => {
      if (sender.track?.kind === 'audio') {
        sender.track.enabled = enabled;
      }
    });
  }

  setVideoEnabled(enabled: boolean): void {
    this.localStream?.getVideoTracks().forEach((track) => {
      track.enabled = enabled;
    });
    this.pc?.getSenders().forEach((sender) => {
      if (sender.track?.kind === 'video') {
        sender.track.enabled = enabled;
      }
    });
  }

  sendEvent(event: Omit<DataEvent, 'senderRole'>): 'datachannel' | 'websocket' | 'failed' {
    const fullEvent: DataEvent = { ...event, senderRole: this.role };
    if (this.dataChannel && this.dataChannel.readyState === 'open') {
      this.dataChannel.send(JSON.stringify(fullEvent));
      return 'datachannel';
    }
    if (this.signaling?.send({ type: 'event', payload: fullEvent })) {
      return 'websocket';
    }
    return 'failed';
  }

  private ensurePeerConnection(): RTCPeerConnection {
    if (this.pc) {
      return this.pc;
    }

    const pc = new RTCPeerConnection(RTC_CONFIG);
    this.pc = pc;
    this.remoteStream = new MediaStream();
    this.callbacks.onRemoteStream(this.remoteStream);

    if (this.localStream) {
      for (const track of this.localStream.getTracks()) {
        pc.addTrack(track, this.localStream);
      }
    }

    pc.ontrack = (event) => {
      const targetStream = this.remoteStream ?? new MediaStream();
      this.remoteStream = targetStream;
      if (event.streams[0]) {
        event.streams[0].getTracks().forEach((track) => {
          if (!targetStream.getTracks().some((t) => t.id === track.id)) {
            targetStream.addTrack(track);
          }
        });
      } else {
        targetStream.addTrack(event.track);
      }
      this.callbacks.onRemoteStream(new MediaStream(targetStream.getTracks()));
    };

    pc.onicecandidate = (event) => {
      if (event.candidate) {
        this.signaling?.send({
          type: 'ice-candidate',
          candidate: event.candidate.toJSON(),
          ...(this.remotePeerId ? { targetPeerId: this.remotePeerId } : {}),
        });
      }
    };

    pc.onconnectionstatechange = () => {
      this.callbacks.onPeerState(pc.connectionState);
    };

    pc.oniceconnectionstatechange = () => {
      this.callbacks.onIceState(pc.iceConnectionState);
    };

    pc.ondatachannel = (event) => {
      this.attachDataChannel(event.channel);
    };

    return pc;
  }

  private attachDataChannel(channel: RTCDataChannel): void {
    this.dataChannel = channel;
    this.callbacks.onDataChannelStatus(
      channel.readyState === 'open' ? 'open' : 'connecting'
    );

    channel.onopen = () => this.callbacks.onDataChannelStatus('open');
    channel.onclose = () => this.callbacks.onDataChannelStatus('closed');
    channel.onerror = () => this.callbacks.onDataChannelStatus('closed');
    channel.onmessage = (event) => {
      try {
        const parsed = JSON.parse(event.data) as DataEvent;
        this.callbacks.onDataEvent(parsed, 'datachannel');
      } catch (err) {
        console.warn('Invalid DataChannel payload:', err);
      }
    };
  }

  private closePeerConnection(): void {
    this.pendingCandidates = [];
    this.isNegotiating = false;
    if (this.dataChannel) {
      this.dataChannel.close();
      this.dataChannel = null;
      this.callbacks.onDataChannelStatus('closed');
    }
    if (this.pc) {
      this.pc.ontrack = null;
      this.pc.onicecandidate = null;
      this.pc.onconnectionstatechange = null;
      this.pc.oniceconnectionstatechange = null;
      this.pc.ondatachannel = null;
      this.pc.close();
      this.pc = null;
    }
    this.remoteStream = null;
    this.callbacks.onRemoteStream(null);
    this.callbacks.onPeerState('closed');
    this.callbacks.onIceState('closed');
  }

  private shouldInitiateOffer(remoteRole: string, remotePeerId: string): boolean {
    if (this.role !== remoteRole) {
      return this.role === 'doctor';
    }
    return this.peerId < remotePeerId;
  }

  private async createAndSendOffer(): Promise<void> {
    if (this.isNegotiating) return;
    this.isNegotiating = true;
    try {
      const pc = this.ensurePeerConnection();
      if (!this.dataChannel) {
        const channel = pc.createDataChannel('events', { ordered: true });
        this.attachDataChannel(channel);
      }
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      this.signaling?.send({
        type: 'offer',
        sdp: offer,
        ...(this.remotePeerId ? { targetPeerId: this.remotePeerId } : {}),
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to create offer';
      this.callbacks.onError(msg);
    } finally {
      this.isNegotiating = false;
    }
  }

  private async flushPendingCandidates(pc: RTCPeerConnection): Promise<void> {
    while (this.pendingCandidates.length > 0) {
      const candidate = this.pendingCandidates.shift();
      if (candidate) {
        try {
          await pc.addIceCandidate(new RTCIceCandidate(candidate));
        } catch (err) {
          console.warn('Skipping invalid/stale ICE candidate:', err);
        }
      }
    }
  }

  private async handleSignalingMessage(msg: SignalingMessage): Promise<void> {
    switch (msg.type) {
      case 'room_state': {
        const other = msg.peers.find((p) => p.peerId !== this.peerId);
        if (other) {
          this.remotePeerId = other.peerId;
          this.callbacks.onRemotePeerPresence(true, other.role);
          if (this.shouldInitiateOffer(other.role, other.peerId)) {
            await this.createAndSendOffer();
          }
        } else {
          this.remotePeerId = null;
          this.callbacks.onRemotePeerPresence(false);
        }
        break;
      }

      case 'peer_joined': {
        this.remotePeerId = msg.peerId;
        this.callbacks.onRemotePeerPresence(true, msg.role);
        if (this.shouldInitiateOffer(msg.role, msg.peerId)) {
          this.closePeerConnection();
          await this.createAndSendOffer();
        }
        break;
      }

      case 'peer_left': {
        if (!this.remotePeerId || this.remotePeerId === msg.peerId) {
          this.remotePeerId = null;
          this.callbacks.onRemotePeerPresence(false);
          this.closePeerConnection();
        }
        break;
      }

      case 'offer': {
        this.remotePeerId = msg.fromPeerId ?? this.remotePeerId;
        this.callbacks.onRemotePeerPresence(true, msg.fromRole);
        this.closePeerConnection();
        const pc = this.ensurePeerConnection();
        await pc.setRemoteDescription(new RTCSessionDescription(msg.sdp));
        await this.flushPendingCandidates(pc);
        const answer = await pc.createAnswer();
        await pc.setLocalDescription(answer);
        this.signaling?.send({
          type: 'answer',
          sdp: answer,
          ...(msg.fromPeerId ? { targetPeerId: msg.fromPeerId } : {}),
        });
        break;
      }

      case 'answer': {
        if (!this.pc) return;
        await this.pc.setRemoteDescription(new RTCSessionDescription(msg.sdp));
        await this.flushPendingCandidates(this.pc);
        break;
      }

      case 'ice-candidate': {
        const pc = this.ensurePeerConnection();
        if (pc.remoteDescription && pc.remoteDescription.type) {
          try {
            await pc.addIceCandidate(new RTCIceCandidate(msg.candidate));
          } catch (err) {
            console.warn('Skipping ICE candidate:', err);
          }
        } else {
          this.pendingCandidates.push(msg.candidate);
        }
        break;
      }

      case 'event': {
        if (msg.payload && typeof msg.payload === 'object') {
          this.callbacks.onDataEvent(msg.payload as DataEvent, 'websocket');
        }
        break;
      }

      case 'error': {
        this.callbacks.onError(msg.message);
        break;
      }
    }
  }
}
