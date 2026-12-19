export interface SpeechTranscriptEvent {
  text: string;
  isFinal: boolean;
  speechEndTs: number;
}

interface SpeechRecognitionAlternative {
  transcript: string;
  confidence: number;
}

interface SpeechRecognitionResult {
  isFinal: boolean;
  length: number;
  [index: number]: SpeechRecognitionAlternative;
}

interface SpeechRecognitionResultList {
  length: number;
  [index: number]: SpeechRecognitionResult;
}

interface SpeechRecognitionEventLike extends Event {
  resultIndex: number;
  results: SpeechRecognitionResultList;
}

interface SpeechRecognitionInstance extends EventTarget {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onspeechend: (() => void) | null;
  onerror: ((event: Event & { error?: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

type SpeechRecognitionCtor = new () => SpeechRecognitionInstance;

export function isWebSpeechSupported(): boolean {
  const w = window as unknown as {
    SpeechRecognition?: SpeechRecognitionCtor;
    webkitSpeechRecognition?: SpeechRecognitionCtor;
  };
  return Boolean(w.SpeechRecognition || w.webkitSpeechRecognition);
}

export class DoctorSpeechRecognizer {
  private recognition: SpeechRecognitionInstance | null = null;
  private active = false;
  private lastSpeechEndTs = 0;

  private readonly onTranscript: (event: SpeechTranscriptEvent) => void;
  private readonly onStatusChange: (listening: boolean) => void;
  private readonly onError: (msg: string) => void;

  constructor(options: {
    onTranscript: (event: SpeechTranscriptEvent) => void;
    onStatusChange: (listening: boolean) => void;
    onError: (msg: string) => void;
  }) {
    this.onTranscript = options.onTranscript;
    this.onStatusChange = options.onStatusChange;
    this.onError = options.onError;
  }

  start(): void {
    const w = window as unknown as {
      SpeechRecognition?: SpeechRecognitionCtor;
      webkitSpeechRecognition?: SpeechRecognitionCtor;
    };
    const Ctor = w.SpeechRecognition || w.webkitSpeechRecognition;
    if (!Ctor) {
      this.onError('Web Speech API is not supported in this browser (use Chrome).');
      return;
    }

    this.active = true;
    const rec = new Ctor();
    rec.lang = 'en-IN';
    rec.continuous = true;
    rec.interimResults = true;

    rec.onspeechend = () => {
      this.lastSpeechEndTs = Date.now();
    };

    rec.onresult = (event: SpeechRecognitionEventLike) => {
      let interim = '';
      let finalChunk = '';
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const res = event.results[i];
        const transcript = res[0]?.transcript ?? '';
        if (res.isFinal) {
          finalChunk += transcript;
        } else {
          interim += transcript;
        }
      }

      const now = Date.now();
      if (interim.trim()) {
        this.onTranscript({
          text: interim.trim(),
          isFinal: false,
          speechEndTs: now,
        });
      }
      if (finalChunk.trim()) {
        const endTs = this.lastSpeechEndTs > 0 && now - this.lastSpeechEndTs < 2000
          ? this.lastSpeechEndTs
          : now;
        this.lastSpeechEndTs = 0;
        this.onTranscript({
          text: finalChunk.trim(),
          isFinal: true,
          speechEndTs: endTs,
        });
      }
    };

    rec.onerror = (event) => {
      if (event.error && event.error !== 'no-speech' && event.error !== 'aborted') {
        this.onError(`Speech STT error: ${event.error}`);
      }
    };

    rec.onend = () => {
      if (this.active) {
        try {
          rec.start();
        } catch {
          this.active = false;
          this.onStatusChange(false);
        }
      } else {
        this.onStatusChange(false);
      }
    };

    this.recognition = rec;
    try {
      rec.start();
      this.onStatusChange(true);
    } catch (err) {
      this.active = false;
      this.onError(err instanceof Error ? err.message : 'Failed to start Speech STT');
    }
  }

  stop(): void {
    this.active = false;
    if (this.recognition) {
      try {
        this.recognition.stop();
      } catch {
        // ignore
      }
      this.recognition = null;
    }
    this.onStatusChange(false);
  }
}

let speechWarmedUp = false;

export function prewarmSpeechSynthesis(): void {
  if (speechWarmedUp || !('speechSynthesis' in window)) return;
  try {
    window.speechSynthesis.getVoices();
    const u = new SpeechSynthesisUtterance('');
    u.volume = 0;
    window.speechSynthesis.speak(u);
    speechWarmedUp = true;
  } catch {
    // ignore browser policy errors before interaction
  }
}

function selectPreferredEnInVoice(): SpeechSynthesisVoice | null {
  if (!('speechSynthesis' in window)) return null;
  const voices = window.speechSynthesis.getVoices();
  return (
    voices.find((v) => v.lang.toLowerCase() === 'en-in') ??
    voices.find((v) => v.lang.toLowerCase().startsWith('en-in')) ??
    voices.find((v) => v.lang.toLowerCase().startsWith('en')) ??
    null
  );
}

export function speakClinicalText(
  text: string,
  onStart?: (ts: number) => void,
  interrupt = true
): void {
  if (!('speechSynthesis' in window) || !text.trim()) return;
  // Continuous patient signing streams one sentence per sign; queue them so the
  // speech plays back-to-back instead of each new sign cutting off the previous.
  if (interrupt) {
    window.speechSynthesis.cancel();
  }
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = 'en-IN';
  const voice = selectPreferredEnInVoice();
  if (voice) {
    utterance.voice = voice;
  }
  utterance.rate = 0.98;
  utterance.pitch = 1.0;
  if (onStart) {
    utterance.onstart = () => onStart(Date.now());
  }
  window.speechSynthesis.speak(utterance);
}
