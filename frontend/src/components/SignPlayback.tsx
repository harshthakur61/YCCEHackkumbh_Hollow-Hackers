import { useEffect, useMemo, useRef, useState } from 'react';
import { Film, Hand } from 'lucide-react';
import { Badge, Card } from './ui';

interface ClinicalPhraseEntry {
  id: string;
  glosses: string[];
  english: string;
  category: string;
  isl_video?: string;
}

interface SignPlaybackProps {
  finalDoctorText: string;
}

interface CanvasPalette {
  bg: string;
  surface: string;
  torso: string;
  headFill: string;
  eye: string;
  rightHand: string;
  leftHand: string;
}

function readCanvasPalette(): CanvasPalette {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return {
      bg: '',
      surface: '',
      torso: '',
      headFill: '',
      eye: '',
      rightHand: '',
      leftHand: '',
    };
  }
  const styles = getComputedStyle(document.documentElement);
  const token = (name: string) => styles.getPropertyValue(name).trim();
  return {
    bg: token('--caption-bg') || token('--video-bg'),
    surface: token('--video-bg'),
    torso: token('--status-success-border'),
    headFill: token('--surface-2'),
    eye: token('--video-fg'),
    rightHand: token('--accent-info-border'),
    leftHand: token('--status-warning-border'),
  };
}

const DEFAULT_PHRASES: ClinicalPhraseEntry[] = [
  {
    id: 'cp-13',
    glosses: ['YOU', 'WATER', 'DRINK', 'MORE'],
    english: 'Please drink more water.',
    category: 'doctor_instruction',
    isl_video: '/isl_videos/drink_more_water.mp4',
  },
  {
    id: 'cp-14',
    glosses: ['YOU', 'MEDICINE', 'MORNING', 'NIGHT'],
    english: 'Take this medicine in the morning and at night.',
    category: 'doctor_instruction',
    isl_video: '/isl_videos/medicine_morning_night.mp4',
  },
];

const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

function tokenizeToGlosses(text: string): string[] {
  const stopWords = new Set(['A', 'AN', 'THE', 'IS', 'ARE', 'AM', 'TO', 'OF', 'AND', 'IN', 'AT', 'FOR', 'PLEASE']);
  return text
    .toUpperCase()
    .replace(/[^A-Z0-9\s]/g, '')
    .split(/\s+/)
    .filter((w) => w.length > 0 && !stopWords.has(w))
    .slice(0, 6);
}

function hashGloss(gloss: string): number {
  let h = 0;
  for (let i = 0; i < gloss.length; i++) {
    h = (h * 31 + gloss.charCodeAt(i)) % 360;
  }
  return h;
}

function drawAvatarFrame(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  gloss: string,
  phaseT: number,
  palette: CanvasPalette,
  recordedPose?: number[]
): void {
  ctx.clearRect(0, 0, w, h);

  const grad = ctx.createRadialGradient(w / 2, h / 2, 10, w / 2, h / 2, w * 0.6);
  grad.addColorStop(0, palette.surface);
  grad.addColorStop(1, palette.bg);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  const cx = w * 0.5;
  const cy = h * 0.48;
  const scale = Math.min(w, h) * 0.42;

  const toCanvas = (nx: number, ny: number): [number, number] => [
    cx + nx * scale,
    cy + ny * scale,
  ];

  // Head
  const [hx, hy] = toCanvas(0, -0.52);
  ctx.strokeStyle = palette.torso;
  ctx.save();
  ctx.globalAlpha = 0.16;
  ctx.fillStyle = palette.headFill;
  ctx.beginPath();
  ctx.arc(hx, hy, scale * 0.24, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(hx, hy, scale * 0.24, 0, Math.PI * 2);
  ctx.stroke();

  // Eyes
  ctx.fillStyle = palette.eye;
  ctx.beginPath();
  ctx.arc(hx - scale * 0.08, hy - scale * 0.03, 2.5, 0, Math.PI * 2);
  ctx.arc(hx + scale * 0.08, hy - scale * 0.03, 2.5, 0, Math.PI * 2);
  ctx.fill();

  if (recordedPose && recordedPose.length >= 144) {
    const posePts: Array<[number, number]> = [];
    for (let i = 0; i < 6; i++) {
      const base = 126 + i * 3;
      posePts.push(toCanvas(-recordedPose[base], recordedPose[base + 1]));
    }
    const [lSh, rSh, lEl, rEl, lWr, rWr] = posePts;

    ctx.strokeStyle = palette.torso;
    ctx.lineWidth = 4;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(lSh[0], lSh[1]);
    ctx.lineTo(rSh[0], rSh[1]);
    ctx.moveTo(lSh[0], lSh[1]);
    ctx.lineTo(lEl[0], lEl[1]);
    ctx.lineTo(lWr[0], lWr[1]);
    ctx.moveTo(rSh[0], rSh[1]);
    ctx.lineTo(rEl[0], rEl[1]);
    ctx.lineTo(rWr[0], rWr[1]);
    ctx.stroke();

    for (let handIdx = 0; handIdx < 2; handIdx++) {
      const offset = handIdx * 63;
      const sum = recordedPose.slice(offset, offset + 63).reduce((a, b) => a + Math.abs(b), 0);
      if (sum < 1e-3) continue;
      const handColor = handIdx === 0 ? palette.rightHand : palette.leftHand;
      ctx.strokeStyle = handColor;
      ctx.fillStyle = handColor;
      ctx.lineWidth = 2;
      for (const [a, b] of HAND_CONNECTIONS) {
        const ax = -recordedPose[offset + a * 3];
        const ay = recordedPose[offset + a * 3 + 1];
        const bx = -recordedPose[offset + b * 3];
        const by = recordedPose[offset + b * 3 + 1];
        const [px1, py1] = toCanvas(ax, ay);
        const [px2, py2] = toCanvas(bx, by);
        ctx.beginPath();
        ctx.moveTo(px1, py1);
        ctx.lineTo(px2, py2);
        ctx.stroke();
      }
      for (let k = 0; k < 21; k++) {
        const [px, py] = toCanvas(-recordedPose[offset + k * 3], recordedPose[offset + k * 3 + 1]);
        ctx.beginPath();
        ctx.arc(px, py, 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    return;
  }

  const seed = hashGloss(gloss);
  const wave = Math.sin(phaseT * Math.PI * 2);
  const wave2 = Math.cos(phaseT * Math.PI * 2 + (seed % 5));
  const twoHanded = seed % 3 !== 0;

  const [lSh, rSh] = [toCanvas(-0.48, 0.0), toCanvas(0.48, 0.0)];
  const [lEl, rEl] = [
    toCanvas(-0.66, 0.38 + 0.08 * wave2),
    toCanvas(0.66, 0.38 + 0.08 * wave),
  ];
  const rWr = toCanvas(
    0.26 + 0.24 * wave,
    -0.08 + 0.16 * Math.sin(phaseT * Math.PI * 4)
  );
  const lWr = twoHanded
    ? toCanvas(-0.26 - 0.18 * wave2, -0.05 + 0.12 * wave)
    : toCanvas(-0.54, 0.65);

  ctx.strokeStyle = palette.torso;
  ctx.lineWidth = 4;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(lSh[0], lSh[1]);
  ctx.lineTo(rSh[0], rSh[1]);
  ctx.moveTo(lSh[0], lSh[1]);
  ctx.lineTo(lEl[0], lEl[1]);
  ctx.lineTo(lWr[0], lWr[1]);
  ctx.moveTo(rSh[0], rSh[1]);
  ctx.lineTo(rEl[0], rEl[1]);
  ctx.lineTo(rWr[0], rWr[1]);
  ctx.stroke();

  const drawMiniHand = (wx: number, wy: number, color: string, spread: number) => {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(wx, wy, 5, 0, Math.PI * 2);
    ctx.fill();
    for (let f = -2; f <= 2; f++) {
      const ang = -Math.PI / 2 + f * 0.28 + spread * 0.15;
      ctx.beginPath();
      ctx.moveTo(wx, wy);
      ctx.lineTo(wx + Math.cos(ang) * 18, wy + Math.sin(ang) * 18);
      ctx.stroke();
    }
  };

  drawMiniHand(rWr[0], rWr[1], palette.rightHand, wave);
  if (twoHanded) {
    drawMiniHand(lWr[0], lWr[1], palette.leftHand, wave2);
  }
}

export function SignPlayback({ finalDoctorText }: SignPlaybackProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [phrases, setPhrases] = useState<ClinicalPhraseEntry[]>(DEFAULT_PHRASES);
  const [glossPoses, setGlossPoses] = useState<Record<string, number[][]>>({});
  const [videoAvailable, setVideoAvailable] = useState<boolean>(false);
  const [activeGlossIdx, setActiveGlossIdx] = useState<number>(0);

  useEffect(() => {
    fetch('/api/vocabulary')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data?.clinical_phrases) {
          setPhrases(data.clinical_phrases as ClinicalPhraseEntry[]);
        }
      })
      .catch(() => {});

    fetch('/api/gloss_poses')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data && typeof data === 'object') {
          setGlossPoses(data as Record<string, number[][]>);
        }
      })
      .catch(() => {});
  }, []);

  const matched = useMemo(() => {
    const clean = finalDoctorText.trim().toLowerCase();
    if (!clean) return null;
    const exact = phrases.find((p) => {
      const target = p.english.toLowerCase().replace(/[^a-z0-9\s]/g, '');
      return clean.includes(target) || target.includes(clean);
    });
    if (exact) return exact;

    let best: ClinicalPhraseEntry | null = null;
    let bestScore = 0;
    const words = new Set(clean.split(/\s+/));
    for (const p of phrases) {
      const score = p.glosses.filter((g) => words.has(g.toLowerCase())).length;
      if (score > bestScore) {
        bestScore = score;
        best = p;
      }
    }
    if (best && bestScore >= 2) return best;

    return {
      id: 'fallback',
      glosses: tokenizeToGlosses(finalDoctorText),
      english: finalDoctorText,
      category: 'live',
    };
  }, [finalDoctorText, phrases]);

  useEffect(() => {
    setVideoAvailable(false);
    setActiveGlossIdx(0);
    if (!matched || matched.glosses.length === 0) return;

    if (matched.isl_video) {
      fetch(matched.isl_video, { method: 'HEAD' })
        .then((res) => {
          const ct = res.headers.get('content-type') ?? '';
          setVideoAvailable(res.ok && ct.includes('video'));
        })
        .catch(() => setVideoAvailable(false));
    }

    const timer = window.setInterval(() => {
      setActiveGlossIdx((prev) => (prev + 1) % matched.glosses.length);
    }, 900);
    return () => window.clearInterval(timer);
  }, [matched]);

  useEffect(() => {
    if (videoAvailable || !matched || matched.glosses.length === 0) return;
    let rafId = 0;
    const start = performance.now();
    const palette = readCanvasPalette();

    const render = (now: number) => {
      rafId = requestAnimationFrame(render);
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const currentGloss = matched.glosses[activeGlossIdx % matched.glosses.length] ?? 'SIGN';
      const elapsedSec = (now - start) / 1000;
      const phaseT = (elapsedSec % 0.9) / 0.9;
      const recordedSeq = glossPoses[currentGloss];
      const recordedPose =
        recordedSeq && recordedSeq.length > 0
          ? recordedSeq[Math.floor(phaseT * recordedSeq.length) % recordedSeq.length]
          : undefined;

      drawAvatarFrame(
        ctx,
        canvas.width,
        canvas.height,
        currentGloss,
        phaseT,
        palette,
        recordedPose
      );
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, [videoAvailable, matched, activeGlossIdx, glossPoses]);

  const activeGloss = matched?.glosses[activeGlossIdx % Math.max(1, matched?.glosses.length ?? 1)];
  const isEmpty = !matched || matched.glosses.length === 0;

  return (
    <Card
      padding="md"
      state={isEmpty ? 'empty' : 'default'}
      title={
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 'var(--space-2)' }}>
          {videoAvailable ? <Film size={18} aria-hidden="true" /> : <Hand size={18} aria-hidden="true" />}
          <span>Sign Language Playback</span>
        </span>
      }
      actions={
        <Badge tone={videoAvailable ? 'success' : 'info'}>
          {videoAvailable ? 'Recorded sign video' : 'Animated sign sequence'}
        </Badge>
      }
    >
      {isEmpty ? (
        <p style={{ color: 'var(--ink-secondary)', fontSize: 'var(--text-base)' }}>
          Your doctor&apos;s instructions will play here in sign language as they speak.
        </p>
      ) : videoAvailable && matched.isl_video ? (
        <video
          key={matched.isl_video}
          src={matched.isl_video}
          autoPlay
          loop
          muted
          playsInline
          style={{
            width: '100%',
            maxHeight: '240px',
            borderRadius: 'var(--radius-inner)',
            backgroundColor: 'var(--video-bg)',
          }}
        />
      ) : (
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            gap: 'var(--space-4)',
          }}
        >
          <div
            style={{
              position: 'relative',
              borderRadius: 'var(--radius-inner)',
              overflow: 'hidden',
              border: '1px solid var(--border-subtle)',
              backgroundColor: 'var(--video-bg)',
            }}
          >
            <canvas ref={canvasRef} width={260} height={190} style={{ display: 'block' }} />
            {activeGloss && (
              <div
                style={{
                  position: 'absolute',
                  bottom: 'var(--space-2)',
                  left: 'var(--space-2)',
                  right: 'var(--space-2)',
                  textAlign: 'center',
                  fontSize: 'var(--text-xs)',
                  fontWeight: 700,
                  color: 'var(--video-fg)',
                  backgroundColor: 'var(--video-overlay-bg)',
                  padding: 'var(--space-1) var(--space-2)',
                  borderRadius: 'var(--radius-inner)',
                }}
              >
                Signing: {activeGloss}
              </div>
            )}
          </div>

          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              gap: 'var(--space-2)',
              flex: 1,
              minWidth: '200px',
            }}
          >
            {matched.glosses.map((gloss, idx) => {
              const active = idx === activeGlossIdx;
              return (
                <span
                  key={`${gloss}-${idx}`}
                  style={{
                    padding: 'var(--space-2) var(--space-4)',
                    borderRadius: 'var(--radius-control)',
                    fontWeight: 700,
                    fontSize: 'var(--text-base)',
                    letterSpacing: '0.03em',
                    backgroundColor: active ? 'var(--accent-secondary)' : 'var(--surface-2)',
                    color: active ? 'var(--on-accent-secondary)' : 'var(--ink-secondary)',
                    border: active
                      ? '1px solid var(--accent-secondary)'
                      : '1px solid var(--border-subtle)',
                    transition:
                      'background-color var(--dur-micro) var(--ease-out-ui), color var(--dur-micro) var(--ease-out-ui)',
                  }}
                >
                  {gloss}
                </span>
              );
            })}
          </div>
        </div>
      )}
    </Card>
  );
}
