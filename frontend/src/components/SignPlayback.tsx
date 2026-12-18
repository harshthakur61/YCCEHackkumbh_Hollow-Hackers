import { useEffect, useMemo, useRef, useState } from 'react';
import { Film, Hand } from 'lucide-react';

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

type AvatarExpression = 'neutral' | 'question' | 'negation';

function inferAvatarExpression(text: string): AvatarExpression {
  const clean = text.trim().toLowerCase();
  if (!clean) return 'neutral';
  if (
    clean.includes('?') ||
    /^(are|do|does|did|is|can|will|what|where|when|why|how|which)\b/.test(clean)
  ) {
    return 'question';
  }
  if (/\b(not|do not|don't|no|never)\b/.test(clean)) {
    return 'negation';
  }
  return 'neutral';
}

function drawAvatarFrame(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  gloss: string,
  phaseT: number,
  recordedPose?: number[],
  expression: AvatarExpression = 'neutral'
): void {
  ctx.clearRect(0, 0, w, h);

  // Subtle radial backdrop
  const grad = ctx.createRadialGradient(w / 2, h / 2, 10, w / 2, h / 2, w * 0.6);
  grad.addColorStop(0, '#0f172a');
  grad.addColorStop(1, '#020617');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  const cx = w * 0.5;
  const cy = h * 0.48;
  const scale = Math.min(w, h) * 0.42;

  const toCanvas = (nx: number, ny: number): [number, number] => [
    cx + nx * scale,
    cy + ny * scale,
  ];

  // Head (slight tilt on questions, horizontal shake on negation)
  const headShakeX =
    expression === 'negation' ? Math.sin(phaseT * Math.PI * 6) * scale * 0.05 : 0;
  const headTiltX = expression === 'question' ? scale * 0.025 : 0;
  const headForwardY = expression === 'question' ? scale * 0.015 : 0;
  const [baseHx, baseHy] = toCanvas(0, -0.52);
  const hx = baseHx + headShakeX + headTiltX;
  const hy = baseHy + headForwardY;

  ctx.strokeStyle = '#34d399';
  ctx.fillStyle = 'rgba(16, 185, 129, 0.14)';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(hx, hy, scale * 0.24, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Eyes
  ctx.fillStyle = '#a7f3d0';
  ctx.beginPath();
  ctx.arc(hx - scale * 0.08, hy - scale * 0.03, expression === 'question' ? 3.0 : 2.5, 0, Math.PI * 2);
  ctx.arc(hx + scale * 0.08, hy - scale * 0.03, expression === 'question' ? 3.0 : 2.5, 0, Math.PI * 2);
  ctx.fill();

  // Eyebrows driven by NMM expression
  ctx.strokeStyle = expression === 'question' ? '#7dd3fc' : expression === 'negation' ? '#fca5a5' : '#a7f3d0';
  ctx.lineWidth = 2;
  ctx.beginPath();
  if (expression === 'question') {
    // Raised arched eyebrows
    ctx.moveTo(hx - scale * 0.13, hy - scale * 0.10);
    ctx.quadraticCurveTo(hx - scale * 0.08, hy - scale * 0.16, hx - scale * 0.03, hy - scale * 0.10);
    ctx.moveTo(hx + scale * 0.03, hy - scale * 0.10);
    ctx.quadraticCurveTo(hx + scale * 0.08, hy - scale * 0.16, hx + scale * 0.13, hy - scale * 0.10);
  } else if (expression === 'negation') {
    // Furrowed downward-slanted brows
    ctx.moveTo(hx - scale * 0.13, hy - scale * 0.10);
    ctx.lineTo(hx - scale * 0.03, hy - scale * 0.07);
    ctx.moveTo(hx + scale * 0.13, hy - scale * 0.10);
    ctx.lineTo(hx + scale * 0.03, hy - scale * 0.07);
  } else {
    ctx.moveTo(hx - scale * 0.12, hy - scale * 0.09);
    ctx.lineTo(hx - scale * 0.04, hy - scale * 0.09);
    ctx.moveTo(hx + scale * 0.04, hy - scale * 0.09);
    ctx.lineTo(hx + scale * 0.12, hy - scale * 0.09);
  }
  ctx.stroke();

  // Mouth driven by NMM expression
  ctx.beginPath();
  if (expression === 'question') {
    ctx.ellipse(hx, hy + scale * 0.10, scale * 0.045, scale * 0.032, 0, 0, Math.PI * 2);
  } else if (expression === 'negation') {
    ctx.moveTo(hx - scale * 0.06, hy + scale * 0.11);
    ctx.quadraticCurveTo(hx, hy + scale * 0.07, hx + scale * 0.06, hy + scale * 0.11);
  } else {
    ctx.moveTo(hx - scale * 0.05, hy + scale * 0.10);
    ctx.lineTo(hx + scale * 0.05, hy + scale * 0.10);
  }
  ctx.stroke();

  if (recordedPose && recordedPose.length >= 144) {
    // Render recorded 152-dim normalized pose:
    // Hands: [0..62] and [63..125], Upper pose [126..143]: L_sh, R_sh, L_el, R_el, L_wr, R_wr
    const posePts: Array<[number, number]> = [];
    for (let i = 0; i < 6; i++) {
      const base = 126 + i * 3;
      posePts.push(toCanvas(-recordedPose[base], recordedPose[base + 1]));
    }
    const [lSh, rSh, lEl, rEl, lWr, rWr] = posePts;

    // Torso & arms
    ctx.strokeStyle = '#34d399';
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

    // Articulated hands
    for (let handIdx = 0; handIdx < 2; handIdx++) {
      const offset = handIdx * 63;
      const sum = recordedPose.slice(offset, offset + 63).reduce((a, b) => a + Math.abs(b), 0);
      if (sum < 1e-3) continue;
      ctx.strokeStyle = handIdx === 0 ? '#38bdf8' : '#f472b6';
      ctx.fillStyle = handIdx === 0 ? '#7dd3fc' : '#f9a8d4';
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

  // Procedural animated ISL-style signing fallback for any gloss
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

  ctx.strokeStyle = '#34d399';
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

  // Draw articulated palm + 5 fingers at active wrists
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

  drawMiniHand(rWr[0], rWr[1], '#38bdf8', wave);
  if (twoHanded) {
    drawMiniHand(lWr[0], lWr[1], '#f472b6', wave2);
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

  // Animate Digital ISL Avatar on canvas whenever no .mp4 video is playing
  useEffect(() => {
    if (videoAvailable || !matched || matched.glosses.length === 0) return;
    let rafId = 0;
    const start = performance.now();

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

      const expression = inferAvatarExpression(finalDoctorText);
      drawAvatarFrame(ctx, canvas.width, canvas.height, currentGloss, phaseT, recordedPose, expression);
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, [videoAvailable, matched, activeGlossIdx, glossPoses, finalDoctorText]);

  const activeGloss = matched?.glosses[activeGlossIdx % Math.max(1, matched.glosses.length)];

  return (
    <section
      style={{
        padding: '16px',
        borderRadius: '14px',
        background: 'rgba(15, 23, 42, 0.9)',
        border: '1px solid rgba(52, 211, 153, 0.3)',
        display: 'flex',
        flexDirection: 'column',
        gap: '12px',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '13px', fontWeight: 700, color: '#34d399' }}>
        {videoAvailable ? <Film size={15} /> : <Hand size={15} />}
        <span>
          ISL Sign Output ({videoAvailable ? 'Preloaded Local Video' : 'Digital ISL Avatar + Gloss Sequence'})
        </span>
      </div>

      {!matched || matched.glosses.length === 0 ? (
        <div style={{ color: '#64748b', fontSize: '14px', padding: '12px 0' }}>
          Doctor&apos;s instructions will play here in ISL with the digital signing avatar.
        </div>
      ) : videoAvailable && matched.isl_video ? (
        <video
          key={matched.isl_video}
          src={matched.isl_video}
          autoPlay
          loop
          muted
          playsInline
          style={{ width: '100%', maxHeight: '220px', borderRadius: '10px', background: '#000' }}
        />
      ) : (
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '16px' }}>
          <div style={{ position: 'relative', borderRadius: '12px', overflow: 'hidden', border: '1px solid rgba(52, 211, 153, 0.35)' }}>
            <canvas ref={canvasRef} width={260} height={190} style={{ display: 'block' }} />
            {activeGloss && (
              <div
                style={{
                  position: 'absolute',
                  bottom: '8px',
                  left: '8px',
                  right: '8px',
                  textAlign: 'center',
                  fontSize: '12px',
                  fontWeight: 800,
                  color: '#a7f3d0',
                  background: 'rgba(2, 6, 23, 0.75)',
                  padding: '3px 8px',
                  borderRadius: '6px',
                }}
              >
                Signing: {activeGloss} {glossPoses[activeGloss] ? '(Recorded Pose)' : '(Avatar)'}
              </div>
            )}
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', flex: 1 }}>
            {matched.glosses.map((gloss, idx) => {
              const active = idx === activeGlossIdx;
              return (
                <div
                  key={`${gloss}-${idx}`}
                  style={{
                    padding: '10px 16px',
                    borderRadius: '10px',
                    fontWeight: 800,
                    fontSize: '16px',
                    letterSpacing: '0.04em',
                    background: active ? '#10b981' : '#020617',
                    color: active ? '#022c22' : '#94a3b8',
                    border: active ? '2px solid #6ee7b7' : '1px solid rgba(148, 163, 184, 0.25)',
                    transition: 'all 150ms ease',
                  }}
                >
                  {gloss}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
