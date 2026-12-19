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

/* --------------------------------------------------------------------------
 * 3D-aware upper-body ISL signing avatar
 * Avatar space: origin at the base of the neck, +x = screen right,
 * +y = up, +z = toward the viewer. One unit ~= half a shoulder span.
 * ------------------------------------------------------------------------ */

type HandShape = {
  thumb: number;
  index: number;
  middle: number;
  ring: number;
  pinky: number;
  /** Extra outward fan angle (radians) between outer fingers and middle axis. */
  splay: number;
};

type Vec3 = [number, number, number];
type OrganZone =
  | 'head'
  | 'eye'
  | 'ear'
  | 'nose'
  | 'mouth'
  | 'throat'
  | 'chest'
  | 'heart'
  | 'stomach'
  | 'back'
  | 'hand'
  | 'leg';

const SHAPES: Record<string, HandShape> = {
  open: { thumb: 1, index: 1, middle: 1, ring: 1, pinky: 1, splay: 0.24 },
  flat: { thumb: 0.85, index: 1, middle: 1, ring: 1, pinky: 1, splay: 0.09 },
  fist: { thumb: 0.25, index: 0.08, middle: 0.08, ring: 0.08, pinky: 0.08, splay: 0.05 },
  point: { thumb: 0.25, index: 1, middle: 0.08, ring: 0.08, pinky: 0.08, splay: 0.08 },
  peace: { thumb: 0.25, index: 1, middle: 1, ring: 0.08, pinky: 0.08, splay: 0.2 },
  cshape: { thumb: 0.65, index: 0.58, middle: 0.58, ring: 0.58, pinky: 0.58, splay: 0.1 },
  wshape: { thumb: 0.22, index: 1, middle: 1, ring: 1, pinky: 0.08, splay: 0.24 },
  thumb: { thumb: 1, index: 0.08, middle: 0.08, ring: 0.08, pinky: 0.08, splay: 0.04 },
  relax: { thumb: 0.72, index: 0.82, middle: 0.84, ring: 0.8, pinky: 0.76, splay: 0.15 },
  bunch: { thumb: 0.62, index: 0.52, middle: 0.52, ring: 0.52, pinky: 0.52, splay: 0.06 },
};

interface HandKey {
  t: number;
  pos: Vec3;
  /** Hand rotation in radians (0 = fingers pointing straight up). */
  ang: number;
  shape: HandShape;
  /** True draws the palm side with a clear crease; false draws the back of hand. */
  palm: boolean;
}

type QuestionKind = 'statement' | 'yn_question' | 'wh_question';

interface SignDef {
  right?: HandKey[];
  left?: HandKey[];
  organ?: OrganZone;
  headMotion?: 'nod' | 'shake' | 'tilt';
  expression?: QuestionKind;
}

const UP = 0;
const R = Math.PI / 2;
const L = -Math.PI / 2;
const D = Math.PI;
const UL = -0.35;
const UR = 0.35;
const DL = -Math.PI * 0.78;

const U = (
  t: number,
  x: number,
  y: number,
  z: number,
  ang: number,
  shape: string,
  palm = true
): HandKey => ({
  t,
  pos: [x, y, z],
  ang,
  shape: SHAPES[shape] ?? SHAPES.open,
  palm,
});

// Relaxed neutral pose anchored slightly forward & low so arms bend naturally
// and wrists take a short arc to every sign target.
const REST_R: HandKey = U(0, 0.56, -0.78, 0.18, 0.18, 'relax', true);
const REST_L: HandKey = U(0, -0.56, -0.78, 0.18, -0.18, 'relax', true);

/* Focused ISL vocabulary: basic organs/body parts + essential clinical
 * communication words. Screen-right (`right`) is the dominant signing hand. */
const SIGN_LIBRARY: Record<string, SignDef> = {
  // --- Basic organs & body parts ---
  HEAD: {
    organ: 'head',
    right: [
      U(0, 0.34, 0.42, 0.28, UL, 'point'),
      U(0.45, 0.23, 0.46, 0.22, UL, 'point'),
      U(0.7, 0.27, 0.44, 0.24, UL, 'point'),
      U(1, 0.23, 0.46, 0.22, UL, 'point'),
    ],
  },
  EYE: {
    organ: 'eye',
    right: [
      U(0, 0.28, 0.34, 0.3, UL, 'point'),
      U(0.5, 0.14, 0.39, 0.28, UL, 'point'),
      U(1, 0.18, 0.37, 0.28, UL, 'point'),
    ],
  },
  EAR: {
    organ: 'ear',
    right: [
      U(0, 0.4, 0.34, 0.22, UL, 'point'),
      U(0.5, 0.28, 0.38, 0.18, UL, 'point'),
      U(1, 0.32, 0.36, 0.2, UL, 'point'),
    ],
  },
  NOSE: {
    organ: 'nose',
    right: [
      U(0, 0.16, 0.24, 0.34, UP, 'point'),
      U(0.5, 0.04, 0.33, 0.32, UP, 'point'),
      U(1, 0.08, 0.3, 0.32, UP, 'point'),
    ],
  },
  MOUTH: {
    organ: 'mouth',
    right: [
      U(0, 0.18, 0.14, 0.34, UL, 'point'),
      U(0.5, 0.08, 0.25, 0.32, UL, 'point'),
      U(1, 0.12, 0.22, 0.32, UL, 'point'),
    ],
  },
  THROAT: {
    organ: 'throat',
    right: [
      U(0, 0.2, -0.02, 0.3, UL, 'cshape'),
      U(0.5, 0.06, 0.04, 0.28, L, 'cshape'),
      U(1, 0.12, 0.0, 0.28, L, 'cshape'),
    ],
  },
  CHEST: {
    organ: 'chest',
    right: [
      U(0, 0.16, -0.34, 0.34, UL, 'flat', false),
      U(0.5, 0.04, -0.38, 0.28, L, 'flat', false),
      U(1, 0.08, -0.36, 0.3, UL, 'flat', false),
    ],
  },
  HEART: {
    organ: 'heart',
    right: [
      U(0, 0.24, -0.32, 0.3, UL, 'flat', false),
      U(0.45, 0.17, -0.34, 0.28, UL, 'open', false),
      U(0.75, 0.17, -0.34, 0.26, UL, 'flat', false),
      U(1, 0.17, -0.34, 0.28, UL, 'open', false),
    ],
  },
  STOMACH: {
    organ: 'stomach',
    right: [
      U(0, 0.08, -0.62, 0.32, L, 'flat', false),
      U(0.33, -0.04, -0.66, 0.32, L, 'flat', false),
      U(0.66, 0.02, -0.76, 0.32, DL, 'flat', false),
      U(1, 0.1, -0.66, 0.32, L, 'flat', false),
    ],
  },
  BACK: {
    organ: 'back',
    headMotion: 'tilt',
    right: [
      U(0, 0.44, -0.2, 0.18, UL, 'flat', false),
      U(0.5, 0.42, 0.04, -0.08, L, 'flat', false),
      U(1, 0.44, -0.14, 0.1, UL, 'flat', false),
    ],
  },
  HAND: {
    organ: 'hand',
    left: [U(0, -0.22, -0.46, 0.38, R, 'open', true), U(1, -0.22, -0.46, 0.38, R, 'open', true)],
    right: [
      U(0, 0.14, -0.38, 0.42, DL, 'point'),
      U(0.5, -0.02, -0.46, 0.4, L, 'point'),
      U(1, 0.08, -0.42, 0.42, DL, 'point'),
    ],
  },
  LEG: {
    organ: 'leg',
    right: [
      U(0, 0.28, -0.62, 0.32, D, 'point'),
      U(0.5, 0.3, -0.88, 0.32, D, 'point'),
      U(1, 0.28, -0.72, 0.32, D, 'point'),
    ],
    left: [
      U(0, -0.28, -0.62, 0.32, D, 'point'),
      U(0.5, -0.3, -0.88, 0.32, D, 'point'),
      U(1, -0.28, -0.72, 0.32, D, 'point'),
    ],
  },

  // --- Core communication & clinical signs ---
  I: {
    right: [
      U(0, 0.22, -0.26, 0.36, L, 'point'),
      U(0.5, 0.06, -0.32, 0.3, L, 'point'),
      U(1, 0.12, -0.3, 0.32, L, 'point'),
    ],
  },
  YOU: {
    right: [
      U(0, 0.24, -0.28, 0.36, UP, 'point'),
      U(0.5, 0.22, -0.22, 0.54, UP, 'point'),
      U(1, 0.24, -0.26, 0.42, UP, 'point'),
    ],
  },
  HELLO: {
    right: [
      U(0, 0.48, 0.28, 0.32, UL, 'open'),
      U(0.33, 0.56, 0.3, 0.32, UR, 'open'),
      U(0.66, 0.44, 0.28, 0.32, UL, 'open'),
      U(1, 0.52, 0.28, 0.32, UR, 'open'),
    ],
  },
  HOWAREYOU: {
    headMotion: 'tilt',
    right: [
      U(0, 0.28, -0.44, 0.3, UR, 'open'),
      U(0.5, 0.44, -0.3, 0.4, UR, 'open'),
      U(1, 0.32, -0.36, 0.34, UR, 'open'),
    ],
    left: [
      U(0, -0.28, -0.44, 0.3, UL, 'open'),
      U(0.5, -0.44, -0.3, 0.4, UL, 'open'),
      U(1, -0.32, -0.36, 0.34, UL, 'open'),
    ],
  },
  THANKYOU: {
    right: [
      U(0, 0.14, 0.18, 0.36, UL, 'flat'),
      U(0.5, 0.26, -0.02, 0.52, UP, 'flat'),
      U(1, 0.24, -0.08, 0.48, UP, 'flat'),
    ],
  },
  PLEASE: {
    right: [
      U(0, 0.1, -0.34, 0.34, UL, 'flat', false),
      U(0.35, 0.02, -0.46, 0.32, L, 'flat', false),
      U(0.7, 0.18, -0.44, 0.32, UR, 'flat', false),
      U(1, 0.1, -0.34, 0.34, UL, 'flat', false),
    ],
  },
  SORRY: {
    headMotion: 'tilt',
    right: [
      U(0, 0.1, -0.34, 0.34, UP, 'fist', false),
      U(0.35, 0.0, -0.44, 0.34, L, 'fist', false),
      U(0.7, 0.16, -0.44, 0.34, UR, 'fist', false),
      U(1, 0.1, -0.34, 0.34, UP, 'fist', false),
    ],
  },
  YES: {
    headMotion: 'nod',
    right: [
      U(0, 0.34, -0.18, 0.36, UP, 'fist'),
      U(0.35, 0.34, -0.26, 0.42, UR, 'fist'),
      U(0.65, 0.34, -0.16, 0.36, UP, 'fist'),
      U(1, 0.34, -0.26, 0.42, UR, 'fist'),
    ],
  },
  NO: {
    headMotion: 'shake',
    right: [
      U(0, 0.26, -0.14, 0.4, UP, 'open'),
      U(0.35, 0.42, -0.14, 0.4, UR, 'open'),
      U(0.65, 0.22, -0.14, 0.4, UL, 'open'),
      U(1, 0.38, -0.14, 0.4, UR, 'open'),
    ],
  },
  HELP: {
    left: [U(0, -0.14, -0.46, 0.36, R, 'flat', true), U(1, -0.14, -0.34, 0.38, R, 'flat', true)],
    right: [
      U(0, -0.02, -0.36, 0.42, L, 'thumb', false),
      U(1, -0.02, -0.22, 0.44, L, 'thumb', false),
    ],
  },
  GOOD: {
    headMotion: 'nod',
    right: [
      U(0, 0.3, -0.28, 0.38, L, 'thumb', false),
      U(0.45, 0.28, -0.18, 0.48, L, 'thumb', false),
      U(1, 0.28, -0.2, 0.46, L, 'thumb', false),
    ],
  },
  BAD: {
    headMotion: 'shake',
    right: [
      U(0, 0.28, -0.2, 0.42, L, 'thumb', true),
      U(0.5, 0.28, -0.34, 0.46, L, 'thumb', true),
      U(1, 0.28, -0.3, 0.44, L, 'thumb', true),
    ],
  },
  ALRIGHT: {
    headMotion: 'nod',
    right: [
      U(0, 0.28, -0.26, 0.4, L, 'thumb', false),
      U(0.5, 0.28, -0.18, 0.46, L, 'thumb', false),
      U(1, 0.28, -0.24, 0.42, L, 'thumb', false),
    ],
  },
  HEALTHY: {
    headMotion: 'nod',
    right: [
      U(0, 0.26, -0.28, 0.4, L, 'thumb', false),
      U(0.5, 0.26, -0.18, 0.46, L, 'thumb', false),
      U(1, 0.26, -0.24, 0.42, L, 'thumb', false),
    ],
  },
  PAIN: {
    right: [
      U(0, 0.24, -0.4, 0.36, L, 'point'),
      U(0.35, 0.13, -0.4, 0.38, L, 'point'),
      U(0.65, 0.24, -0.4, 0.36, L, 'point'),
      U(1, 0.13, -0.4, 0.38, L, 'point'),
    ],
    left: [
      U(0, -0.24, -0.4, 0.36, R, 'point'),
      U(0.35, -0.13, -0.4, 0.38, R, 'point'),
      U(0.65, -0.24, -0.4, 0.36, R, 'point'),
      U(1, -0.13, -0.4, 0.38, R, 'point'),
    ],
  },
  FEVER: {
    organ: 'head',
    right: [
      U(0, 0.32, 0.44, 0.28, UL, 'flat', false),
      U(0.5, 0.14, 0.48, 0.26, L, 'flat', false),
      U(1, 0.18, 0.46, 0.26, L, 'flat', false),
    ],
  },
  COUGH: {
    organ: 'mouth',
    right: [
      U(0, 0.16, 0.18, 0.36, UL, 'fist'),
      U(0.35, 0.24, 0.16, 0.48, UP, 'fist'),
      U(0.65, 0.16, 0.18, 0.36, UL, 'fist'),
      U(1, 0.22, 0.16, 0.46, UP, 'fist'),
    ],
  },
  COLD: {
    right: [
      U(0, 0.26, -0.34, 0.34, UP, 'fist'),
      U(0.25, 0.32, -0.34, 0.34, UP, 'fist'),
      U(0.5, 0.22, -0.34, 0.34, UP, 'fist'),
      U(0.75, 0.32, -0.34, 0.34, UP, 'fist'),
      U(1, 0.26, -0.34, 0.34, UP, 'fist'),
    ],
    left: [
      U(0, -0.26, -0.34, 0.34, UP, 'fist'),
      U(0.25, -0.32, -0.34, 0.34, UP, 'fist'),
      U(0.5, -0.22, -0.34, 0.34, UP, 'fist'),
      U(0.75, -0.32, -0.34, 0.34, UP, 'fist'),
      U(1, -0.26, -0.34, 0.34, UP, 'fist'),
    ],
  },
  SICK: {
    organ: 'head',
    headMotion: 'tilt',
    right: [
      U(0, 0.16, 0.42, 0.28, L, 'flat', false),
      U(0.5, 0.1, -0.1, 0.34, UL, 'flat', false),
      U(1, 0.08, -0.58, 0.32, L, 'flat', false),
    ],
  },
  WATER: {
    organ: 'mouth',
    right: [
      U(0, 0.22, 0.08, 0.36, UP, 'wshape'),
      U(0.5, 0.12, 0.22, 0.36, UP, 'wshape'),
      U(1, 0.2, 0.12, 0.36, UP, 'wshape'),
    ],
  },
  DRINK: {
    organ: 'mouth',
    right: [
      U(0, 0.22, 0.02, 0.38, UP, 'cshape'),
      U(0.55, 0.14, 0.22, 0.36, UL, 'cshape'),
      U(1, 0.14, 0.24, 0.36, L, 'cshape'),
    ],
  },
  FOOD: {
    organ: 'mouth',
    right: [
      U(0, 0.2, 0.12, 0.36, UL, 'bunch'),
      U(0.35, 0.1, 0.24, 0.34, UL, 'bunch'),
      U(0.65, 0.18, 0.14, 0.36, UL, 'bunch'),
      U(1, 0.1, 0.24, 0.34, UL, 'bunch'),
    ],
  },
  MEDICINE: {
    left: [U(0, -0.18, -0.44, 0.36, R, 'open', true), U(1, -0.18, -0.44, 0.36, R, 'open', true)],
    right: [
      U(0, 0.06, -0.32, 0.42, DL, 'bunch'),
      U(0.45, -0.02, -0.42, 0.4, L, 'bunch'),
      U(0.75, 0.06, -0.34, 0.42, DL, 'bunch'),
      U(1, -0.02, -0.42, 0.4, L, 'bunch'),
    ],
  },
  DOCTOR: {
    left: [U(0, -0.22, -0.46, 0.36, UR, 'flat', true), U(1, -0.22, -0.46, 0.36, UR, 'flat', true)],
    right: [
      U(0, -0.02, -0.34, 0.44, DL, 'peace'),
      U(0.4, -0.1, -0.42, 0.42, DL, 'peace'),
      U(0.7, -0.02, -0.34, 0.44, DL, 'peace'),
      U(1, -0.1, -0.42, 0.42, DL, 'peace'),
    ],
  },
  HOSPITAL: {
    right: [
      U(0, -0.24, -0.18, 0.38, D, 'point'),
      U(0.4, -0.24, -0.46, 0.38, D, 'point'),
      U(0.6, -0.38, -0.32, 0.38, R, 'point'),
      U(1, -0.1, -0.32, 0.38, R, 'point'),
    ],
  },
  MORE: {
    right: [
      U(0, 0.28, -0.42, 0.34, L, 'bunch'),
      U(0.5, 0.1, -0.42, 0.36, L, 'bunch'),
      U(1, 0.24, -0.42, 0.34, L, 'bunch'),
    ],
    left: [
      U(0, -0.28, -0.42, 0.34, R, 'bunch'),
      U(0.5, -0.1, -0.42, 0.36, R, 'bunch'),
      U(1, -0.24, -0.42, 0.34, R, 'bunch'),
    ],
  },
  WAIT: {
    right: [
      U(0, 0.34, -0.22, 0.4, UP, 'open', true),
      U(0.5, 0.34, -0.22, 0.48, UP, 'open', true),
      U(1, 0.34, -0.22, 0.44, UP, 'open', true),
    ],
  },
  BED: {
    headMotion: 'tilt',
    right: [
      U(0, 0.32, 0.28, 0.28, UL, 'flat', true),
      U(0.5, 0.26, 0.32, 0.26, UL, 'flat', true),
      U(1, 0.26, 0.32, 0.26, UL, 'flat', true),
    ],
    left: [
      U(0, 0.16, 0.2, 0.26, UL, 'flat', false),
      U(0.5, 0.14, 0.24, 0.24, UL, 'flat', false),
      U(1, 0.14, 0.24, 0.24, UL, 'flat', false),
    ],
  },
  TODAY: {
    right: [
      U(0, 0.28, -0.32, 0.36, UP, 'open'),
      U(0.5, 0.28, -0.56, 0.36, UP, 'open'),
      U(1, 0.28, -0.48, 0.36, UP, 'open'),
    ],
    left: [
      U(0, -0.28, -0.32, 0.36, UP, 'open'),
      U(0.5, -0.28, -0.56, 0.36, UP, 'open'),
      U(1, -0.28, -0.48, 0.36, UP, 'open'),
    ],
  },
  YESTERDAY: {
    right: [
      U(0, 0.34, 0.14, 0.26, UL, 'thumb'),
      U(0.6, 0.42, 0.2, -0.02, UL, 'thumb'),
      U(1, 0.42, 0.2, -0.02, UL, 'thumb'),
    ],
  },
  MORNING: {
    right: [
      U(0, 0.34, -0.54, 0.32, UP, 'open'),
      U(0.6, 0.34, -0.1, 0.34, UP, 'open'),
      U(1, 0.34, -0.1, 0.34, UP, 'open'),
    ],
  },
  NIGHT: {
    left: [U(0, -0.22, -0.4, 0.34, R, 'flat', false), U(1, -0.22, -0.4, 0.34, R, 'flat', false)],
    right: [
      U(0, 0.22, -0.2, 0.38, DL, 'flat', false),
      U(0.6, 0.04, -0.38, 0.38, DL, 'flat', false),
      U(1, 0.04, -0.38, 0.38, DL, 'flat', false),
    ],
  },
  HAPPY: {
    right: [
      U(0, 0.24, -0.48, 0.34, UR, 'open'),
      U(0.5, 0.24, -0.24, 0.38, UR, 'open'),
      U(1, 0.24, -0.4, 0.36, UR, 'open'),
    ],
    left: [
      U(0, -0.24, -0.48, 0.34, UL, 'open'),
      U(0.5, -0.24, -0.24, 0.38, UL, 'open'),
      U(1, -0.24, -0.4, 0.36, UL, 'open'),
    ],
  },
  // --- Time & question signs (ISL-inspired) ---
  NOW: {
    right: [
      U(0, 0.28, -0.28, 0.36, UP, 'open'),
      U(0.45, 0.28, -0.56, 0.4, UP, 'open'),
      U(1, 0.28, -0.52, 0.4, UP, 'open'),
    ],
    left: [
      U(0, -0.28, -0.28, 0.36, UP, 'open'),
      U(0.45, -0.28, -0.56, 0.4, UP, 'open'),
      U(1, -0.28, -0.52, 0.4, UP, 'open'),
    ],
  },
  TIME: {
    left: [U(0, -0.22, -0.44, 0.34, R, 'flat', false), U(1, -0.22, -0.44, 0.34, R, 'flat', false)],
    right: [
      U(0, -0.02, -0.32, 0.42, DL, 'point'),
      U(0.45, -0.1, -0.42, 0.4, DL, 'point'),
      U(0.75, -0.02, -0.32, 0.42, DL, 'point'),
      U(1, -0.1, -0.42, 0.4, DL, 'point'),
    ],
  },
  QUESTION: {
    headMotion: 'tilt',
    expression: 'yn_question',
    right: [
      U(0, 0.26, -0.34, 0.38, UL, 'open', true),
      U(0.45, 0.42, -0.2, 0.46, UR, 'open', true),
      U(1, 0.38, -0.24, 0.44, UR, 'open', true),
    ],
    left: [
      U(0, -0.26, -0.34, 0.38, UR, 'open', true),
      U(0.45, -0.42, -0.2, 0.46, UL, 'open', true),
      U(1, -0.38, -0.24, 0.44, UL, 'open', true),
    ],
  },
  WHERE: {
    headMotion: 'tilt',
    expression: 'wh_question',
    right: [
      U(0, 0.26, -0.16, 0.4, UL, 'point'),
      U(0.33, 0.42, -0.16, 0.42, UR, 'point'),
      U(0.66, 0.24, -0.16, 0.42, UL, 'point'),
      U(1, 0.38, -0.16, 0.42, UR, 'point'),
    ],
  },
  WHAT: {
    headMotion: 'tilt',
    expression: 'wh_question',
    right: [
      U(0, 0.26, -0.32, 0.38, UP, 'open', true),
      U(0.35, 0.4, -0.28, 0.42, UR, 'open', true),
      U(0.7, 0.26, -0.32, 0.4, UP, 'open', true),
      U(1, 0.38, -0.28, 0.42, UR, 'open', true),
    ],
    left: [
      U(0, -0.26, -0.32, 0.38, UP, 'open', true),
      U(0.35, -0.4, -0.28, 0.42, UL, 'open', true),
      U(0.7, -0.26, -0.32, 0.4, UP, 'open', true),
      U(1, -0.38, -0.28, 0.42, UL, 'open', true),
    ],
  },
  WHEN: {
    headMotion: 'tilt',
    expression: 'wh_question',
    left: [U(0, -0.14, -0.32, 0.38, UP, 'point'), U(1, -0.14, -0.32, 0.38, UP, 'point')],
    right: [
      U(0, 0.14, -0.28, 0.42, UL, 'point'),
      U(0.45, 0.0, -0.2, 0.44, L, 'point'),
      U(0.75, -0.08, -0.34, 0.42, DL, 'point'),
      U(1, -0.12, -0.3, 0.42, L, 'point'),
    ],
  },
  WHY: {
    organ: 'head',
    headMotion: 'tilt',
    expression: 'wh_question',
    right: [
      U(0, 0.26, 0.42, 0.28, UL, 'flat'),
      U(0.55, 0.38, 0.2, 0.44, UR, 'open'),
      U(1, 0.38, 0.18, 0.44, UR, 'open'),
    ],
  },
  WHO: {
    organ: 'mouth',
    headMotion: 'tilt',
    expression: 'wh_question',
    right: [
      U(0, 0.18, 0.24, 0.34, UL, 'point'),
      U(0.35, 0.1, 0.18, 0.36, L, 'point'),
      U(0.7, 0.2, 0.22, 0.36, UP, 'point'),
      U(1, 0.14, 0.22, 0.36, UL, 'point'),
    ],
  },
  HOW: {
    headMotion: 'tilt',
    expression: 'wh_question',
    right: [
      U(0, 0.2, -0.38, 0.34, L, 'cshape', false),
      U(0.55, 0.34, -0.24, 0.44, UR, 'open', true),
      U(1, 0.34, -0.24, 0.44, UR, 'open', true),
    ],
    left: [
      U(0, -0.2, -0.38, 0.34, R, 'cshape', false),
      U(0.55, -0.34, -0.24, 0.44, UL, 'open', true),
      U(1, -0.34, -0.24, 0.44, UL, 'open', true),
    ],
  },
  HOWMANY: {
    headMotion: 'tilt',
    expression: 'wh_question',
    right: [
      U(0, 0.28, -0.32, 0.38, UP, 'bunch', true),
      U(0.45, 0.34, -0.22, 0.44, UP, 'open', true),
      U(0.7, 0.28, -0.32, 0.4, UP, 'bunch', true),
      U(1, 0.34, -0.22, 0.44, UP, 'open', true),
    ],
  },
  DAY: {
    right: [
      U(0, 0.28, -0.36, 0.36, UP, 'point'),
      U(0.6, 0.42, -0.18, 0.36, UR, 'point'),
      U(1, 0.42, -0.18, 0.36, UR, 'point'),
    ],
  },
};

const DEFAULT_SIGN: SignDef = {
  right: [
    U(0, 0.36, -0.42, 0.32, UP, 'relax'),
    U(0.5, 0.24, -0.26, 0.42, UL, 'open'),
    U(1, 0.32, -0.36, 0.36, UP, 'relax'),
  ],
};

/* --------------------------------------------------------------------------
 * Gloss extraction — map spoken clinical English into basic ISL glosses.
 * ------------------------------------------------------------------------ */

const STOP_WORDS = new Set([
  'A', 'AN', 'THE', 'IS', 'ARE', 'AM', 'WAS', 'WERE', 'BE', 'BEEN', 'BEING',
  'TO', 'OF', 'AND', 'OR', 'IN', 'ON', 'AT', 'FOR', 'FROM', 'WITH', 'BY', 'AS',
  'IT', 'THAT', 'THIS', 'THESE', 'THOSE', 'MY', 'YOUR', 'HIS', 'HER', 'ITS',
  'OUR', 'THEIR', 'HAVE', 'HAS', 'HAD', 'DO', 'DOES', 'DID', 'WILL', 'WOULD',
  'CAN', 'COULD', 'SHOULD', 'MAY', 'MIGHT', 'MUST', 'TAKE', 'TAKING',
  'VERY', 'SO', 'IF', 'THEN', 'THERE', 'HERE', 'ABOUT', 'JUST', 'FEEL',
  'FEELING', 'ANY', 'DOING', 'GET', 'RIGHT', 'START', 'STARTED',
]);

const YN_AUX_LEAD = new Set([
  'DO', 'DOES', 'DID', 'IS', 'ARE', 'AM', 'WAS', 'WERE',
  'HAVE', 'HAS', 'HAD', 'CAN', 'COULD', 'WILL', 'WOULD', 'SHOULD', 'MAY',
]);

const WH_WORDS = new Set(['WHAT', 'WHERE', 'WHEN', 'WHY', 'WHO', 'WHICH', 'HOW', 'HOWMANY']);

const SYNONYMS: Record<string, string> = {
  // Organs / body parts
  TUMMY: 'STOMACH', BELLY: 'STOMACH', ABDOMEN: 'STOMACH', GUT: 'STOMACH', STOMACHACHE: 'STOMACH',
  HEADACHE: 'HEAD', HEADS: 'HEAD', SKULL: 'HEAD', FOREHEAD: 'HEAD',
  EYES: 'EYE', VISION: 'EYE', SIGHT: 'EYE',
  EARS: 'EAR', HEARING: 'EAR',
  NOSES: 'NOSE',
  TEETH: 'MOUTH', TOOTH: 'MOUTH', TOOTHACHE: 'MOUTH', TONGUE: 'MOUTH', LIPS: 'MOUTH', JAW: 'MOUTH',
  NECK: 'THROAT', THROATS: 'THROAT', SWALLOW: 'THROAT',
  CHESTS: 'CHEST', LUNG: 'CHEST', LUNGS: 'CHEST', BREATHE: 'CHEST', BREATH: 'CHEST', BREATHING: 'CHEST',
  HEARTS: 'HEART', PULSE: 'HEART', HEARTBEAT: 'HEART',
  BACKS: 'BACK', BACKACHE: 'BACK', SPINE: 'BACK',
  ARM: 'HAND', ARMS: 'HAND', WRIST: 'HAND', HANDS: 'HAND', FINGER: 'HAND', FINGERS: 'HAND',
  LEGS: 'LEG', KNEE: 'LEG', KNEES: 'LEG', FOOT: 'LEG', FEET: 'LEG', ANKLE: 'LEG',
  // Basic communication & clinical words
  HURT: 'PAIN', HURTS: 'PAIN', HURTING: 'PAIN', ACHE: 'PAIN', ACHES: 'PAIN', ACHING: 'PAIN', PAINFUL: 'PAIN',
  FEVERISH: 'FEVER', TEMPERATURE: 'FEVER',
  COUGHING: 'COUGH',
  THANKS: 'THANKYOU', THANK: 'THANKYOU',
  HI: 'HELLO', HEY: 'HELLO',
  ILL: 'SICK', UNWELL: 'SICK',
  GLAD: 'HAPPY',
  WELL: 'HEALTHY',
  FINE: 'GOOD', OKAY: 'GOOD', OK: 'GOOD', BETTER: 'GOOD',
  WORSE: 'BAD',
  DOC: 'DOCTOR', NURSE: 'DOCTOR',
  CLINIC: 'HOSPITAL', WARD: 'HOSPITAL',
  TABLET: 'MEDICINE', TABLETS: 'MEDICINE', PILL: 'MEDICINE', PILLS: 'MEDICINE', MEDICINES: 'MEDICINE', MED: 'MEDICINE', MEDS: 'MEDICINE',
  WATERS: 'WATER', THIRSTY: 'WATER',
  DRINKS: 'DRINK', DRINKING: 'DRINK',
  EAT: 'FOOD', EATING: 'FOOD', MEAL: 'FOOD', HUNGRY: 'FOOD',
  REST: 'BED', SLEEP: 'BED', SLEEPY: 'BED',
  NOPE: 'NO', NOT: 'NO', DONT: 'NO', NEVER: 'NO',
  YEAH: 'YES', YEP: 'YES', SURE: 'YES',
  STOP: 'WAIT', HOLD: 'WAIT', MOMENT: 'WAIT',
  ASSIST: 'HELP', EMERGENCY: 'HELP',
  APOLOGIZE: 'SORRY',
  CURRENTLY: 'NOW', PRESENTLY: 'NOW',
  DAYS: 'DAY', WEEK: 'DAY',
  LONG: 'TIME', DURATION: 'TIME',
};

function parseDoctorUtterance(text: string): { glosses: string[]; questionKind: QuestionKind } {
  const trimmed = text.trim();
  const hasQuestionMark = trimmed.endsWith('?');
  const cleaned = trimmed
    .toUpperCase()
    .replace(/\bHOW\s+ARE\s+YOU\b/g, 'HOWAREYOU')
    .replace(/\bHOW\s+MANY\b/g, 'HOWMANY')
    .replace(/\bHOW\s+MUCH\b/g, 'HOWMANY')
    .replace(/\bHOW\s+LONG\b/g, 'TIME HOW')
    .replace(/\bRIGHT\s+NOW\b/g, 'NOW')
    .replace(/[^A-Z0-9\s]/g, '');

  const words = cleaned.split(/\s+/).filter(Boolean);
  if (words.length === 0) return { glosses: [], questionKind: 'statement' };

  const whGlosses: string[] = [];
  const bodyGlosses: string[] = [];
  for (const w of words) {
    if (WH_WORDS.has(w)) {
      if (!whGlosses.includes(w)) whGlosses.push(w);
      continue;
    }
    if (STOP_WORDS.has(w)) continue;
    const gloss = SYNONYMS[w] ?? w;
    if (!gloss) continue;
    if (bodyGlosses[bodyGlosses.length - 1] === gloss) continue;
    bodyGlosses.push(gloss);
  }

  // WH-questions follow ISL WH-final word order: e.g. "Where is the pain?" -> ["PAIN", "WHERE"]
  if (whGlosses.length > 0) {
    return {
      glosses: [...bodyGlosses, ...whGlosses].slice(0, 6),
      questionKind: 'wh_question',
    };
  }

  // Special greeting shortcut ("How are you?") keeps its natural friendly question expression.
  if (words.includes('HOWAREYOU')) {
    return {
      glosses: bodyGlosses.slice(0, 6),
      questionKind: 'yn_question',
    };
  }

  // Yes/No questions: detected by leading auxiliary verb (even when Chrome STT omits '?') or trailing '?'.
  const isYnQuestion = hasQuestionMark || YN_AUX_LEAD.has(words[0]);
  if (isYnQuestion) {
    const trimmedBody = bodyGlosses.slice(0, 5);
    return {
      glosses: [...trimmedBody, 'QUESTION'],
      questionKind: 'yn_question',
    };
  }

  return {
    glosses: bodyGlosses.slice(0, 6),
    questionKind: 'statement',
  };
}

/* --------------------------------------------------------------------------
 * Geometry, shortest-arc interpolation & 3D IK
 * ------------------------------------------------------------------------ */

function smoothstep(v: number): number {
  const t = Math.max(0, Math.min(1, v));
  return t * t * (3 - 2 * t);
}

function lerp(a: number, b: number, f: number): number {
  return a + (b - a) * f;
}

/** Shortest-arc angular interpolation so wrists never spin 290° backwards. */
function lerpAngle(a: number, b: number, f: number): number {
  const diff = ((((b - a) % (Math.PI * 2)) + Math.PI * 3) % (Math.PI * 2)) - Math.PI;
  return a + diff * f;
}

function lerpShape(a: HandShape, b: HandShape, f: number): HandShape {
  return {
    thumb: lerp(a.thumb, b.thumb, f),
    index: lerp(a.index, b.index, f),
    middle: lerp(a.middle, b.middle, f),
    ring: lerp(a.ring, b.ring, f),
    pinky: lerp(a.pinky, b.pinky, f),
    splay: lerp(a.splay, b.splay, f),
  };
}

function lerpKey(a: HandKey, b: HandKey, f: number): HandKey {
  return {
    t: b.t,
    pos: [lerp(a.pos[0], b.pos[0], f), lerp(a.pos[1], b.pos[1], f), lerp(a.pos[2], b.pos[2], f)],
    ang: lerpAngle(a.ang, b.ang, f),
    shape: lerpShape(a.shape, b.shape, f),
    palm: f < 0.5 ? a.palm : b.palm,
  };
}

function sampleKeys(keys: HandKey[], t: number): HandKey {
  if (keys.length === 1) return keys[0];
  const tc = Math.max(0, Math.min(1, t));
  for (let i = 0; i < keys.length - 1; i++) {
    const a = keys[i];
    const b = keys[i + 1];
    if (tc >= a.t && tc <= b.t) {
      const span = b.t - a.t || 1;
      const f = smoothstep((tc - a.t) / span);
      return lerpKey(a, b, f);
    }
  }
  return keys[keys.length - 1];
}

function sampleHand(keys: HandKey[] | undefined, t: number, rest: HandKey): HandKey {
  if (!keys || keys.length === 0) return rest;
  const target = sampleKeys(keys, t);
  const rampIn = smoothstep(t / 0.18);
  const rampOut = smoothstep((1 - t) / 0.18);
  return lerpKey(rest, target, rampIn * rampOut);
}

/** 3D two-bone IK with natural downward-outward elbow pole vector so arms
 * foreshorten naturally toward the camera instead of snapping in 2D. */
function solveElbow3D(s: Vec3, w: Vec3, l1: number, l2: number, side: number): Vec3 {
  const dx = w[0] - s[0];
  const dy = w[1] - s[1];
  const dz = w[2] - s[2];
  const rawDist = Math.hypot(dx, dy, dz) || 1e-4;
  const dist = Math.min(l1 + l2 - 0.015, Math.max(0.24, rawDist));

  const ux = dx / rawDist;
  const uy = dy / rawDist;
  const uz = dz / rawDist;

  // Law of cosines distance along S -> W axis.
  const along = (l1 * l1 + dist * dist - l2 * l2) / (2 * dist);
  const perp = Math.sqrt(Math.max(0, l1 * l1 - along * along));

  // Preferred elbow bend direction: strongly outward and slightly downward so
  // raised face/head signs form a clean side triangle instead of crossing the face.
  let px = side * 1.3;
  let py = -0.75;
  let pz = 0.0;
  const dot = px * ux + py * uy + pz * uz;
  px -= dot * ux;
  py -= dot * uy;
  pz -= dot * uz;
  const pLen = Math.hypot(px, py, pz) || 1;
  px /= pLen;
  py /= pLen;
  pz /= pLen;

  return [
    s[0] + ux * along + px * perp,
    s[1] + uy * along + py * perp,
    s[2] + uz * along + pz * perp,
  ];
}

/* --------------------------------------------------------------------------
 * Palette + drawing helpers
 * ------------------------------------------------------------------------ */

interface Palette {
  bg: string;
  surface: string;
  skin: string;
  skinShade: string;
  skinLight: string;
  hair: string;
  shirt: string;
  shirtShade: string;
  eye: string;
  accent: string;
}

function readPalette(): Palette {
  const fallback: Palette = {
    bg: '#0f172a',
    surface: '#334155',
    skin: '#f0c49a',
    skinShade: '#b87d52',
    skinLight: '#f8d7b6',
    hair: '#1e2433',
    shirt: '#0d7f76',
    shirtShade: '#08534e',
    eye: '#141923',
    accent: '#2dd4bf',
  };
  if (typeof window === 'undefined' || typeof document === 'undefined') return fallback;
  const styles = getComputedStyle(document.documentElement);
  const token = (name: string) => styles.getPropertyValue(name).trim();
  return {
    ...fallback,
    bg: token('--video-bg') || fallback.bg,
    surface: token('--ink-secondary') || fallback.surface,
    shirt: token('--accent-secondary') || fallback.shirt,
    accent: token('--accent-secondary-live') || fallback.accent,
  };
}

function strokeTaperedLimb(
  ctx: CanvasRenderingContext2D,
  a: [number, number],
  b: [number, number],
  wA: number,
  wB: number,
  fill: string,
  outline: string,
  outlineW: number
): void {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len = Math.hypot(dx, dy) || 1;
  const nx = -dy / len;
  const ny = dx / len;
  const rA = wA / 2;
  const rB = wB / 2;

  ctx.beginPath();
  ctx.moveTo(a[0] + nx * rA, a[1] + ny * rA);
  ctx.lineTo(b[0] + nx * rB, b[1] + ny * rB);
  ctx.arc(b[0], b[1], rB, Math.atan2(ny, nx), Math.atan2(-ny, -nx), false);
  ctx.lineTo(a[0] - nx * rA, a[1] - ny * rA);
  ctx.arc(a[0], a[1], rA, Math.atan2(-ny, -nx), Math.atan2(ny, nx), false);
  ctx.closePath();

  if (outlineW > 0) {
    ctx.strokeStyle = outline;
    ctx.lineWidth = outlineW;
    ctx.lineJoin = 'round';
    ctx.stroke();
  }
  ctx.fillStyle = fill;
  ctx.fill();
}

function dot(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, color: string): void {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(x, y, Math.max(0.5, r), 0, Math.PI * 2);
  ctx.fill();
}

/* One clearly separated, tapered finger with natural fan angle.
 * When curled (`extension` near 0), it tucks cleanly down over the knuckle
 * pad instead of jutting awkwardly off the top of the palm. */
function drawFinger(
  ctx: CanvasRenderingContext2D,
  bx: number,
  by: number,
  len: number,
  baseW: number,
  baseAngle: number,
  extension: number,
  palette: Palette
): void {
  const outline = Math.max(0.7, baseW * 0.22);

  if (extension < 0.28) {
    // Tucked curled finger pad sitting cleanly at the knuckle ridge.
    const padH = baseW * 1.45;
    ctx.save();
    ctx.translate(bx, by + padH * 0.15);
    ctx.rotate(baseAngle * 0.25);
    ctx.beginPath();
    ctx.roundRect(-baseW * 0.56, -baseW * 0.2, baseW * 1.12, padH, baseW * 0.5);
    ctx.fillStyle = palette.skinShade;
    ctx.fill();
    ctx.beginPath();
    ctx.roundRect(-baseW * 0.44, -baseW * 0.08, baseW * 0.88, padH * 0.72, baseW * 0.4);
    ctx.fillStyle = palette.skin;
    ctx.fill();
    ctx.restore();
    return;
  }

  // Slight outward splay scaled by how extended the finger is.
  const openRatio = Math.min(1, (extension - 0.28) / 0.72);
  const segs = [0.46, 0.31, 0.23];
  const bendTotal = (1 - extension) * 0.55;
  let px = bx;
  let py = by;
  let phi = baseAngle * (0.35 + 0.65 * openRatio);
  let curLen = len * (0.42 + 0.58 * openRatio);
  let w = baseW;

  for (let i = 0; i < segs.length; i++) {
    const segLen = curLen * segs[i];
    const nextW = w * 0.88;
    const nx = px + Math.sin(phi) * segLen;
    const ny = py - Math.cos(phi) * segLen;
    strokeTaperedLimb(ctx, [px, py], [nx, ny], w, nextW, palette.skin, palette.skinShade, outline);
    px = nx;
    py = ny;
    w = nextW;
    phi += bendTotal * 0.45 * (baseAngle < 0 ? -1 : 1);
  }
}

/* Anatomically mirrored hand in local space (wrist at origin, fingers toward -y).
 * Fingers have guaranteed negative space (~35–40% of pitch) so digits never merge. */
function drawHand(
  ctx: CanvasRenderingContext2D,
  wx: number,
  wy: number,
  u: number,
  ang: number,
  shape: HandShape,
  side: number,
  palm: boolean,
  palette: Palette
): void {
  const palmW = 0.29 * u;
  const palmH = 0.24 * u;
  const fingerLen = 0.31 * u;
  const fingerW = 0.036 * u;
  const half = palmW / 2;
  const ky = -palmH;

  ctx.save();
  ctx.translate(wx, wy);
  ctx.rotate(ang);
  // Mirror local X by arm side AND palm orientation so the thumb sits on the
  // anatomically correct medial/top edge for both palm-forward and back-of-hand
  // views (e.g. flat palm across stomach or thumbs-up/down).
  ctx.scale(palm ? side : -side, 1);
  ctx.lineJoin = 'round';

  // Palm silhouette: tapered wrist flaring smoothly to slightly arched knuckles.
  ctx.beginPath();
  ctx.moveTo(-half * 0.62, 0.02 * u);
  ctx.quadraticCurveTo(-half * 1.02, ky * 0.45, -half * 0.96, ky * 0.96);
  ctx.quadraticCurveTo(0, ky - 0.055 * u, half * 0.96, ky * 0.96);
  ctx.quadraticCurveTo(half * 1.02, ky * 0.45, half * 0.62, 0.02 * u);
  ctx.closePath();
  ctx.fillStyle = palm ? palette.skin : palette.skinLight;
  ctx.fill();
  ctx.strokeStyle = palette.skinShade;
  ctx.lineWidth = Math.max(1, 0.014 * u);
  ctx.stroke();

  // Four well-spaced fingers (thumb-side index -> outer pinky).
  // Pitch = 0.28 * palmW = 0.081*u; finger stroke ~= 0.044*u -> crisp open gaps.
  const xs = [-0.42, -0.14, 0.14, 0.42].map((f) => f * palmW);
  const ext = [shape.index, shape.middle, shape.ring, shape.pinky];
  const scale = [0.95, 1.04, 0.96, 0.8];
  const baseAngles = [-shape.splay, -shape.splay * 0.34, shape.splay * 0.34, shape.splay * 1.05];
  for (let i = 0; i < 4; i++) {
    const knuckleY = ky - (i === 1 || i === 2 ? 0.018 * u : 0);
    drawFinger(
      ctx,
      xs[i],
      knuckleY,
      fingerLen * scale[i],
      fingerW * (i === 3 ? 0.88 : 1),
      baseAngles[i],
      ext[i],
      palette
    );
  }

  // Two-segment opposed thumb on the medial (-x) side.
  const thumbLen = fingerLen * 0.82;
  const thumbW = fingerW * 1.32;
  const thumbOutline = Math.max(0.8, thumbW * 0.22);
  const tOpen = shape.thumb;
  const isThumbsUpPose =
    tOpen > 0.85 && shape.index < 0.25 && shape.middle < 0.25 && shape.ring < 0.25;
  const tBaseAng = isThumbsUpPose ? -1.32 : -0.82 - (1 - tOpen) * 0.45;
  const t0: [number, number] = [-half * 0.72, ky * 0.36];
  const t1: [number, number] = [
    t0[0] + Math.sin(tBaseAng) * thumbLen * 0.56,
    t0[1] - Math.cos(tBaseAng) * thumbLen * 0.56,
  ];
  const t2Ang = isThumbsUpPose ? -1.48 : tBaseAng + (tOpen > 0.7 ? 0.22 : 0.9);
  const t2: [number, number] = [
    t1[0] + Math.sin(t2Ang) * thumbLen * 0.48,
    t1[1] - Math.cos(t2Ang) * thumbLen * 0.48,
  ];
  strokeTaperedLimb(ctx, t0, t1, thumbW * 1.15, thumbW, palette.skin, palette.skinShade, thumbOutline);
  strokeTaperedLimb(ctx, t1, t2, thumbW, thumbW * 0.84, palette.skin, palette.skinShade, thumbOutline);

  // Subtle palm crease (palm side only) or knuckle highlights (back of hand).
  if (palm) {
    ctx.strokeStyle = palette.skinShade;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = Math.max(0.9, 0.011 * u);
    ctx.beginPath();
    ctx.moveTo(-half * 0.5, ky * 0.56);
    ctx.quadraticCurveTo(0, ky * 0.44, half * 0.46, ky * 0.62);
    ctx.stroke();
    ctx.globalAlpha = 1;
  } else {
    ctx.fillStyle = palette.skinShade;
    ctx.globalAlpha = 0.35;
    for (let i = 0; i < 4; i++) {
      dot(ctx, xs[i], ky * 0.92, fingerW * 0.42, palette.skinShade);
    }
    ctx.globalAlpha = 1;
  }

  ctx.restore();
}

function drawOrganIndicator(
  ctx: CanvasRenderingContext2D,
  organ: OrganZone,
  project: (p: Vec3) => [number, number, number],
  u: number,
  elapsed: number,
  palette: Palette
): void {
  const pulse = 0.5 + 0.5 * Math.sin(elapsed * 5.2);
  let target: Vec3 = [0, -0.35, 0.1];
  let r = 0.16 * u;
  switch (organ) {
    case 'head':
      target = [0, 0.5, 0.08];
      r = 0.28 * u;
      break;
    case 'eye':
      target = [0.09, 0.43, 0.12];
      r = 0.09 * u;
      break;
    case 'ear':
      target = [0.25, 0.42, 0.08];
      r = 0.09 * u;
      break;
    case 'nose':
      target = [0, 0.37, 0.16];
      r = 0.08 * u;
      break;
    case 'mouth':
      target = [0, 0.28, 0.14];
      r = 0.11 * u;
      break;
    case 'throat':
      target = [0, 0.08, 0.12];
      r = 0.13 * u;
      break;
    case 'chest':
      target = [0, -0.38, 0.12];
      r = 0.24 * u;
      break;
    case 'heart':
      target = [0.14, -0.36, 0.12];
      r = 0.16 * u;
      break;
    case 'stomach':
      target = [0, -0.68, 0.12];
      r = 0.22 * u;
      break;
    case 'back':
      target = [0.42, -0.22, -0.05];
      r = 0.17 * u;
      break;
    case 'hand':
      target = [-0.22, -0.46, 0.38];
      r = 0.19 * u;
      break;
    case 'leg':
      target = [0, -0.84, 0.15];
      r = 0.22 * u;
      break;
  }

  const [x, y] = project(target);
  ctx.save();
  ctx.strokeStyle = palette.accent;
  ctx.globalAlpha = 0.42 + pulse * 0.42;
  ctx.lineWidth = Math.max(1.5, 0.022 * u);
  ctx.beginPath();
  ctx.arc(x, y, r * (0.94 + pulse * 0.14), 0, Math.PI * 2);
  ctx.stroke();

  ctx.globalAlpha = 0.12 + pulse * 0.08;
  ctx.fillStyle = palette.accent;
  ctx.fill();
  ctx.restore();
}

function drawAvatar(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  gloss: string,
  t: number,
  elapsed: number,
  palette: Palette,
  sentenceKind: QuestionKind = 'statement'
): void {
  ctx.clearRect(0, 0, w, h);

  const grad = ctx.createRadialGradient(w / 2, h * 0.38, 10, w / 2, h * 0.52, w * 0.72);
  grad.addColorStop(0, palette.surface);
  grad.addColorStop(1, palette.bg);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  const camZ = 4.5;
  const focal = Math.min(w, h) * 1.9;
  const u = focal / camZ;
  const anchorY = h * 0.48;
  const project = (p: Vec3): [number, number, number] => {
    const s = focal / (camZ - p[2]);
    return [w / 2 + p[0] * s, anchorY - p[1] * s, s];
  };

  const def = SIGN_LIBRARY[gloss] ?? DEFAULT_SIGN;
  const activeExpr: QuestionKind =
    sentenceKind !== 'statement' ? sentenceKind : (def.expression ?? 'statement');
  const bob = Math.sin(elapsed * 1.6) * 1.6;
  const env = smoothstep(t / 0.18) * smoothstep((1 - t) / 0.18);
  const headNod = def.headMotion === 'nod' ? Math.sin(t * Math.PI * 4) * 5 * env : 0;
  const headShake = def.headMotion === 'shake' ? Math.sin(t * Math.PI * 4) * 7 * env : 0;
  const headTilt =
    def.headMotion === 'tilt'
      ? (activeExpr === 'wh_question' ? -0.1 : 0.1) * env
      : activeExpr === 'yn_question'
        ? 0.055
        : activeExpr === 'wh_question'
          ? -0.055
          : 0;

  const rightKey = sampleHand(def.right, t, REST_R);
  const leftKey = sampleHand(def.left, t, REST_L);

  const shR3: Vec3 = [0.46, -0.06, 0];
  const shL3: Vec3 = [-0.46, -0.06, 0];
  const elR3 = solveElbow3D(shR3, rightKey.pos, 0.56, 0.52, 1);
  const elL3 = solveElbow3D(shL3, leftKey.pos, 0.56, 0.52, -1);

  const drawTorso = () => {
    const neckL = project([-0.14, 0.1, 0]);
    const neckR = project([0.14, 0.1, 0]);
    const shL = project([-0.5, -0.06, 0]);
    const shR = project([0.5, -0.06, 0]);
    const waistL = project([-0.38, -1.08, 0]);
    const waistR = project([0.38, -1.08, 0]);
    ctx.beginPath();
    ctx.moveTo(neckL[0], neckL[1]);
    ctx.quadraticCurveTo(shL[0] + 4, shL[1] + 2, shL[0], shL[1] + 10);
    ctx.lineTo(waistL[0], waistL[1]);
    ctx.lineTo(waistR[0], waistR[1]);
    ctx.lineTo(shR[0], shR[1] + 10);
    ctx.quadraticCurveTo(shR[0] - 4, shR[1] + 2, neckR[0], neckR[1]);
    ctx.closePath();

    const shirtGrad = ctx.createLinearGradient(0, shL[1], 0, waistL[1]);
    shirtGrad.addColorStop(0, palette.shirt);
    shirtGrad.addColorStop(1, palette.shirtShade);
    ctx.fillStyle = shirtGrad;
    ctx.fill();

    // Clean V-neck collar.
    ctx.beginPath();
    ctx.moveTo(neckL[0], neckL[1]);
    ctx.lineTo((neckL[0] + neckR[0]) / 2, neckL[1] + 17);
    ctx.lineTo(neckR[0], neckR[1]);
    ctx.closePath();
    ctx.fillStyle = palette.skin;
    ctx.fill();
  };

  const drawHead = () => {
    const c = project([0, 0.44, 0]);
    const cx = c[0] + headShake;
    const cy = c[1] + bob + headNod;
    const rx = 0.24 * u;
    const ry = 0.28 * u;

    // Neck anchored solidly behind chin & collar.
    ctx.fillStyle = palette.skinShade;
    ctx.fillRect(c[0] - 0.095 * u, c[1] + ry * 0.48, 0.19 * u, 0.34 * u);

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(headTilt);

    // Ears.
    dot(ctx, -rx, ry * 0.08, rx * 0.16, palette.skinShade);
    dot(ctx, rx, ry * 0.08, rx * 0.16, palette.skinShade);

    // Face.
    ctx.fillStyle = palette.skin;
    ctx.beginPath();
    ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();

    // Hair cap.
    ctx.fillStyle = palette.hair;
    ctx.beginPath();
    ctx.ellipse(0, -ry * 0.32, rx * 1.03, ry * 0.72, 0, Math.PI, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.ellipse(0, -ry * 0.14, rx * 1.04, ry * 0.45, 0, Math.PI, Math.PI * 2);
    ctx.fill();

    // Eyebrows reflect ISL non-manual question markers:
    // - Yes/No question: raised arched brows
    // - WH-question: furrowed downward-angled brows
    ctx.strokeStyle = palette.hair;
    ctx.lineWidth = Math.max(1.3, rx * 0.085);
    ctx.lineCap = 'round';
    ctx.beginPath();
    if (activeExpr === 'yn_question') {
      ctx.moveTo(-rx * 0.52, -ry * 0.19);
      ctx.quadraticCurveTo(-rx * 0.36, -ry * 0.31, -rx * 0.2, -ry * 0.2);
      ctx.moveTo(rx * 0.2, -ry * 0.2);
      ctx.quadraticCurveTo(rx * 0.36, -ry * 0.31, rx * 0.52, -ry * 0.19);
    } else if (activeExpr === 'wh_question') {
      ctx.moveTo(-rx * 0.52, -ry * 0.14);
      ctx.lineTo(-rx * 0.18, -ry * 0.04);
      ctx.moveTo(rx * 0.18, -ry * 0.04);
      ctx.lineTo(rx * 0.52, -ry * 0.14);
    } else {
      ctx.moveTo(-rx * 0.5, -ry * 0.08);
      ctx.lineTo(-rx * 0.22, -ry * 0.1);
      ctx.moveTo(rx * 0.22, -ry * 0.1);
      ctx.lineTo(rx * 0.5, -ry * 0.08);
    }
    ctx.stroke();

    const eyeR = activeExpr === 'yn_question' ? rx * 0.095 : rx * 0.085;
    ctx.fillStyle = palette.eye;
    ctx.beginPath();
    ctx.arc(-rx * 0.36, ry * 0.08, eyeR, 0, Math.PI * 2);
    ctx.arc(rx * 0.36, ry * 0.08, eyeR, 0, Math.PI * 2);
    ctx.fill();

    // Gentle mouth (slightly open inquisitive "o" on WH/YN question markers).
    ctx.strokeStyle = palette.skinShade;
    ctx.lineWidth = Math.max(1.1, rx * 0.07);
    if (activeExpr !== 'statement' && (gloss === 'QUESTION' || WH_WORDS.has(gloss))) {
      ctx.beginPath();
      ctx.ellipse(0, ry * 0.38, rx * 0.13, ry * 0.075, 0, 0, Math.PI * 2);
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.arc(0, ry * 0.32, rx * 0.26, 0.15 * Math.PI, 0.85 * Math.PI);
      ctx.stroke();
    }

    ctx.restore();
  };

  const drawArm = (side: number, s3: Vec3, e3: Vec3, w3: Vec3, key: HandKey) => {
    const S = project(s3);
    const E = project(e3);
    const W = project(w3);

    const outlineW = Math.max(1.1, 0.02 * u);
    const upperW = 0.165 * u;
    const elbowW = 0.132 * u;
    const wristW = 0.095 * u;

    // Upper arm (S -> E).
    strokeTaperedLimb(ctx, [S[0], S[1]], [E[0], E[1]], upperW, elbowW, palette.skin, palette.skinShade, outlineW);

    // Short sleeve cap aligned along upper arm (stops cleanly above elbow).
    const sleeveEnd: [number, number] = [lerp(S[0], E[0], 0.52), lerp(S[1], E[1], 0.52)];
    strokeTaperedLimb(
      ctx,
      [S[0], S[1]],
      sleeveEnd,
      0.22 * u,
      0.195 * u,
      palette.shirt,
      palette.shirtShade,
      outlineW
    );

    // Forearm (E -> W) drawn cleanly over upper arm so joints never crack.
    strokeTaperedLimb(
      ctx,
      [E[0], E[1]],
      [W[0], W[1]],
      elbowW,
      wristW,
      palette.skin,
      palette.skinShade,
      outlineW
    );

    // Articulated hand at wrist.
    drawHand(ctx, W[0], W[1], u, key.ang, key.shape, side, key.palm, palette);
  };

  // Paint far-to-near so crossing arms and hands always layer cleanly.
  type DrawLayer = { z: number; draw: () => void };
  const layers: DrawLayer[] = [
    { z: 0, draw: drawTorso },
    { z: 0.04, draw: drawHead },
    { z: leftKey.pos[2] + 0.08, draw: () => drawArm(-1, shL3, elL3, leftKey.pos, leftKey) },
    { z: rightKey.pos[2] + 0.1, draw: () => drawArm(1, shR3, elR3, rightKey.pos, rightKey) },
  ];

  // Put the subtle organ highlight ring behind the active hand so fingers remain unobstructed.
  if (def.organ) {
    layers.push({
      z: 0.12,
      draw: () => drawOrganIndicator(ctx, def.organ!, project, u, elapsed, palette),
    });
  }

  layers.sort((a, b) => a.z - b.z).forEach((l) => l.draw());

  // Subtle floating `?` cue in the corner whenever asking a question.
  if (activeExpr !== 'statement') {
    const isStrongCue = gloss === 'QUESTION' || WH_WORDS.has(gloss);
    const pulse = isStrongCue ? 0.5 + 0.5 * Math.sin(elapsed * 6.0) : 0;
    const qx = w - 28;
    const qy = 26;
    const qr = 14 + pulse * 2.5;
    ctx.save();
    ctx.beginPath();
    ctx.arc(qx, qy, qr, 0, Math.PI * 2);
    ctx.fillStyle = palette.accent;
    ctx.globalAlpha = isStrongCue ? 0.92 : 0.65;
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.fillStyle = palette.bg;
    ctx.font = '800 17px system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('?', qx, qy + 1);
    ctx.restore();
  }
}

/* --------------------------------------------------------------------------
 * Component
 * ------------------------------------------------------------------------ */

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

const GLOSS_MS = 1500;
const CANVAS_W = 280;
const CANVAS_H = 240;

export function SignPlayback({ finalDoctorText }: SignPlaybackProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [phrases, setPhrases] = useState<ClinicalPhraseEntry[]>(DEFAULT_PHRASES);
  const [videoAvailable, setVideoAvailable] = useState<boolean>(false);
  const [activeGlossIdx, setActiveGlossIdx] = useState<number>(0);
  const clockRef = useRef<number>(0);
  const idxRef = useRef<number>(0);

  useEffect(() => {
    fetch('/api/vocabulary')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data?.clinical_phrases) {
          setPhrases(data.clinical_phrases as ClinicalPhraseEntry[]);
        }
      })
      .catch(() => {});
  }, []);

  const matched = useMemo(() => {
    const clean = finalDoctorText.trim().toLowerCase();
    if (!clean) return null;
    const parsed = parseDoctorUtterance(finalDoctorText);

    // Always preserve ISL question grammar (WH-final / QUESTION cue + brows)
    // instead of letting a static statement phrase override a question.
    if (parsed.questionKind !== 'statement') {
      return {
        id: `q-${parsed.questionKind}`,
        glosses: parsed.glosses,
        english: finalDoctorText,
        category: parsed.questionKind,
        questionKind: parsed.questionKind,
      };
    }

    const exact = phrases.find((p) => {
      const target = p.english.toLowerCase().replace(/[^a-z0-9\s]/g, '');
      return clean.includes(target) || target.includes(clean);
    });
    if (exact) return { ...exact, questionKind: 'statement' as QuestionKind };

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
    if (best && bestScore >= 2) return { ...best, questionKind: 'statement' as QuestionKind };

    return {
      id: 'fallback',
      glosses: parsed.glosses,
      english: finalDoctorText,
      category: 'live',
      questionKind: parsed.questionKind,
    };
  }, [finalDoctorText, phrases]);

  useEffect(() => {
    setVideoAvailable(false);
    setActiveGlossIdx(0);
    idxRef.current = 0;
    clockRef.current = performance.now();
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
      setActiveGlossIdx((prev) => {
        const next = (prev + 1) % matched.glosses.length;
        idxRef.current = next;
        return next;
      });
    }, GLOSS_MS);
    return () => window.clearInterval(timer);
  }, [matched]);

  useEffect(() => {
    if (videoAvailable || !matched || matched.glosses.length === 0) return;
    let rafId = 0;
    const palette = readPalette();

    const render = (now: number) => {
      rafId = requestAnimationFrame(render);
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const curDpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.round(CANVAS_W * curDpr);
      const targetH = Math.round(CANVAS_H * curDpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const n = matched.glosses.length;
      const currentGloss = matched.glosses[idxRef.current % n] ?? 'SIGN';
      const elapsedSec = (now - clockRef.current) / 1000;
      const phaseT = (elapsedSec % (GLOSS_MS / 1000)) / (GLOSS_MS / 1000);

      ctx.setTransform(curDpr, 0, 0, curDpr, 0, 0);
      drawAvatar(
        ctx,
        CANVAS_W,
        CANVAS_H,
        currentGloss,
        phaseT,
        elapsedSec,
        palette,
        matched.questionKind
      );
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, [videoAvailable, matched]);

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
        <div style={{ display: 'inline-flex', alignItems: 'center', gap: 'var(--space-2)', flexWrap: 'wrap' }}>
          {matched?.questionKind === 'yn_question' && (
            <Badge tone="warning">Yes/No question</Badge>
          )}
          {matched?.questionKind === 'wh_question' && (
            <Badge tone="warning">WH-question</Badge>
          )}
          <Badge tone={videoAvailable ? 'success' : 'info'}>
            {videoAvailable ? 'Recorded sign video' : 'ISL signing avatar'}
          </Badge>
        </div>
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
            <canvas
              ref={canvasRef}
              width={CANVAS_W}
              height={CANVAS_H}
              style={{ display: 'block', width: CANVAS_W, height: CANVAS_H }}
            />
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
                Signing: {activeGloss === 'QUESTION' ? '? QUESTION' : activeGloss}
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
                  {gloss === 'QUESTION' ? '? QUESTION' : gloss}
                </span>
              );
            })}
          </div>
        </div>
      )}
    </Card>
  );
}
