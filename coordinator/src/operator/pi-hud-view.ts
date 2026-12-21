import {
  Image,
  allocateImageId,
  getCapabilities,
  matchesKey,
  truncateToWidth,
  type Component,
} from '@earendil-works/pi-tui';
import { type PiHud, type HudState } from './pi-hud.js';

const deg = (v: number | undefined) =>
  v === undefined ? '?' : `${v >= 0 ? '+' : ''}${v.toFixed(0)}°`;
const cap = (n: number, a = 0, b = 1) => Math.max(a, Math.min(b, n));

/** Braille geometry works without terminal image protocols. */
class Plot {
  pixels: boolean[][];
  constructor(
    readonly width: number,
    readonly height: number,
  ) {
    this.pixels = Array.from({ length: height * 4 }, () => Array<boolean>(width * 2).fill(false));
  }
  point(x: number, y: number): void {
    const ix = Math.round(x * (this.width * 2 - 1)),
      iy = Math.round(y * (this.height * 4 - 1));
    if (this.pixels[iy]?.[ix] !== undefined) this.pixels[iy][ix] = true;
  }
  line(a: number[], b: number[]): void {
    const steps = Math.min(
      512,
      Math.ceil(
        Math.max(Math.abs(b[0] - a[0]) * this.width * 2, Math.abs(b[1] - a[1]) * this.height * 4),
      ),
    );
    for (let i = 0; i <= steps; i++) {
      const t = steps ? i / steps : 0;
      this.point(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
    }
  }
  render(): string[] {
    const bits = [
      [1, 8],
      [2, 16],
      [4, 32],
      [64, 128],
    ];
    return Array.from({ length: this.height }, (_, y) =>
      Array.from({ length: this.width }, (_, x) => {
        let mask = 0;
        for (let dy = 0; dy < 4; dy++)
          for (let dx = 0; dx < 2; dx++)
            if (this.pixels[y * 4 + dy][x * 2 + dx]) mask |= bits[dy][dx];
        return mask ? String.fromCharCode(0x2800 + mask) : ' ';
      }).join(''),
    );
  }
}
function diagrams(s: HudState, width: number): string[] {
  const size = Math.max(12, Math.floor((width - 4) / 3));
  const pose = new Plot(size, 7),
    view = new Plot(size, 7),
    camera = new Plot(size, 7);
  for (const p of s.pose_lines) pose.line(p.slice(0, 2), p.slice(2));
  const at = (bearing: number, r = 0.4) => [
    0.5 - r * (14 / size) * Math.sin((bearing * Math.PI) / 180),
    0.5 - r * Math.cos((bearing * Math.PI) / 180),
  ];
  for (let a = 0; a < 360; a += 8) view.line(at(a), at(a + 8));
  for (const bearing of s.view) view.line([0.5, 0.5], at(bearing));
  if (s.pose) view.line([0.5, 0.5], at(s.pose.body, 0.23));
  if (s.sound_direction && s.sound !== null)
    for (let d = -s.sound_uncertainty; d < s.sound_uncertainty; d += 3) {
      view.line(at(s.sound + d, 0.48), at(s.sound + d + 3, 0.48));
      // Mirrored sector: the linear array cannot tell front from back.
      view.line(at(s.sound + 180 + d, 0.48), at(s.sound + 180 + d + 3, 0.48));
    }
  for (const t of s.tracks) {
    const [x, y, u, v] = t.box;
    for (const [a, b] of [
      [
        [x, y],
        [u, y],
      ],
      [
        [u, y],
        [u, v],
      ],
      [
        [u, v],
        [x, v],
      ],
      [
        [x, v],
        [x, y],
      ],
    ])
      camera.line(a, b);
  }
  const heads = ['POSE', s.sound_direction ? 'CAMERA / SOUND' : 'CAMERA', 'VISUAL TRACKS'].map(
    (t) => truncateToWidth(t, size, '').padEnd(size),
  );
  const p = pose.render(),
    v = view.render(),
    c = camera.render();
  return [
    heads.join('  '),
    ...p.map((line, i) => [line, v[i], c[i]].join('  ')),
    ['', 'LEFT / FRONT ↑ / RIGHT', 'CAMERA BOX POSITIONS']
      .map((t) => truncateToWidth(t, size, '').padEnd(size))
      .join('  '),
  ];
}
function range(s: HudState, index: number, width: number): string {
  const names = ['HEAD TURN', 'HEAD TILT', 'TORSO'],
    axes = ['yaw', 'pitch', 'body'];
  const value = s.pose?.[axes[index]];
  const title = `${names[index]} ${deg(value === undefined ? undefined : -value)}`;
  const r = s.motion_ranges[index];
  if (!r) return `${title}  RANGE UNKNOWN`;
  const [lo, current, hi] = r,
    span = hi - lo;
  const left = span ? cap((index === 1 ? current - lo : hi - current) / span) : 0;
  const right = span ? 1 - left : 0;
  const n = Math.max(5, Math.min(32, width - 42)),
    marker = Math.round(left * (n - 1));
  const bar = Array.from({ length: n }, (_, i) =>
    i === marker ? '●' : i < marker ? '━' : '─',
  ).join('');
  return `${title.padEnd(17)} ${index === 1 ? 'U' : 'L'} ${(left * 100).toFixed(0).padStart(3)}% ${bar} ${(right * 100).toFixed(0).padStart(3)}% ${index === 1 ? 'D' : 'R'}`;
}
export function sensorLines(
  hud: Pick<PiHud, 'state' | 'fresh'>,
  width: number,
  expanded = false,
): string[] {
  if (!hud.fresh() || !hud.state) return ['LOOPY SENSORS · UNAVAILABLE / STALE'];
  const s = hud.state;
  const lines = [
    `FRAME ${s.frame}${s.awake_seconds === null ? '' : ` / ${(s.awake_seconds / 60).toFixed(1)} MIN AWAKE`}${s.emotion_label ? ` · ${s.emotion_label}` : ''}${expanded ? '' : ' · /loopy hud'}`,
  ];
  if (expanded) lines.push(...diagrams(s, width));
  lines.push(`ROLL ${deg(s.pose?.roll)}   ANT R ${deg(s.pose?.right)} / L ${deg(s.pose?.left)}`);
  for (let i = 0; i < 3; i++) lines.push(range(s, i, width));
  const camera = s.view.length
    ? `${deg(-s.view[1])}${s.approximate ? ' APPROX.' : ''}`
    : 'UNAVAILABLE';
  lines.push(
    `CAMERA ${camera}${s.sound_direction ? `   SOUND ${s.sound === null ? s.direction_status.toUpperCase() : deg(-s.sound)}` : ''}`,
  );
  if (s.horizontal_ruler.length)
    lines.push(
      `LEFT ${s.horizontal_ruler.map(([n]) => (n > 0 ? `+${n}` : `${n}`)).join('  ')} RIGHT`,
    );
  if (s.vertical_ruler.length)
    lines.push(`UP ${s.vertical_ruler.map(([n]) => (n > 0 ? `+${n}` : `${n}`)).join('  ')} DOWN`);
  if (s.tracks.length) lines.push(s.tracks.map((t) => t.name.toUpperCase()).join(' · '));
  if (s.overlap) lines.push('OVERLAPPING VOICES');
  const trackWidth = Math.max(5, Math.min(40, width - 16));
  for (const voice of expanded ? s.voices : s.voices.slice(0, 2)) {
    const bar = Array.from({ length: trackWidth }, (_, i) => {
      const t = -2 + ((i + 0.5) / trackWidth) * 2;
      return voice.spans.some(([a, b]) => a <= t && t < b) ? '━' : '·';
    }).join('');
    lines.push(`${voice.name.toUpperCase().padEnd(9)} ${bar}`);
  }
  if (!expanded && s.voices.length > 2) lines.push(`+${s.voices.length - 2} VOICES · /loopy hud`);
  if (expanded)
    lines.push(
      'BARS: ESTIMATED COMMAND ROOM · ANGLES: MEASURED',
      'VOICE LANES: LAST 2 SECONDS · NO FACE/VOICE MATCH',
    );
  return lines.map((line) => truncateToWidth(line, Math.max(1, width), ''));
}
export function createHudView(
  hud: PiHud,
  tui: { requestRender(): void; terminal: { rows: number } },
  done: () => void,
): Component & { handleInput(data: string): void; dispose(): void } {
  let imageMode = false,
    offset = 0,
    image: Image | undefined,
    imageFrame = -1;
  const imageId = allocateImageId();
  let imageSize = '';
  return {
    render(width: number) {
      const height = Math.max(5, tui.terminal.rows - 7);
      const lines = sensorLines(hud, width, true);
      if (imageMode && hud.fresh() && hud.image && hud.image.frame === hud.state?.frame) {
        if (imageFrame !== hud.image.frame || imageSize !== `${width}:${height}`) {
          imageFrame = hud.image.frame;
          imageSize = `${width}:${height}`;
          image = new Image(
            hud.image.data,
            hud.image.mime,
            { fallbackColor: (s) => s },
            {
              imageId,
              maxWidthCells: width,
              maxHeightCells: height - 2,
              filename: 'Loopy live HUD',
            },
            { widthPx: 768, heightPx: 768 },
          );
        }
        const rendered = image!.render(width);
        if (rendered.some((line) => line.includes('\x1b_G') || line.includes('\x1b]1337;')))
          return [
            truncateToWidth('LIVE CAMERA HUD · I: DIAGRAMS · Q: CLOSE', width, ''),
            ...rendered,
          ];
      }
      offset = Math.min(offset, Math.max(0, lines.length - height + 1));
      return [
        truncateToWidth(
          `LIVE SENSORS · I: ${imageMode ? (getCapabilities().images ? 'IMAGE / DIAGRAMS' : 'NO IMAGE SUPPORT') : 'CAMERA IMAGE'} · ↑↓ SCROLL · Q CLOSE`,
          width,
          '',
        ),
        ...lines.slice(offset, offset + height - 1),
      ];
    },
    invalidate() {
      image?.invalidate();
    },
    handleInput(data: string) {
      if (data === 'q' || matchesKey(data, 'escape')) done();
      else if (data === 'i') {
        imageMode = !imageMode;
        hud.imageWanted = imageMode && Boolean(getCapabilities().images);
      } else if (data === 'j' || matchesKey(data, 'down')) offset++;
      else if (data === 'k' || matchesKey(data, 'up')) offset = Math.max(0, offset - 1);
      tui.requestRender();
    },
    dispose() {
      hud.imageWanted = false;
    },
  };
}
