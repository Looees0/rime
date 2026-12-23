//! The snowbank along the bottom edge: a 1D heightfield that falling flakes
//! build up and the shoveler clears. Positions and heights are logical pixels.

use std::f32::consts::PI;

use crate::renderer::{lerp_px, over, smooth, Rgb, Stage};

/// Distance between two samples of the heightfield.
const CELL: f32 = 6.0;
/// Flakes never build the bank past this; each column has its own cap a little
/// around it, so a full bank still has a natural outline.
pub const MAX_HEIGHT: f32 = 25.0;
/// What stays behind after shovelling.
pub const CLEARED: f32 = 5.0;
/// How one landed flake spreads over neighbouring samples.
const BUMP: [f32; 5] = [0.45, 1.2, 1.8, 1.2, 0.45];

/// How fast the blade pulls the snow under it down, per second.
const CARVE_RATE: f32 = 14.0;
/// Reach of the carving in front of and behind the blade.
const AHEAD: f32 = 11.0;
const BEHIND: f32 = 24.0;
/// The wave of pushed snow: its share of what was carved, where it sits ahead
/// of the blade and how far it spreads.
const PUSHED: f32 = 0.22;
const WAVE_AT: f32 = 18.0;
const WAVE_HALF: f32 = 14.0;

/// Unlimited mode: hours to bury the screen in light, normal and heavy snow.
const HOURS_TO_FILL: [f32; 3] = [13.0, 8.0, 4.0];
const RELAX_EVERY: f32 = 0.25;
/// Steepest step between two samples of a tall drift before it slides.
const MAX_STEP: f32 = 3.5;

/// Everything deeper than this below the surface is a flat fill per row.
const BAND: f32 = 32.0;
/// Where the crest shading starts to turn into that fill.
const BLEND_FROM: f32 = 18.0;
/// Pixel columns that are tested together for being all air or all fill.
const BLOCK: usize = 16;

const EDGE: Rgb = [178, 202, 238];
const WHITE: Rgb = [255, 255, 255];
const BASE: Rgb = [204, 222, 248];
const DEEP: Rgb = [176, 198, 236];

/// The bank is being brought down smoothly.
#[derive(Clone, Copy, PartialEq)]
enum Lowering {
    No,
    /// Back under the normal cap.
    ToCap,
    /// Down to the cleared baseline.
    ToGround,
}

pub struct Drift {
    s: f32,
    heights: Vec<f32>,
    caps: Vec<f32>,
    /// Snow that has landed but not yet settled, so nothing pops up.
    pending: Vec<f32>,
    /// Tallest the bank may get: the height of the screen.
    limit: f32,
    uncapped: bool,
    lowering: Lowering,
    /// Pixel columns that share a cell of the heightfield: the cell and the
    /// column after the last one.
    spans: Vec<(usize, usize)>,
    /// How far into its cell each pixel column lies, 0..=1.
    within: Vec<f32>,
    /// Canvas row of the surface for every pixel column.
    tops: Vec<f32>,
    /// Highest and lowest row of the surface in each block of columns.
    blocks: Vec<(f32, f32)>,
    /// The same for the whole bank.
    highest: f32,
    lowest: f32,
    /// Opaque colour by depth below the surface, in device pixels.
    shade: Vec<u32>,
    since_relax: f32,
}

fn opaque(c: Rgb) -> u32 {
    u32::from_be_bytes([255, c[0], c[1], c[2]])
}

/// A smooth bump: 1 at the middle, 0 from `half` away on.
fn falloff(d: f32, half: f32) -> f32 {
    if d.abs() < half {
        0.5 + 0.5 * (d / half * PI).cos()
    } else {
        0.0
    }
}

/// Share of the way to a target covered in `dt` at `rate` per second.
fn ease(rate: f32, dt: f32) -> f32 {
    1.0 - (-rate * dt).exp()
}

impl Drift {
    /// `w` and `h` are the canvas size in device pixels.
    pub fn new(w: i32, h: i32, s: f32) -> Drift {
        let n = (w as f32 / s / CELL).ceil() as usize + 2;
        let wave = |i: usize, a: f32, b: f32| {
            let x = i as f32 * CELL;
            (x * a + 0.6).sin() * 0.65 + (x * b + 2.1).sin() * 0.35
        };
        let caps = (0..n).map(|i| MAX_HEIGHT + 3.0 * wave(i, 0.017, 0.053)).collect();
        let heights = (0..n).map(|i| 10.0 + 4.0 * wave(i, 0.0093, 0.031)).collect();

        let shade = (0..(BAND * s).ceil() as usize)
            .map(|i| {
                let d = i as f32 / s;
                // A thin blue outline for light walls, a white crest, then
                // slowly cooler towards the ground.
                let (from, to, t) = if d < 2.0 {
                    (EDGE, WHITE, d / 2.0)
                } else {
                    (WHITE, BASE, (d - 4.0) / 20.0)
                };
                let t = t.clamp(0.0, 1.0);
                opaque(std::array::from_fn(|k| (from[k] as f32 + (to[k] as f32 - from[k] as f32) * t) as u8))
            })
            .collect();

        // Where every pixel column falls on the heightfield never changes.
        let last = n - 1;
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut within = Vec::with_capacity(w.max(0) as usize);
        for column in 0..w.max(0) as usize {
            let at = ((column as f32 + 0.5) / s / CELL).clamp(0.0, last as f32);
            let cell = (at as usize).min(last - 1);
            within.push(at - cell as f32);
            match spans.last_mut() {
                Some((same, end)) if *same == cell => *end = column + 1,
                _ => spans.push((cell, column + 1)),
            }
        }

        let columns = within.len();
        let mut drift = Drift {
            s,
            heights,
            caps,
            pending: vec![0.0; n],
            limit: h as f32 / s,
            uncapped: false,
            lowering: Lowering::No,
            spans,
            within,
            tops: vec![h as f32; columns],
            blocks: vec![(0.0, 0.0); columns.div_ceil(BLOCK)],
            highest: h as f32,
            lowest: 0.0,
            shade,
            since_relax: 0.0,
        };
        drift.trace(h as f32);
        drift
    }

    /// Takes over the snow of the bank this one replaces, after the screen
    /// changed size or scale.
    pub fn adopt(&mut self, old: &Drift) {
        for (i, h) in self.heights.iter_mut().enumerate() {
            *h = old.height_at(i as f32 * CELL).min(self.limit);
        }
        self.uncapped = old.uncapped;
        self.lowering = old.lowering;
    }

    /// Height at logical `x`, on a smooth curve through the samples.
    pub fn height_at(&self, x: f32) -> f32 {
        let last = self.heights.len() - 1;
        let at = (x / CELL).clamp(0.0, last as f32);
        let i = (at as usize).min(last - 1);
        let f = at - i as f32;
        let [a, b, c, d] = [i.saturating_sub(1), i, i + 1, (i + 2).min(last)].map(|i| self.heights[i]);
        // Catmull-Rom.
        let curve = b + 0.5 * f * (c - a + f * (2.0 * a - 5.0 * b + 4.0 * c - d + f * (3.0 * (b - c) + d - a)));
        curve.max(0.0)
    }

    pub fn average(&self) -> f32 {
        self.heights.iter().sum::<f32>() / self.heights.len() as f32
    }

    /// A flake has landed at logical `x`.
    pub fn deposit(&mut self, x: f32) {
        if self.lowering == Lowering::ToGround {
            return;
        }
        let centre = (x / CELL).round() as isize;
        for (k, add) in BUMP.into_iter().enumerate() {
            let i = centre + k as isize - 2;
            if i >= 0 && (i as usize) < self.pending.len() {
                self.pending[i as usize] += add;
            }
        }
    }

    /// Brings the whole bank down to the cleared baseline, smoothly.
    pub fn reset(&mut self) {
        self.lowering = Lowering::ToGround;
        self.pending.fill(0.0);
    }

    /// Shovels around the blade at `x`, heading `dir`, and pushes a little of
    /// the snow ahead. Returns the amount taken.
    pub fn carve(&mut self, x: f32, dir: f32, dt: f32) -> f32 {
        let n = self.heights.len();
        let index = |x: f32| ((x / CELL).floor().max(0.0) as usize).min(n);
        let reach = WAVE_AT + WAVE_HALF + CELL;
        let (first, end) = (index(x - reach), index(x + reach + CELL));
        let ahead_of = |i: usize| (i as f32 * CELL - x) * dir;

        let mut removed = 0.0;
        let mut spread = 0.0;
        for i in first..end {
            let d = ahead_of(i);
            let weight = falloff(d, if d > 0.0 { AHEAD } else { BEHIND });
            let take = (self.heights[i] - CLEARED).max(0.0) * ease(CARVE_RATE * weight, dt);
            self.heights[i] -= take;
            self.pending[i] *= 1.0 - weight;
            removed += take;
            spread += falloff(d - WAVE_AT, WAVE_HALF);
        }

        if spread > 0.0 {
            // Limited so that carving a tall drift does not throw up a wall.
            let pushed = removed.min(400.0 * dt) * PUSHED / spread;
            for i in first..end {
                self.heights[i] += pushed * falloff(ahead_of(i) - WAVE_AT, WAVE_HALF);
            }
        }

        // Round off the edges around the shovel.
        let settle = ease(7.0, dt);
        for i in first.max(1)..end.min(n - 1) {
            let level = (self.heights[i - 1] + self.heights[i + 1]) / 2.0;
            self.heights[i] += (level - self.heights[i]) * settle * falloff(ahead_of(i), reach);
        }
        removed
    }

    /// Settles the surface and finds it again for drawing. `uncapped` lets the
    /// bank grow to the top of the screen, at the pace of snowfall level `level`.
    pub fn update(&mut self, dt: f32, canvas_h: f32, uncapped: bool, level: usize) {
        if uncapped != self.uncapped {
            self.uncapped = uncapped;
            if self.lowering != Lowering::ToGround {
                self.lowering = if uncapped { Lowering::No } else { Lowering::ToCap };
            }
        }
        self.settle_flakes(dt);
        self.lower(dt);

        if uncapped {
            self.since_relax += dt;
            while self.since_relax >= RELAX_EVERY {
                self.since_relax -= RELAX_EVERY;
                if self.lowering == Lowering::No {
                    self.accumulate(RELAX_EVERY, level);
                }
                self.slide();
            }
        } else {
            // A very gentle smoothing of the normal bank.
            let blend = 0.4 * dt;
            let mut left = self.heights[0];
            for i in 1..self.heights.len() - 1 {
                let here = self.heights[i];
                self.heights[i] = here + (left + self.heights[i + 1] - 2.0 * here) * blend;
                left = here;
            }
        }
        self.trace(canvas_h);
    }

    fn settle_flakes(&mut self, dt: f32) {
        let share = ease(5.0, dt);
        for ((h, pending), &cap) in self.heights.iter_mut().zip(&mut self.pending).zip(&self.caps) {
            let add = *pending * share;
            *pending -= add;
            // Never past the cap, and never down if already above it.
            *h = (*h + add).min(cap.max(*h));
        }
    }

    fn lower(&mut self, dt: f32) {
        if self.lowering == Lowering::No {
            return;
        }
        let ground = self.lowering == Lowering::ToGround;
        let share = ease(if ground { 2.5 } else { 1.6 }, dt);
        let mut left = 0.0f32;
        for (h, &cap) in self.heights.iter_mut().zip(&self.caps) {
            let target = if ground { CLEARED } else { cap };
            let excess = (*h - target).max(0.0);
            *h -= excess * share;
            left = left.max(excess);
        }
        if left < 0.3 {
            self.lowering = Lowering::No;
        }
    }

    /// Steady snowfall on a tall bank, a little uneven so it forms dunes.
    fn accumulate(&mut self, dt: f32, level: usize) {
        let rise = self.limit / (HOURS_TO_FILL[level] * 3600.0) * dt;
        for (i, h) in self.heights.iter_mut().enumerate() {
            let x = i as f32 * CELL;
            let dune = 1.0 + 0.07 * (x * 0.0105 + 0.9).sin() + 0.04 * (x * 0.027 + 4.0).sin();
            *h = (*h + rise * dune).min(self.limit);
        }
    }

    /// Small avalanches: steep steps slide and sharp spikes level out, while
    /// broad dunes keep their shape.
    fn slide(&mut self) {
        let h = &mut self.heights;
        for i in 0..h.len() - 1 {
            let step = h[i + 1] - h[i];
            let moved = (step.abs() - MAX_STEP).max(0.0) * 0.4 * step.signum();
            h[i] += moved;
            h[i + 1] -= moved;
        }
        for i in 1..h.len() - 1 {
            let bend = (h[i - 1] + h[i + 1]) / 2.0 - h[i];
            h[i] += (bend.abs() - 0.8).max(0.0) * 0.5 * bend.signum();
        }
    }

    /// `height_at` for every pixel column, sharing the curve within a cell.
    fn trace(&mut self, canvas_h: f32) {
        let s = self.s;
        let last = self.heights.len() - 1;
        let mut from = 0;
        for &(i, end) in &self.spans {
            let [a, b, c, d] = [i.saturating_sub(1), i, i + 1, (i + 2).min(last)].map(|i| self.heights[i]);
            let slope = c - a;
            let square = 2.0 * a - 5.0 * b + 4.0 * c - d;
            let cube = 3.0 * (b - c) + d - a;
            for (top, &f) in self.tops[from..end].iter_mut().zip(&self.within[from..end]) {
                let curve = b + 0.5 * f * (slope + f * (square + f * cube));
                *top = canvas_h - curve.max(0.0) * s;
            }
            from = end;
        }

        (self.highest, self.lowest) = (canvas_h, 0.0);
        for (block, tops) in self.blocks.iter_mut().zip(self.tops.chunks(BLOCK)) {
            *block = tops.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &top| (lo.min(top), hi.max(top)));
            self.highest = self.highest.min(block.0);
            self.lowest = self.lowest.max(block.1);
        }
    }

    /// First canvas row from which the bank covers the whole width with its
    /// flat fill, so nothing behind it needs to be cleared or seen.
    pub fn solid_from(&self, canvas_h: i32) -> i32 {
        ((self.lowest + self.shade.len() as f32).ceil() as i32).clamp(0, canvas_h)
    }

    /// Colour of the flat fill in a row. It darkens slowly below the highest
    /// crest.
    pub fn fill_at(&self, row: i32) -> u32 {
        let band = self.shade.len() as f32;
        let t = ((row as f32 - self.highest - band) / (700.0 * self.s)).clamp(0.0, 1.0);
        lerp_px(opaque(BASE), opaque(DEEP), (t * 256.0) as u32)
    }

    /// True when the bank hides everything below canvas row `top` between the
    /// pixel columns `from` and `to`.
    pub fn buries(&self, from: i32, to: i32, top: f32) -> bool {
        let end = (to.max(0) as usize).min(self.tops.len());
        let start = (from.max(0) as usize).min(end);
        self.tops[start..end].iter().all(|&surface| surface <= top)
    }

    /// Draws the crest. The rows from `solid_from` on hold their fill already.
    pub fn draw(&self, c: &mut Stage) {
        let first = (self.highest.floor() as i32).max(0);
        let solid = self.solid_from(c.h);
        if first >= solid {
            return;
        }
        c.touch(0, first, c.w, solid);
        let w = c.w as usize;
        let band = self.shade.len() as f32;
        let (blend_from, blend_over) = (BLEND_FROM * self.s, (BAND - BLEND_FROM) * self.s);

        for row in first..solid {
            let line = &mut c.px[row as usize * w..][..w];
            let under = self.fill_at(row);
            let bottom = (row + 1) as f32;
            let blocks = line.chunks_mut(BLOCK).zip(self.tops.chunks(BLOCK)).zip(&self.blocks);
            for ((line, tops), &(highest, lowest)) in blocks {
                // On a tall, uneven bank most blocks are one or the other.
                if bottom - highest <= 0.0 {
                    continue;
                }
                if bottom - lowest - 0.5 >= band - 1.0 {
                    line.fill(under);
                    continue;
                }
                for (dst, &top) in line.iter_mut().zip(tops) {
                    let cover = bottom - top;
                    if cover <= 0.0 {
                        continue;
                    }
                    let depth = (cover - 0.5).max(0.0);
                    if depth >= band - 1.0 {
                        *dst = under;
                        continue;
                    }
                    let mut colour = self.shade[depth as usize];
                    if depth > blend_from {
                        colour = lerp_px(colour, under, (smooth(0.0, blend_over, depth - blend_from) * 256.0) as u32);
                    }
                    if cover >= 1.0 {
                        *dst = colour;
                    } else {
                        over(dst, colour, (cover * 255.0) as u32);
                    }
                }
            }
        }
    }
}
