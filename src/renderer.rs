//! Procedural winter scene. Everything is painted once at startup (vector art
//! with tiny-skia, snow and glows per pixel) into cached sprites; a frame only
//! composites sprites, which keeps CPU low.
//! Sprites and the canvas are premultiplied BGRA (0xAARRGGBB as u32).

use std::f32::consts::{PI, TAU};

use tiny_skia::*;

use crate::config::{Config, Corner as Side, Lights, Snowfall};
use crate::shoveler::Shoveler;
use crate::snowdrift::Drift;

// ---------------------------------------------------------------- compositing

pub struct Canvas<'a> {
    pub px: &'a mut [u32],
    pub w: i32,
    pub h: i32,
}

/// Multiplies all four channels of a pixel by `a / 255`.
#[inline]
fn scale_px(p: u32, a: u32) -> u32 {
    let rb = (p & 0x00FF_00FF) * a + 0x0080_0080;
    let rb = ((rb + ((rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let ag = ((p >> 8) & 0x00FF_00FF) * a + 0x0080_0080;
    let ag = (ag + ((ag >> 8) & 0x00FF_00FF)) & 0xFF00_FF00;
    rb | ag
}

/// Blends two pixels, `f` in 0..=256 towards `q`.
#[inline]
pub fn lerp_px(p: u32, q: u32, f: u32) -> u32 {
    let rb = ((p & 0x00FF_00FF) * (256 - f) + (q & 0x00FF_00FF) * f) >> 8;
    let ag = ((p >> 8) & 0x00FF_00FF) * (256 - f) + ((q >> 8) & 0x00FF_00FF) * f;
    (rb & 0x00FF_00FF) | (ag & 0xFF00_FF00)
}

/// Weighted sum of four pixels; the weights add up to 256.
#[inline]
fn weigh(from: [u32; 4], weights: [u32; 4]) -> u32 {
    let (mut rb, mut ag) = (0x0080_0080, 0x0080_0080);
    for (p, w) in from.into_iter().zip(weights) {
        rb += (p & 0x00FF_00FF) * w;
        ag += ((p >> 8) & 0x00FF_00FF) * w;
    }
    ((rb >> 8) & 0x00FF_00FF) | (ag & 0xFF00_FF00)
}

#[inline]
pub fn over(dst: &mut u32, src: u32, a: u32) {
    let src = if a == 255 { src } else { scale_px(src, a) };
    let inverse = 255 - (src >> 24);
    *dst = if inverse == 0 { src } else { src + scale_px(*dst, inverse) };
}

/// SSE2 kernels, part of every x86-64. They work on 16-bit lanes with the same
/// rounding as `scale_px`, `lerp_px` and `weigh`, so the results are identical. Each
/// handles a multiple of four pixels and returns how many.
#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;

    /// Multiplies 16-bit channels by `by / 255`.
    #[inline(always)]
    unsafe fn scale(v: __m128i, by: __m128i) -> __m128i {
        let v = _mm_add_epi16(_mm_mullo_epi16(v, by), _mm_set1_epi16(128));
        _mm_srli_epi16::<8>(_mm_add_epi16(v, _mm_srli_epi16::<8>(v)))
    }

    /// `over` for four pixels, given as 16-bit channels.
    #[inline(always)]
    unsafe fn cover(dst: &mut [u32], mut lo: __m128i, mut hi: __m128i, a: u32) {
        let zero = _mm_setzero_si128();
        if a != 255 {
            let alpha = _mm_set1_epi16(a as i16);
            (lo, hi) = (scale(lo, alpha), scale(hi, alpha));
        }
        let inverse = |v: __m128i| {
            let v = _mm_shufflehi_epi16::<0xFF>(_mm_shufflelo_epi16::<0xFF>(v));
            _mm_sub_epi16(_mm_set1_epi16(255), v)
        };
        debug_assert!(dst.len() == 4);
        let d = _mm_loadu_si128(dst.as_ptr().cast());
        let under_lo = scale(_mm_unpacklo_epi8(d, zero), inverse(lo));
        let under_hi = scale(_mm_unpackhi_epi8(d, zero), inverse(hi));
        let sum = _mm_add_epi32(_mm_packus_epi16(lo, hi), _mm_packus_epi16(under_lo, under_hi));
        _mm_storeu_si128(dst.as_mut_ptr().cast(), sum);
    }

    /// `over` for a row of pixels.
    pub fn blend(dst: &mut [u32], src: &[u32], a: u32) -> usize {
        // SAFETY: SSE2 is always there, and the chunks are 16 bytes each.
        unsafe {
            let zero = _mm_setzero_si128();
            for (dst, src) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                let s = _mm_loadu_si128(src.as_ptr().cast());
                if _mm_movemask_epi8(_mm_cmpeq_epi8(s, zero)) != 0xFFFF {
                    cover(dst, _mm_unpacklo_epi8(s, zero), _mm_unpackhi_epi8(s, zero), a);
                }
            }
        }
        dst.len().min(src.len()) & !3
    }

    /// `over` for a row of `weigh`ed pixels; see `Stage::glide`.
    pub fn glide(dst: &mut [u32], this: &[u32], above: &[u32], weights: [u32; 4], a: u32) -> usize {
        let n = dst.len() & !3;
        assert!(this.len() > n && above.len() > n);
        // SAFETY: reads end at index `n` of both rows, which was just checked.
        unsafe {
            let zero = _mm_setzero_si128();
            let half = _mm_set1_epi16(128);
            let weights = weights.map(|w| _mm_set1_epi16(w as i16));
            for (i, dst) in dst.chunks_exact_mut(4).enumerate() {
                let load = |row: &[u32], at: usize| _mm_loadu_si128(row.as_ptr().add(at).cast());
                let i = i * 4;
                let from = [load(this, i + 1), load(this, i), load(above, i + 1), load(above, i)];
                let any = _mm_or_si128(_mm_or_si128(from[0], from[1]), _mm_or_si128(from[2], from[3]));
                if _mm_movemask_epi8(_mm_cmpeq_epi8(any, zero)) == 0xFFFF {
                    continue;
                }
                // The weights add up to 256, so the sums fit 16 bits.
                let (mut lo, mut hi) = (half, half);
                for (p, w) in from.into_iter().zip(weights) {
                    lo = _mm_add_epi16(lo, _mm_mullo_epi16(_mm_unpacklo_epi8(p, zero), w));
                    hi = _mm_add_epi16(hi, _mm_mullo_epi16(_mm_unpackhi_epi8(p, zero), w));
                }
                cover(dst, _mm_srli_epi16::<8>(lo), _mm_srli_epi16::<8>(hi), a);
            }
        }
        n
    }

    /// `lerp_px(p, q, f)` for a row of `f`, each repeated in all four lanes.
    pub fn stretch(dst: &mut [u32], p: u32, q: u32, weights: &[u64]) -> usize {
        // SAFETY: as above; four weights are two vectors.
        unsafe {
            let zero = _mm_setzero_si128();
            let p = _mm_unpacklo_epi8(_mm_set1_epi32(p as i32), zero);
            let q = _mm_unpacklo_epi8(_mm_set1_epi32(q as i32), zero);
            // p * (256 - f) + q * f fits 16 bits, so wrapping steps are exact.
            let (base, step) = (_mm_slli_epi16::<8>(p), _mm_sub_epi16(q, p));
            let at = |f: __m128i| _mm_srli_epi16::<8>(_mm_add_epi16(base, _mm_mullo_epi16(step, f)));
            for (dst, f) in dst.chunks_exact_mut(4).zip(weights.chunks_exact(4)) {
                let lo = at(_mm_loadu_si128(f.as_ptr().cast()));
                let hi = at(_mm_loadu_si128(f.as_ptr().add(2).cast()));
                _mm_storeu_si128(dst.as_mut_ptr().cast(), _mm_packus_epi16(lo, hi));
            }
        }
        dst.len().min(weights.len()) & !3
    }
}

/// Other processors take the scalar path for every pixel.
#[cfg(not(target_arch = "x86_64"))]
mod simd {
    pub fn blend(_: &mut [u32], _: &[u32], _: u32) -> usize {
        0
    }

    pub fn glide(_: &mut [u32], _: &[u32], _: &[u32], _: [u32; 4], _: u32) -> usize {
        0
    }

    pub fn stretch(_: &mut [u32], _: u32, _: u32, _: &[u64]) -> usize {
        0
    }
}

/// Only the painted part of a picture is stored, inside a transparent border
/// of one pixel that `Stage::glide` fades its edges into. The other margins of
/// the box it was designed in are cut off.
pub struct Sprite {
    w: i32,
    h: i32,
    /// Top left corner of the stored part within the design box; the border
    /// can lie just outside.
    ox: i32,
    oy: i32,
    /// Width of the design box.
    box_w: i32,
    /// Anchor within the box: the point placed at the blit position.
    ax: i32,
    ay: i32,
    px: Vec<u32>,
}

impl Sprite {
    /// `w`, `h` and the anchor are logical units; `s` is the DPI scale.
    pub fn new(w: f32, h: f32, ax: f32, ay: f32, s: f32, paint: impl FnOnce(&mut Pixmap, Transform)) -> Sprite {
        Sprite::uncut(w, h, ax, ay, s, paint).cut()
    }

    /// Like `new`, keeping the transparent margins.
    fn uncut(w: f32, h: f32, ax: f32, ay: f32, s: f32, paint: impl FnOnce(&mut Pixmap, Transform)) -> Sprite {
        let mut map = Sprite::sheet(w, h, s);
        paint(&mut map, Transform::from_scale(s, s));
        Sprite::from_sheet(map, ax, ay, s)
    }

    // The parts that do not depend on the picture are kept out of the generic
    // functions, so the program holds them only once.

    #[inline(never)]
    fn sheet(w: f32, h: f32, s: f32) -> Pixmap {
        let pw = (w * s).ceil().max(1.0) as u32;
        let ph = (h * s).ceil().max(1.0) as u32;
        Pixmap::new(pw, ph).expect("sprite allocation")
    }

    #[inline(never)]
    fn from_sheet(map: Pixmap, ax: f32, ay: f32, s: f32) -> Sprite {
        let px = map.data().chunks_exact(4).map(|p| u32::from_le_bytes([p[2], p[1], p[0], p[3]]));
        Sprite {
            w: map.width() as i32,
            h: map.height() as i32,
            ox: 0,
            oy: 0,
            box_w: map.width() as i32,
            ax: (ax * s).round() as i32,
            ay: (ay * s).round() as i32,
            px: px.collect(),
        }
    }

    /// Per-pixel sprite; `shade` gets logical coordinates of the pixel centre
    /// and returns a colour and an opacity. Dithered, so glows do not band.
    fn shaded(w: f32, h: f32, ax: f32, ay: f32, s: f32, shade: impl Fn(f32, f32) -> (Rgb, f32)) -> Sprite {
        Sprite::shaded_uncut(w, h, ax, ay, s, &shade).cut()
    }

    #[inline(never)]
    fn shaded_uncut(w: f32, h: f32, ax: f32, ay: f32, s: f32, shade: &dyn Fn(f32, f32) -> (Rgb, f32)) -> Sprite {
        let mut sprite = Sprite::from_sheet(Sprite::sheet(w, h, s), ax, ay, s);
        let mut rng = Rng(0x9E37_79B9);
        for (i, px) in sprite.px.iter_mut().enumerate() {
            let (x, y) = (i as i32 % sprite.w, i as i32 / sprite.w);
            let (c, a) = shade((x as f32 + 0.5) / s, (y as f32 + 0.5) / s);
            let a = a.clamp(0.0, 1.0);
            if a > 0.0 {
                let alpha = (a * 255.0 + rng.next()).min(255.0) as u32;
                *px = scale_px(u32::from_be_bytes([255, c[0], c[1], c[2]]), alpha);
            }
        }
        sprite
    }

    /// Trims the empty rows and columns around the picture to a border of one.
    #[inline(never)]
    fn cut(self) -> Sprite {
        let w = self.w as usize;
        let (mut x0, mut x1, mut y0, mut y1) = (w, 0, self.h as usize, 0);
        for (y, row) in self.px.chunks_exact(w).enumerate() {
            let Some(first) = row.iter().position(|&p| p != 0) else { continue };
            let last = row.iter().rposition(|&p| p != 0).unwrap_or(first);
            (x0, x1) = (x0.min(first), x1.max(last + 1));
            (y0, y1) = (y0.min(y), y + 1);
        }
        if x0 >= x1 {
            return Sprite { w: 0, h: 0, px: Vec::new(), ..self };
        }
        let (cut_w, cut_h) = (x1 - x0 + 2, y1 - y0 + 2);
        let mut px = vec![0; cut_w * cut_h];
        let rows = self.px.chunks_exact(w).take(y1).skip(y0);
        for (to, from) in px.chunks_exact_mut(cut_w).skip(1).zip(rows) {
            to[1..cut_w - 1].copy_from_slice(&from[x0..x1]);
        }
        Sprite {
            w: cut_w as i32,
            h: cut_h as i32,
            ox: self.ox + x0 as i32 - 1,
            oy: self.oy + y0 as i32 - 1,
            px,
            ..self
        }
    }

    /// A copy mirrored left to right; the anchor is mirrored with it.
    pub fn mirrored(&self) -> Sprite {
        let mut px = self.px.clone();
        if self.w > 0 {
            px.chunks_exact_mut(self.w as usize).for_each(|row| row.reverse());
        }
        Sprite { ox: self.box_w - self.ox - self.w, ax: self.box_w - self.ax, px, ..*self }
    }
}

fn opacity(alpha: f32) -> u32 {
    (alpha.clamp(0.0, 1.0) * 255.0) as u32
}

/// Left, top, right and bottom of a box that was drawn to.
type Touched = [i32; 4];

/// What the frame buffer still holds from the last frame, so that a new one
/// only wipes what was drawn instead of the whole screen.
#[derive(Default)]
struct Residue {
    /// Colour each row had before anything was drawn on it: 0 in the open, the
    /// flat fill of the snowbank below its crest.
    rows: Vec<u32>,
    /// Everything drawn on top of that. Reused, so frames do not allocate.
    touched: Vec<Touched>,
}

/// The frame being drawn.
pub struct Stage<'a> {
    pub px: &'a mut [u32],
    pub w: i32,
    pub h: i32,
    /// Rows from here on are hidden by the snowbank and stay untouched.
    floor: i32,
    touched: &'a mut Vec<Touched>,
}

impl Stage<'_> {
    /// Remembers a box, already clipped to the screen, for the next frame.
    pub fn touch(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        self.touched.push([x0, y0, x1, y1]);
    }

    /// Whole-pixel blit for things that stand still or are very soft.
    pub fn blit(&mut self, sprite: &Sprite, x: f32, y: f32, alpha: f32) {
        let left = x.round() as i32 - sprite.ax + sprite.ox;
        let top = y.round() as i32 - sprite.ay + sprite.oy;
        self.stamp(sprite, left, top, false, alpha);
    }

    /// Blits upside down, with the box of the sprite standing on row `bottom`.
    fn blit_flipped(&mut self, sprite: &Sprite, x: f32, bottom: f32, alpha: f32) {
        let left = x.round() as i32 - sprite.ax + sprite.ox;
        let top = bottom.round() as i32 - sprite.oy - sprite.h;
        self.stamp(sprite, left, top, true, alpha);
    }

    fn stamp(&mut self, sprite: &Sprite, left: i32, top: i32, flip: bool, alpha: f32) {
        let a = opacity(alpha);
        let (x0, x1) = (left.max(0), (left + sprite.w).min(self.w));
        let (y0, y1) = (top.max(0), (top + sprite.h).min(self.floor));
        if a == 0 || x0 >= x1 || y0 >= y1 {
            return;
        }
        self.touch(x0, y0, x1, y1);
        let n = (x1 - x0) as usize;
        for row in y0..y1 {
            let line = if flip { sprite.h - 1 - (row - top) } else { row - top };
            let s = (line * sprite.w + x0 - left) as usize;
            let d = (row * self.w + x0) as usize;
            let (dst, src) = (&mut self.px[d..d + n], &sprite.px[s..s + n]);
            let done = simd::blend(dst, src, a);
            for (dst, &src) in dst[done..].iter_mut().zip(&src[done..]) {
                if src != 0 {
                    over(dst, src, a);
                }
            }
        }
    }

    /// Bilinear sub-pixel blit, so slow movement glides instead of stepping.
    /// Needs the transparent border that `Sprite::cut` leaves.
    pub fn glide(&mut self, sprite: &Sprite, x: f32, y: f32, alpha: f32) {
        let a = opacity(alpha);
        let (fx, fy) = (x - sprite.ax as f32, y - sprite.ay as f32);
        let (left, top) = (fx.floor() as i32, fy.floor() as i32);
        // How far the picture reaches into the next pixel, in 1/256.
        let u = ((fx - left as f32) * 256.0) as u32;
        let v = ((fy - top as f32) * 256.0) as u32;
        let both = (u * v) >> 8;
        // For the sprite pixel here, to the left, above, and above to the left.
        let weights = [256 - u - v + both, u - both, v - both, both];
        let (left, top) = (left + sprite.ox, top + sprite.oy);
        // The first row and column are border and only serve as neighbours.
        let (x0, x1) = ((left + 1).max(0), (left + sprite.w).min(self.w));
        let (y0, y1) = ((top + 1).max(0), (top + sprite.h).min(self.floor));
        if a == 0 || x0 >= x1 || y0 >= y1 {
            return;
        }
        // Some slack around what is drawn.
        self.touch((x0 - 2).max(0), (y0 - 2).max(0), (x1 + 2).min(self.w), (y1 + 2).min(self.h));
        let n = (x1 - x0) as usize;
        for row in y0..y1 {
            let s = ((row - top) * sprite.w + x0 - left) as usize;
            let d = (row * self.w + x0) as usize;
            // Both rows start one pixel to the left of the first one drawn.
            let this = &sprite.px[s - 1..s + n];
            let above = &sprite.px[s - 1 - sprite.w as usize..][..n + 1];
            let dst = &mut self.px[d..d + n];
            for i in simd::glide(dst, this, above, weights, a)..n {
                let src = weigh([this[i + 1], this[i], above[i + 1], above[i]], weights);
                if src != 0 {
                    over(&mut dst[i], src, a);
                }
            }
        }
    }
}

impl Residue {
    /// Takes the last frame off the canvas. Rows from `floor` on get the flat
    /// fill of the bank; rows above `sky` are left, as the aurora replaces them.
    fn wipe(&mut self, c: &mut Canvas, drift: &Drift, floor: i32, sky: i32) {
        let w = c.w as usize;
        // A new buffer is all zero.
        self.rows.resize(c.h as usize, 0);
        for (row, colour) in self.rows.iter_mut().enumerate() {
            let now = if row as i32 >= floor { drift.fill_at(row as i32) } else { 0 };
            if *colour != now {
                *colour = now;
                c.px[row * w..][..w].fill(now);
            }
        }
        for [x0, y0, x1, y1] in self.touched.drain(..) {
            for row in y0.max(sky) as usize..y1.max(sky) as usize {
                c.px[row * w + x0 as usize..row * w + x1 as usize].fill(self.rows[row]);
            }
        }
    }
}

// ---------------------------------------------------------------- maths

pub struct Rng(pub u32);

impl Rng {
    pub fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / (1u32 << 24) as f32
    }

    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next()
    }
}

pub fn smooth(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn bell(x: f32) -> f32 {
    (-x * x).exp()
}

type P = (f32, f32);
pub type Rgb = [u8; 3];

fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    std::array::from_fn(|i| (a[i] as f32 + (b[i] as f32 - a[i] as f32) * t).round() as u8)
}

fn rotate(p: P, degrees: f32) -> P {
    let (sin, cos) = degrees.to_radians().sin_cos();
    (p.0 * cos - p.1 * sin, p.0 * sin + p.1 * cos)
}

// ---------------------------------------------------------------- palette

const WHITE: Rgb = [255, 255, 255];
const BLACK: Rgb = [0, 0, 0];
const INK: Rgb = [30, 26, 32];
const RED: Rgb = [198, 36, 44];
const CRIMSON: Rgb = [236, 66, 62];
const GOLD: Rgb = [255, 196, 84];
const PALE_GOLD: Rgb = [255, 236, 178];
const AMBER: Rgb = [255, 146, 52];
const EMERALD: Rgb = [48, 190, 112];
const ICE: Rgb = [150, 214, 255];
const WARM: Rgb = [255, 206, 132];
const SNOW: Rgb = [250, 253, 255];
const SNOW_SHADE: Rgb = [164, 190, 230];
const CORD: Rgb = [24, 38, 32];
const BULBS: [Rgb; 5] = [GOLD, CRIMSON, EMERALD, AMBER, ICE];
/// Warm-white to amber, varied a little so the string does not look flat.
const WARM_BULBS: [Rgb; 5] = [WARM, [255, 188, 100], [255, 222, 164], [255, 174, 82], [255, 198, 116]];

// ---------------------------------------------------------------- vector helpers
// They only run while sprites or menus are painted. Without `inline(never)` the
// compiler copies them into every call, which bloats the program.

fn color(c: Rgb, a: u8) -> Color {
    Color::from_rgba8(c[0], c[1], c[2], a)
}

#[inline(never)]
pub fn solid(c: Rgb, a: u8) -> Paint<'static> {
    let mut paint = Paint::default();
    paint.set_color(color(c, a));
    paint
}

#[inline(never)]
pub fn fill(m: &mut Pixmap, t: Transform, path: Option<Path>, paint: &Paint) {
    if let Some(path) = path {
        m.fill_path(&path, paint, FillRule::Winding, t, None);
    }
}

#[inline(never)]
fn stroke(m: &mut Pixmap, t: Transform, path: Option<Path>, c: Rgb, a: u8, width: f32) {
    stroke_with(m, t, path, &solid(c, a), width);
}

#[inline(never)]
fn stroke_with(m: &mut Pixmap, t: Transform, path: Option<Path>, paint: &Paint, width: f32) {
    if let Some(path) = path {
        let style = Stroke {
            width,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..Stroke::default()
        };
        m.stroke_path(&path, paint, &style, t, None);
    }
}

#[inline(never)]
pub fn circle(m: &mut Pixmap, t: Transform, x: f32, y: f32, r: f32, c: Rgb, a: u8) {
    fill(m, t, PathBuilder::from_circle(x, y, r), &solid(c, a));
}

#[inline(never)]
pub fn polyline(points: &[P], close: bool) -> Option<Path> {
    let mut pb = PathBuilder::new();
    let (first, rest) = points.split_first()?;
    pb.move_to(first.0, first.1);
    for p in rest {
        pb.line_to(p.0, p.1);
    }
    if close {
        pb.close();
    }
    pb.finish()
}

#[inline(never)]
pub fn line(m: &mut Pixmap, t: Transform, points: &[P], c: Rgb, width: f32) {
    stroke(m, t, polyline(points, false), c, 255, width);
}

/// Cubic outline: a start point, then (control, control, end) triples.
#[inline(never)]
pub fn curve(start: P, segments: &[[P; 3]], close: bool) -> Option<Path> {
    let mut pb = PathBuilder::new();
    pb.move_to(start.0, start.1);
    for [a, b, c] in segments {
        pb.cubic_to(a.0, a.1, b.0, b.1, c.0, c.1);
    }
    if close {
        pb.close();
    }
    pb.finish()
}

#[inline(never)]
fn quad(from: P, ctrl: P, to: P) -> Option<Path> {
    let mut pb = PathBuilder::new();
    pb.move_to(from.0, from.1);
    pb.quad_to(ctrl.0, ctrl.1, to.0, to.1);
    pb.finish()
}

fn quad_at(from: P, ctrl: P, to: P, t: f32) -> P {
    let (a, b, c) = ((1.0 - t) * (1.0 - t), 2.0 * t * (1.0 - t), t * t);
    (a * from.0 + b * ctrl.0 + c * to.0, a * from.1 + b * ctrl.1 + c * to.1)
}

/// Opaque linear gradient between two points.
#[inline(never)]
pub fn ramp(from: P, to: P, c0: Rgb, c1: Rgb) -> Paint<'static> {
    wash(from, to, &[(0.0, c0, 255), (1.0, c1, 255)])
}

/// Linear gradient through (position, colour, opacity) stops.
#[inline(never)]
fn wash(from: P, to: P, stops: &[(f32, Rgb, u8)]) -> Paint<'static> {
    let (_, c, a) = stops[0];
    let mut paint = solid(c, a);
    let stops = stops.iter().map(|&(at, c, a)| GradientStop::new(at, color(c, a))).collect();
    let (from, to) = (Point::from_xy(from.0, from.1), Point::from_xy(to.0, to.1));
    if let Some(shader) = LinearGradient::new(from, to, stops, SpreadMode::Pad, Transform::identity()) {
        paint.shader = shader;
    }
    paint
}

/// Soft elliptical glow or shadow painted into a sprite.
#[inline(never)]
fn glow(m: &mut Pixmap, t: Transform, x: f32, y: f32, rx: f32, ry: f32, c: Rgb, a: u8) {
    let centre = Point::from_xy(0.0, 0.0);
    let stops = [(0.0, 1.0), (0.25, 0.68), (0.5, 0.29), (0.75, 0.07), (1.0, 0.0)]
        .map(|(at, k)| GradientStop::new(at, color(c, (a as f32 * k) as u8)))
        .to_vec();
    if let Some(shader) = RadialGradient::new(centre, centre, 1.0, stops, SpreadMode::Pad, Transform::identity()) {
        let paint = Paint { shader, ..Paint::default() };
        let t = t.pre_translate(x, y).pre_scale(rx, ry);
        fill(m, t, PathBuilder::from_circle(0.0, 0.0, 1.0), &paint);
    }
}

/// Glossy ball lit from the upper left.
#[inline(never)]
fn ball(m: &mut Pixmap, t: Transform, x: f32, y: f32, r: f32, light: Rgb, mid: Rgb, dark: Rgb) {
    let stops = vec![
        GradientStop::new(0.0, color(light, 255)),
        GradientStop::new(0.45, color(mid, 255)),
        GradientStop::new(1.0, color(dark, 255)),
    ];
    let focus = Point::from_xy(x - r * 0.35, y - r * 0.4);
    let mut paint = solid(mid, 255);
    if let Some(shader) = RadialGradient::new(focus, focus, r * 1.45, stops, SpreadMode::Pad, Transform::identity()) {
        paint.shader = shader;
    }
    fill(m, t, PathBuilder::from_circle(x, y, r), &paint);
}

/// Radial bloom: a bright heart with a long, soft skirt.
fn bloom(r: f32, c: Rgb, strength: f32, s: f32) -> Sprite {
    Sprite::shaded(r * 2.0, r * 2.0, r, r, s, |x, y| {
        let d = ((x - r).hypot(y - r) / r).min(1.0);
        let fade = (1.0 - d) * (1.0 - d);
        let heart = bell(d * 4.5);
        (mix(c, WHITE, heart * 0.35), strength * (0.55 * fade + 0.45 * heart) * smooth(1.0, 0.8, d))
    })
}

/// Four-pointed glint.
fn glint(r: f32, c: Rgb, s: f32) -> Sprite {
    Sprite::shaded(r * 2.0, r * 2.0, r, r, s, |x, y| {
        let (dx, dy) = ((x - r).abs() / r, (y - r).abs() / r);
        let rays = (bell(dy * 9.0) * bell(dx * 2.4)).max(bell(dx * 9.0) * bell(dy * 2.4));
        let core = bell(dx.hypot(dy) * 4.5);
        let edge = smooth(1.0, 0.6, dx.max(dy));
        (mix(c, WHITE, core), (0.7 * rays + 0.6 * core) * edge)
    })
}

// ---------------------------------------------------------------- conifers

struct Needles {
    dark: Rgb,
    mid: Rgb,
    light: Rgb,
    /// 0 = bare, 1 = heavily snowed.
    snow: f32,
}

struct Conifer {
    x: f32,
    base: f32,
    height: f32,
    half: f32,
}

impl Conifer {
    /// Branch reach at relative height `f` (0 bottom, 1 top).
    fn reach(&self, f: f32) -> f32 {
        self.half * (0.03 + 0.97 * (1.0 - f).powf(0.9))
    }

    /// Point on the visible face; `u` runs from -1 (left) to 1 (right).
    fn surface(&self, f: f32, u: f32) -> P {
        let reach = self.reach(f);
        let bulge = reach * 0.24 * (1.0 - u * u).max(0.0).sqrt();
        (self.x + u * reach, self.base - self.height * (0.1 + 0.86 * f) + bulge)
    }

    fn paint(&self, m: &mut Pixmap, t: Transform, rng: &mut Rng, needles: &Needles) {
        let Conifer { x, base, height, half } = *self;
        let w = half * 0.085;
        let trunk = [(x - w, base), (x - w * 0.7, base - height * 0.3), (x + w * 0.7, base - height * 0.3), (x + w, base)];
        fill(m, t, polyline(&trunk, true), &ramp((x - w, 0.0), (x + w, 0.0), [112, 76, 50], [52, 34, 26]));
        // Dark heart, so no background shows between the branches.
        let heart = [
            (x, base - height * 0.95),
            (x + half * 0.34, base - height * 0.5),
            (x + half * 0.74, base - height * 0.13),
            (x, base - height * 0.07),
            (x - half * 0.74, base - height * 0.13),
            (x - half * 0.34, base - height * 0.5),
        ];
        fill(m, t, polyline(&heart, true), &solid(mix(needles.dark, BLACK, 0.25), 255));

        let layers = (height / 13.0).round().max(6.0) as i32;
        for k in 0..layers {
            let f = k as f32 / (layers - 1) as f32;
            let reach = self.reach(f);
            let n = (4.0 + reach / 6.5) as i32;
            // From the sides to the middle: the nearest branches come last.
            for i in 0..=n {
                let side = if i % 2 == 0 { 1.0 } else { -1.0 };
                let u = side * (1.0 - i as f32 / n as f32) + rng.range(-0.07, 0.07);
                let u = u.clamp(-1.0, 1.0);
                let mut tip = self.surface(f, u);
                tip.0 += rng.range(-0.05, 0.05) * reach;
                tip.1 += rng.range(-0.02, 0.03) * height;
                let root = (x + u * reach * 0.12, tip.1 - height * 0.12 * (1.05 - f * 0.6));
                // Moonlight comes from the left.
                let lit = 0.5 - 0.38 * u + rng.range(-0.12, 0.12);
                branch(m, t, rng, root, tip, half * 0.1 + 1.6, needles, lit);
            }
        }
    }
}

/// One drooping bough: a stem, needles on both sides, snow on top.
fn branch(m: &mut Pixmap, t: Transform, rng: &mut Rng, root: P, tip: P, needle: f32, look: &Needles, lit: f32) {
    let bend = (root.0 + (tip.0 - root.0) * 0.62, root.1 + (tip.1 - root.1) * 0.3);
    let steps = ((tip.0 - root.0).hypot(tip.1 - root.1) / 1.7).max(5.0) as i32;
    let mut tones: [PathBuilder; 3] = std::array::from_fn(|_| PathBuilder::new());
    let mut snow = PathBuilder::new();
    let mut last = root;
    for i in 0..=steps {
        let p = i as f32 / steps as f32;
        let at = quad_at(root, bend, tip, p);
        let ahead = quad_at(root, bend, tip, p + 0.05);
        let heading = (ahead.1 - at.1).atan2(ahead.0 - at.0);
        for side in [-1.0f32, 1.0] {
            let angle = heading + side * rng.range(0.45, 0.95);
            let length = needle * (1.0 - 0.55 * p) * rng.range(0.7, 1.15);
            let tone = (p * 0.6 + lit * 0.55 + rng.range(-0.32, 0.32) - 0.12) * 3.0;
            let pb = &mut tones[tone.clamp(0.0, 2.0) as usize];
            pb.move_to(at.0, at.1);
            pb.line_to(at.0 + angle.cos() * length, at.1 + angle.sin() * length);
        }
        if p > 0.3 && rng.next() < look.snow {
            snow.move_to(last.0, last.1 - needle * 0.2);
            snow.line_to(at.0, at.1 - needle * 0.2);
        }
        last = at;
    }
    let [dark, mid, light] = tones;
    stroke(m, t, dark.finish(), look.dark, 255, 1.5);
    stroke(m, t, mid.finish(), look.mid, 255, 1.2);
    stroke(m, t, light.finish(), look.light, 255, 1.0);
    if let Some(path) = snow.finish() {
        let width = needle * 0.34;
        let below = t.pre_translate(0.0, width * 0.4);
        stroke(m, below, Some(path.clone()), mix(SNOW_SHADE, look.dark, 0.25), 235, width);
        stroke(m, t, Some(path), mix(SNOW_SHADE, SNOW, 0.45 + lit * 0.6), 250, width * 0.8);
    }
}

// ---------------------------------------------------------------- props

struct Wrap {
    paper: Rgb,
    ribbon: Rgb,
    dots: bool,
}

/// Wrapped gift box with its bottom-centre at (x, bottom).
#[inline(never)]
fn gift(m: &mut Pixmap, t: Transform, x: f32, bottom: f32, w: f32, h: f32, look: &Wrap) {
    let t = t.pre_translate(x, bottom);
    let (hw, lid) = (w / 2.0, h * 0.26);
    let quad4 = |m: &mut Pixmap, x0: f32, y0: f32, x1: f32, y1: f32, light: Rgb, dark: Rgb| {
        let path = Rect::from_ltrb(x0, y0, x1, y1).map(PathBuilder::from_rect);
        fill(m, t, path, &ramp((x0, y0), (x1, y1), light, dark));
    };
    let light = mix(look.paper, WHITE, 0.18);
    let dark = mix(look.paper, INK, 0.45);
    // Box, then the ribbon round it, then the overhanging lid.
    quad4(m, -hw, -h, hw, 0.0, light, dark);
    if look.dots {
        let (nx, ny) = ((w / 6.0) as i32, (h / 5.5) as i32);
        for i in 0..nx {
            for j in 0..ny {
                let dx = -hw + 3.0 + i as f32 * 6.0 + (j % 2) as f32 * 3.0;
                if dx < hw - 1.0 {
                    circle(m, t, dx, -h + lid + 4.0 + j as f32 * 5.5, 0.8, look.ribbon, 170);
                }
            }
        }
    }
    let band = w * 0.085;
    let ribbon_light = mix(look.ribbon, WHITE, 0.35);
    let ribbon_dark = mix(look.ribbon, INK, 0.3);
    quad4(m, -band, -h, band, 0.0, ribbon_light, ribbon_dark);
    quad4(m, -hw - 1.6, -h - 1.0, hw + 1.6, -h + lid, mix(light, WHITE, 0.12), mix(look.paper, INK, 0.25));
    quad4(m, -band, -h - 1.0, band, -h + lid, ribbon_light, look.ribbon);
    stroke(m, t, polyline(&[(-hw, -h + lid + 0.8), (hw, -h + lid + 0.8)], false), INK, 80, 1.4);
    stroke(m, t, polyline(&[(-hw - 1.0, -h - 0.7), (hw + 1.0, -h - 0.7)], false), WHITE, 110, 0.8);
    // Bow: two tails, two loops and a knot.
    let (r, top) = (w.min(h * 1.3) * 0.34, -h - 1.0);
    for side in [-1.0f32, 1.0] {
        let tail = quad((0.0, top - 1.0), (side * r * 0.7, top - r * 0.2), (side * r * 0.95, top + r * 0.35));
        stroke(m, t, tail, ribbon_dark, 255, r * 0.24);
        let looped = curve(
            (0.0, top - 0.5),
            &[
                [(side * r * 0.3, top - r * 1.2), (side * r * 1.35, top - r * 1.3), (side * r * 1.2, top - r * 0.5)],
                [(side * r * 1.1, top - r * 0.05), (side * r * 0.4, top), (0.0, top - 0.5)],
            ],
            true,
        );
        let paint = ramp((0.0, top - r * 1.1), (0.0, top), ribbon_light, ribbon_dark);
        fill(m, t, looped, &paint);
        let fold = quad((side * r * 0.2, top - r * 0.25), (side * r * 0.6, top - r * 0.75), (side * r * 0.92, top - r * 0.55));
        stroke(m, t, fold, ribbon_dark, 150, r * 0.14);
    }
    ball(m, t, 0.0, top - r * 0.2, r * 0.24, ribbon_light, look.ribbon, ribbon_dark);
}

/// Faceted five-pointed star.
#[inline(never)]
fn star(m: &mut Pixmap, t: Transform, x: f32, y: f32, r: f32) {
    let corner = |i: i32| -> P {
        let angle = i as f32 * PI / 5.0 - PI / 2.0;
        let radius = if i % 2 == 0 { r } else { r * 0.44 };
        (x + angle.cos() * radius, y + angle.sin() * radius)
    };
    let outline: Vec<P> = (0..10).map(corner).collect();
    fill(m, t, polyline(&outline, true), &solid(GOLD, 255));
    for i in 0..10 {
        let shade = if i % 2 == 0 { [232, 150, 40] } else { [255, 232, 150] };
        fill(m, t, polyline(&[(x, y), corner(i), corner(i + 1)], true), &solid(shade, 255));
    }
    stroke(m, t, polyline(&outline, true), [255, 244, 200], 200, 0.8);
}

fn snowman(m: &mut Pixmap, t: Transform, x: f32, base: f32) {
    let t = t.pre_translate(x, base);
    glow(m, t, 4.0, 0.0, 34.0, 7.0, [70, 100, 150], 120);
    let bark: Rgb = [84, 58, 42];
    line(m, t, &[(-12.0, -44.0), (-25.0, -54.0), (-31.0, -53.0)], bark, 1.8);
    line(m, t, &[(-25.0, -54.0), (-27.0, -60.0)], bark, 1.4);
    for (y, r) in [(-17.0, 19.0), (-42.0, 13.5), (-62.0, 10.0)] {
        ball(m, t, 0.0, y, r, WHITE, [232, 241, 253], [146, 172, 214]);
        // Warm bounce from the Christmas tree on the right.
        glow(m, t, r * 0.55, y + r * 0.1, r * 0.45, r * 0.75, WARM, 70);
    }
    line(m, t, &[(11.0, -45.0), (24.0, -52.0), (29.0, -59.0)], bark, 1.8);
    line(m, t, &[(24.0, -52.0), (31.0, -52.0)], bark, 1.4);
    // Knitted scarf.
    stroke(m, t, quad((-9.0, -53.5), (0.0, -47.5), (9.0, -53.5)), [140, 20, 32], 255, 5.6);
    stroke(m, t, quad((-9.0, -54.5), (0.0, -48.5), (9.0, -54.5)), CRIMSON, 255, 3.6);
    line(m, t, &[(-6.0, -50.0), (-9.0, -36.0)], [168, 28, 38], 5.0);
    line(m, t, &[(-7.6, -41.0), (-6.6, -40.8)], PALE_GOLD, 1.6);
    line(m, t, &[(-8.6, -36.5), (-7.8, -36.3)], PALE_GOLD, 1.6);
    // Coal and carrot.
    for (cx, cy, r) in [(-3.0, -64.5, 1.35), (4.0, -64.5, 1.35), (1.5, -41.0, 1.5), (1.5, -34.5, 1.5)] {
        circle(m, t, cx, cy, r, INK, 255);
        circle(m, t, cx - 0.4, cy - 0.5, r * 0.3, WHITE, 200);
    }
    let carrot = polyline(&[(0.5, -63.0), (12.0, -59.6), (0.8, -59.6)], true);
    fill(m, t, carrot, &ramp((0.0, -63.0), (0.0, -59.0), [255, 168, 78], [222, 96, 30]));
    stroke(m, t, quad((-3.0, -57.6), (1.0, -55.6), (4.6, -57.4)), INK, 210, 0.9);
    // Felt hat with snow on the brim.
    let felt = ramp((-8.0, 0.0), (9.0, 0.0), [74, 70, 84], [28, 25, 34]);
    let crown = [(-7.0, -70.0), (-7.8, -85.0), (7.4, -85.0), (7.0, -70.0)];
    fill(m, t, polyline(&crown, true), &felt);
    line(m, t, &[(-6.0, -72.3), (6.0, -72.3)], RED, 3.4);
    line(m, t, &[(-11.0, -69.6), (11.0, -69.6)], [40, 36, 46], 2.8);
    line(m, t, &[(-6.0, -85.4), (5.0, -85.4)], SNOW, 2.2);
    line(m, t, &[(-10.5, -71.0), (-8.0, -71.2)], SNOW, 1.6);
}

// ---------------------------------------------------------------- corner scene

const SCENE_W: f32 = 450.0;
const SCENE_H: f32 = 330.0;
const SCENE_BASE: f32 = 306.0;
const TREE: Conifer = Conifer { x: 292.0, base: 302.0, height: 232.0, half: 86.0 };
const STAR: P = (292.0, 66.0);

/// The corner scene with everything that glows on it.
struct Corner {
    sprite: Sprite,
    /// Screen position of the sprite's anchor.
    at: P,
    /// Fairy lights on the tree and the star on top, on screen.
    lights: Vec<P>,
    star: P,
    tree_x: f32,

    pool: Sprite,
    tree_light: Sprite,
    star_art: Sprite,
    star_halo: Sprite,
    star_rays: Sprite,
}

/// The corner scene as placed on a `w` x `h` screen; `None` when it is hidden.
fn place_corner(w: f32, h: f32, s: f32, side: Side, lit: bool) -> Option<Corner> {
    if side == Side::Off {
        return None;
    }
    let left = side == Side::Left;
    let (mut sprite, lights) = corner_scene(s, lit);
    if left {
        sprite = sprite.mirrored();
    }
    let base = h - (40.0 - 6.0) * s;
    // Scene coordinates to screen coordinates.
    let x_of = |x: f32| if left { (SCENE_W - x) * s } else { w - (SCENE_W - x) * s };
    let at = |p: P| (x_of(p.0), base - (SCENE_BASE - p.1) * s);
    Some(Corner {
        sprite,
        at: (if left { 0.0 } else { w }, base),
        lights: lights.into_iter().map(at).collect(),
        star: at(STAR),
        tree_x: x_of(TREE.x),
        pool: Sprite::shaded(380.0, 60.0, 190.0, 14.0, s, |x, y| {
            (WARM, 0.3 * bell((x - 190.0) / 95.0) * bell((y - 16.0) / 17.0) * smooth(0.0, 12.0, y))
        }),
        tree_light: bloom(13.0, [255, 200, 112], 1.0, s),
        star_art: Sprite::new(34.0, 34.0, 17.0, 17.0, s, |m, t| star(m, t, 17.0, 17.0, 14.5)),
        star_halo: bloom(62.0, [255, 206, 112], 0.6, s),
        star_rays: glint(40.0, PALE_GOLD, s),
    })
}

/// Where the scene actually is: Winter Mode hides it.
fn corner_side(config: &Config) -> Side {
    if config.winter_mode {
        Side::Off
    } else {
        config.corner
    }
}

/// `lit` paints the tree's fairy lights; their positions are returned anyway.
fn corner_scene(s: f32, lit: bool) -> (Sprite, Vec<P>) {
    let mut rng = Rng(0x1225_2026);
    let mut lights: Vec<P> = Vec::new();
    let sprite = Sprite::new(SCENE_W, SCENE_H, SCENE_W, SCENE_BASE, s, |m, t| {
        // Forest: paler and bluer with distance.
        let pines = [
            (168.0, 294.0, 122.0, 37.0, 0.42),
            (442.0, 292.0, 150.0, 45.0, 0.36),
            (218.0, 297.0, 172.0, 49.0, 0.2),
            (386.0, 298.0, 198.0, 56.0, 0.14),
        ];
        for (x, base, height, half, haze) in pines {
            let needles = Needles {
                dark: mix([16, 42, 44], [104, 138, 176], haze),
                mid: mix([32, 74, 66], [128, 162, 194], haze),
                light: mix([66, 116, 98], [164, 194, 220], haze),
                snow: 0.62,
            };
            glow(m, t, x, base, half * 0.9, 7.0, [60, 90, 140], 110);
            Conifer { x, base, height, half }.paint(m, t, &mut rng, &needles);
        }

        // Light of the Christmas tree in the frosty air behind it.
        glow(m, t, TREE.x, 190.0, 158.0, 170.0, [255, 190, 104], 105);
        glow(m, t, TREE.x, TREE.base, 104.0, 12.0, [70, 60, 90], 150);
        let fir = Needles { dark: [10, 46, 32], mid: [22, 84, 50], light: [62, 128, 70], snow: 0.05 };
        TREE.paint(m, t, &mut rng, &fir);

        // Bead garlands spiral up the visible face.
        for row in 0..6 {
            let low = 0.03 + row as f32 * 0.155;
            let steps = (TREE.reach(low) * 2.3 / 3.1) as i32;
            for i in 0..=steps {
                let u = i as f32 / steps as f32 * 1.84 - 0.92;
                let (x, y) = TREE.surface(low + 0.05 * (u + 1.0), u);
                ball(m, t, x, y + 1.5, 1.35, [255, 244, 206], GOLD, [146, 88, 26]);
            }
        }

        // Ornaments and lights share the face without crowding each other.
        let mut taken: Vec<(P, f32)> = Vec::new();
        let mut place = |rng: &mut Rng, gap: f32| -> Option<P> {
            for _ in 0..60 {
                // Bias downwards, where the tree is wider.
                let f = 1.0 - rng.next().sqrt();
                let at = TREE.surface(f * 0.9 + 0.01, rng.range(-0.86, 0.86));
                if taken.iter().all(|&(p, g)| (p.0 - at.0).hypot(p.1 - at.1) > (gap + g) / 2.0) {
                    taken.push((at, gap));
                    return Some(at);
                }
            }
            None
        };
        let glass: [Rgb; 5] = [[206, 34, 44], [236, 172, 58], [40, 104, 186], [212, 222, 236], [150, 40, 110]];
        for i in 0..24 {
            let Some((x, y)) = place(&mut rng, 21.0) else { break };
            let (c, r) = (glass[i % glass.len()], if i % 3 == 0 { 5.4 } else { 4.3 });
            circle(m, t, x + 0.9, y + 1.6, r, [4, 22, 16], 120);
            ball(m, t, x, y, r, mix(c, WHITE, 0.55), c, mix(c, INK, 0.62));
            circle(m, t, x - r * 0.36, y - r * 0.42, r * 0.2, WHITE, 235);
            stroke(m, t, quad((x - r * 0.45, y + r * 0.72), (x + r * 0.5, y + r * 0.8), (x + r * 0.78, y + r * 0.1)), WARM, 130, 0.8);
            ball(m, t, x, y - r - 0.5, 1.2, PALE_GOLD, GOLD, [150, 96, 30]);
        }
        for _ in 0..56 {
            let Some((x, y)) = place(&mut rng, 9.0) else { break };
            if lit {
                glow(m, t, x, y, 12.0, 12.0, [255, 188, 92], 105);
                circle(m, t, x, y, 1.5, [255, 226, 160], 255);
            }
            lights.push((x, y));
        }
        glow(m, t, STAR.0, STAR.1, 34.0, 34.0, WARM, 170);

        snowman(m, t, 104.0, SCENE_BASE);

        let wraps = [
            (246.0, 305.0, 34.0, 30.0, Wrap { paper: [32, 98, 74], ribbon: [236, 184, 84], dots: false }),
            (352.0, 305.0, 40.0, 27.0, Wrap { paper: [186, 32, 42], ribbon: [250, 236, 214], dots: true }),
            (386.0, 307.0, 25.0, 33.0, Wrap { paper: [38, 66, 124], ribbon: [214, 224, 238], dots: true }),
            (214.0, 308.0, 26.0, 20.0, Wrap { paper: [242, 226, 200], ribbon: [196, 38, 46], dots: false }),
            (274.0, 309.0, 30.0, 19.0, Wrap { paper: [176, 30, 44], ribbon: [240, 188, 84], dots: false }),
            (319.0, 309.0, 24.0, 22.0, Wrap { paper: [226, 168, 72], ribbon: [150, 26, 38], dots: false }),
        ];
        for (x, bottom, w, h, look) in wraps {
            glow(m, t, x + 2.0, bottom, w * 0.85, 6.0, [60, 70, 110], 170);
            gift(m, t, x, bottom, w, h, &look);
        }
    });
    (sprite, lights)
}

// ---------------------------------------------------------------- snowdrift

const BANK_BOX: f32 = 96.0;

/// Logical width of the snow mound the corner scene stands on.
const MOUND_W: f32 = 620.0;

/// Its height at `from_edge` logical pixels from the scene's side of the screen.
fn mound_height(from_edge: f32) -> f32 {
    (40.0 + 1.6 * (from_edge * 0.05).sin()) * smooth(MOUND_W - 10.0, 390.0, from_edge)
}

/// A sculpted bank of snow, shaded per pixel. `shadow` darkens its lower part.
fn drift(w: i32, s: f32, height: impl Fn(f32) -> f32, deep: Rgb, glow_x: f32, warmth: f32, shadow: f32) -> Sprite {
    let width = w as f32 / s;
    // Precompute the profile: every pixel of a column shares it.
    let profile: Vec<(f32, f32)> = (0..w)
        .map(|i| {
            let x = (i as f32 + 0.5) / s;
            (height(x), (height(x + 4.0) - height(x - 4.0)) / 8.0)
        })
        .collect();
    Sprite::shaded(width, BANK_BOX, 0.0, BANK_BOX, s, |x, y| {
        let (crest, slope) = profile[((x * s) as usize).min(profile.len() - 1)];
        let depth = y - (BANK_BOX - crest);
        let cover = (depth * s + 0.5).clamp(0.0, 1.0);
        if cover == 0.0 {
            return (WHITE, 0.0);
        }
        // Light from the upper left, wind ripples, darker towards the bottom.
        let ripple = (x * 0.045 + depth * 0.21 + 2.0 * (x * 0.013).sin()).sin() * (x * 0.017 - depth * 0.09).sin();
        let body = 1.0 - smooth(-4.0, 48.0, depth) * 0.85;
        let light = body + slope * 1.9 * bell(depth / 30.0) + ripple * 0.09 * smooth(2.0, 16.0, depth);
        // Bright rim, then a hint of blue that outlines it on light walls.
        let light = light.max(1.0 - (depth - 2.0).abs() * 0.4) - 0.5 * smooth(1.6, 0.0, depth);
        let mut c = mix(deep, SNOW, light);
        let dx = (x - glow_x) / 165.0;
        let pool = bell(dx) * bell((depth - 6.0) / 34.0) * warmth;
        c = mix(c, [255, 208, 134], pool);
        c = mix(c, deep, shadow * smooth(9.0, 24.0, depth));
        (c, cover)
    })
}

// ---------------------------------------------------------------- fairy lights

struct Bulb {
    x: f32,
    y: f32,
    kind: usize,
    tilt: usize,
    rate: f32,
    phase: f32,
}

const BULB_TILTS: [f32; 3] = [-9.0, 2.0, 11.0];
const GLASS_CENTRE: f32 = 11.5; // below the cord, logical units

/// The cord strung across the top, plus every bulb on it.
fn garland(w: i32, s: f32, palette: &[Rgb; 5]) -> (Sprite, Vec<Bulb>) {
    let mut rng = Rng(0x00C0_7D1E);
    let width = w as f32 / s;
    let count = (width / 265.0).round().max(1.0) as usize;
    // Hooks at slightly uneven distances look hung by hand.
    let mut hooks = vec![-8.0];
    for i in 1..count {
        hooks.push(width * i as f32 / count as f32 + rng.range(-20.0, 20.0));
    }
    hooks.push(width + 8.0);

    let mut bulbs = Vec::new();
    let sprite = Sprite::new(width, 70.0, 0.0, 0.0, s, |m, t| {
        for pair in hooks.windows(2) {
            let (from, to) = ((pair[0], 1.0), (pair[1], 1.0));
            let span = to.0 - from.0;
            let ctrl = (from.0 + span * rng.range(0.46, 0.54), 2.0 + span * rng.range(0.25, 0.3));
            // Soft shadow, two twisted strands and a cool top light.
            stroke(m, t.pre_translate(0.8, 2.0), quad(from, ctrl, to), BLACK, 46, 3.4);
            stroke(m, t, quad(from, ctrl, to), CORD, 255, 2.3);
            let mut twist = PathBuilder::new();
            let turns = (span / 5.0) as i32;
            for i in 0..turns {
                let a = quad_at(from, ctrl, to, i as f32 / turns as f32);
                let b = quad_at(from, ctrl, to, (i as f32 + 0.55) / turns as f32);
                twist.move_to(a.0, a.1 - 0.7);
                twist.line_to(b.0, b.1 + 0.5);
            }
            stroke(m, t, twist.finish(), [92, 124, 106], 210, 0.8);

            let n = (span / 44.0).round().max(2.0) as i32;
            for i in 0..n {
                let (x, y) = quad_at(from, ctrl, to, (i as f32 + 0.5) / n as f32);
                let tilt = (rng.next() * 3.0) as usize % 3;
                let kind = bulbs.len() % BULBS.len();
                let socket = t.pre_translate(x, y).pre_concat(Transform::from_rotate(BULB_TILTS[tilt]));
                bulb_glass(m, socket, mix(palette[kind], INK, 0.35), false);
                let centre = rotate((0.0, GLASS_CENTRE), BULB_TILTS[tilt]);
                bulbs.push(Bulb {
                    x: (x + centre.0) * s,
                    y: (y + centre.1) * s,
                    kind,
                    tilt,
                    rate: rng.range(0.45, 0.95),
                    phase: rng.range(0.0, TAU),
                });
            }
        }
    });
    (sprite, bulbs)
}

/// Teardrop bulb hanging from (0, 0): socket included when unlit.
fn bulb_glass(m: &mut Pixmap, t: Transform, c: Rgb, lit: bool) {
    let glass = || {
        curve(
            (-2.2, 5.0),
            &[
                [(-5.4, 8.0), (-5.6, 13.0), (-3.0, 16.0)],
                [(-1.8, 17.6), (-0.8, 18.8), (0.0, 19.6)],
                [(0.8, 18.8), (1.8, 17.6), (3.0, 16.0)],
                [(5.6, 13.0), (5.4, 8.0), (2.2, 5.0)],
            ],
            true,
        )
    };
    if lit {
        fill(m, t, glass(), &ramp((0.0, 4.0), (0.0, 20.0), mix(c, WHITE, 0.25), c));
        // Hot filament.
        glow(m, t, 0.0, 11.0, 4.6, 6.4, mix(c, [255, 250, 230], 0.85), 255);
    } else {
        fill(m, t, glass(), &ramp((-5.0, 0.0), (5.0, 0.0), mix(c, WHITE, 0.2), mix(c, INK, 0.35)));
        let cap = Rect::from_xywh(-2.7, -0.6, 5.4, 6.2).map(PathBuilder::from_rect);
        fill(m, t, cap, &ramp((-2.7, 0.0), (2.7, 0.0), [70, 96, 82], [16, 26, 22]));
        for y in [1.4, 3.2] {
            line(m, t, &[(-2.4, y), (2.4, y)], [14, 24, 20], 0.6);
        }
    }
    stroke(m, t, quad((-2.9, 8.0), (-3.9, 10.6), (-3.1, 13.4)), WHITE, 190, 1.0);
}

fn lit_bulb(c: Rgb, tilt: f32, s: f32) -> Sprite {
    let centre = rotate((0.0, GLASS_CENTRE), tilt);
    Sprite::new(28.0, 28.0, 14.0, 14.0, s, |m, t| {
        let t = t.pre_translate(14.0 - centre.0, 14.0 - centre.1).pre_concat(Transform::from_rotate(tilt));
        bulb_glass(m, t, c, true);
    })
}

/// Everything that depends on the bulb colours.
struct Strings {
    cord: Sprite,
    bulbs: Vec<Bulb>,
    lit: Vec<Sprite>,
    halo: Vec<Sprite>,
}

/// `None` when the lights are off or hidden by Winter Mode.
fn strings(w: i32, s: f32, config: &Config) -> Option<Strings> {
    let palette = match config.lights {
        _ if config.winter_mode => return None,
        Lights::Off => return None,
        Lights::Warm => &WARM_BULBS,
        Lights::Color => &BULBS,
    };
    let (cord, bulbs) = garland(w, s, palette);
    Some(Strings {
        cord,
        bulbs,
        lit: palette.iter().flat_map(|&c| BULB_TILTS.map(|tilt| lit_bulb(c, tilt, s))).collect(),
        halo: palette.iter().map(|&c| bloom(40.0, c, 0.62, s)).collect(),
    })
}

/// The static mound under the corner scene, lit by its tree. The rest of the
/// ground is the live snowbank.
fn mound(w: i32, s: f32, side: Side) -> Option<Sprite> {
    if side == Side::Off {
        return None;
    }
    let wide = ((MOUND_W * s).ceil() as i32).min(w);
    let width = wide as f32 / s;
    let left = side == Side::Left;
    let tree = SCENE_W - TREE.x;
    let tree_x = if left { tree } else { width - tree };
    let height = move |x: f32| mound_height(if left { x } else { width - x });
    Some(drift(wide, s, height, SNOW_SHADE, tree_x, 0.62, 0.0))
}

// ---------------------------------------------------------------- Santa

const GAITS: usize = 8;
const TILTS: usize = 9;
const TILT_STEP: f32 = 2.0;
/// Distance of each reindeer in front of the sleigh; the last one leads.
const TEAM: [f32; 3] = [146.0, 240.0, 334.0];
const HAND: P = (35.0, -13.0);
const COLLAR: P = (15.0, -8.0);
const NOSE: P = (45.0, -21.0);

fn tilt_degrees(i: usize) -> f32 {
    (i as f32 - (TILTS / 2) as f32) * TILT_STEP
}

fn reindeer(m: &mut Pixmap, t: Transform, phase: f32) {
    let coat: Rgb = [166, 110, 68];
    let shade: Rgb = [92, 56, 36];
    // Gallop: the far pair is darker and drawn first.
    let legs = [(-15.0, 0.7, true), (15.0, PI + 0.7, true), (-19.0, 0.0, false), (18.0, PI, false)];
    let leg = |m: &mut Pixmap, hip: f32, offset: f32, far: bool| {
        let c = if far { mix(shade, INK, 0.3) } else { mix(coat, shade, 0.45) };
        let swing = (phase + offset).sin() * 0.8;
        let front = hip > 0.0;
        let knee = (hip + swing.sin() * 13.0, 2.0 + swing.cos() * 12.0);
        let fold = 0.45 + 0.45 * (phase + offset).cos();
        let bend = swing + if front { -fold } else { fold * 0.5 - 0.5 };
        let hoof = (knee.0 + bend.sin() * 13.0, knee.1 + bend.cos() * 13.0);
        line(m, t, &[(hip, 0.0), knee], c, 5.2);
        line(m, t, &[knee, hoof], c, 2.7);
        let toe = (hoof.0 + bend.sin() * 2.2, hoof.1 + bend.cos() * 2.2);
        line(m, t, &[hoof, toe], INK, 3.2);
    };
    for (hip, offset, far) in legs.into_iter().filter(|l| l.2) {
        leg(m, hip, offset, far);
    }
    // Antlers, far one first.
    for (dx, c) in [(-3.5, [120, 90, 62]), (1.0, [206, 170, 124])] {
        let beam = curve((27.0 + dx, -29.0), &[[(20.0 + dx, -36.0), (18.0 + dx, -44.0), (25.0 + dx, -51.0)]], false);
        stroke(m, t, beam, c, 255, 2.1);
        for (a, b) in [((21.4, -38.0), (28.0, -41.5)), ((20.4, -42.5), (13.0, -46.0)), ((21.6, -47.0), (28.5, -47.5))] {
            line(m, t, &[(a.0 + dx, a.1), (b.0 + dx, b.1)], c, 1.6);
        }
    }
    let body = curve(
        (-25.0, -6.0),
        &[
            [(-18.0, -14.0), (2.0, -11.0), (12.0, -11.0)],
            [(19.0, -13.0), (22.0, -21.0), (25.0, -28.0)],
            [(27.5, -33.0), (33.0, -32.0), (37.0, -28.0)],
            [(40.0, -25.5), (45.0, -25.5), (46.0, -22.0)],
            [(46.5, -18.5), (42.0, -17.5), (37.0, -17.8)],
            [(33.0, -17.5), (31.5, -14.0), (28.0, -5.0)],
            [(25.0, 4.0), (19.0, 8.5), (10.0, 7.5)],
            [(0.0, 5.5), (-6.0, 5.0), (-12.0, 7.5)],
            [(-22.0, 11.0), (-31.0, 3.0), (-25.0, -6.0)],
        ],
        true,
    );
    fill(m, t, body.clone(), &ramp((0.0, -26.0), (0.0, 10.0), mix(coat, WARM, 0.25), shade));
    stroke(m, t, body, INK, 70, 0.8);
    for (hip, offset, far) in legs.into_iter().filter(|l| !l.2) {
        leg(m, hip, offset, far);
    }
    glow(m, t, -18.0, -1.0, 11.0, 9.0, coat, 230); // haunch over the leg joint
    glow(m, t, 17.0, -1.0, 9.0, 8.0, coat, 230);
    glow(m, t, 27.0, -8.0, 5.0, 10.0, [232, 208, 178], 190); // chest ruff
    line(m, t, &[(-26.0, -7.0), (-31.0, -11.0)], [236, 220, 200], 3.6);
    // Ear, eye and muzzle.
    let ear = curve((26.0, -29.0), &[[(20.0, -34.0), (15.0, -33.0), (14.5, -30.5)], [(18.0, -28.0), (22.0, -26.5), (26.0, -27.0)]], true);
    fill(m, t, ear, &solid(mix(coat, shade, 0.4), 255));
    circle(m, t, 32.6, -26.4, 1.5, INK, 255);
    circle(m, t, 32.2, -26.9, 0.5, WHITE, 255);
    circle(m, t, 44.6, -21.8, 1.9, INK, 255);
    // Harness with bells.
    stroke(m, t, curve((11.0, -11.0), &[[(12.0, -3.0), (14.0, 3.0), (18.0, 7.6)]], false), RED, 255, 2.8);
    stroke(m, t, curve((19.0, -14.0), &[[(21.0, -9.0), (25.0, -7.0), (29.5, -8.5)]], false), RED, 255, 3.0);
    for (x, y) in [(20.8, -10.4), (24.4, -7.8), (12.4, -3.0), (14.6, 3.0)] {
        ball(m, t, x, y, 1.6, PALE_GOLD, GOLD, [150, 96, 30]);
    }
}

fn sleigh(m: &mut Pixmap, t: Transform) {
    let brass = |m: &mut Pixmap, path: Option<Path>, width: f32| {
        stroke(m, t, path.clone(), [140, 88, 26], 255, width);
        stroke(m, t.pre_translate(-0.2, -0.4), path, [255, 214, 116], 255, width * 0.55);
    };
    // Sack with presents peeking out.
    let wraps = [
        (-46.0, -43.0, 13.0, 13.0, -12.0, Wrap { paper: EMERALD, ribbon: CRIMSON, dots: false }),
        (-28.0, -47.0, 14.0, 12.0, 8.0, Wrap { paper: [66, 116, 200], ribbon: GOLD, dots: false }),
    ];
    for (x, y, w, h, angle, look) in wraps {
        gift(m, t.pre_translate(x, y).pre_concat(Transform::from_rotate(angle)), 0.0, 0.0, w, h, &look);
    }
    let sack = curve(
        (-52.0, -40.0),
        &[
            [(-44.0, -48.0), (-26.0, -49.0), (-19.0, -42.0)],
            [(-10.0, -30.0), (-8.0, -10.0), (-14.0, 0.0)],
            [(-28.0, 6.0), (-48.0, 2.0), (-55.0, -8.0)],
            [(-60.0, -20.0), (-58.0, -32.0), (-52.0, -40.0)],
        ],
        true,
    );
    fill(m, t, sack, &ramp((-56.0, -40.0), (-10.0, 0.0), [186, 142, 92], [98, 66, 42]));
    stroke(m, t, quad((-52.0, -39.0), (-36.0, -34.0), (-19.0, -41.0)), [92, 60, 38], 255, 2.2);
    stroke(m, t, quad((-40.0, -34.0), (-46.0, -20.0), (-42.0, -6.0)), [104, 70, 44], 150, 1.6);

    // Santa: coat, belt, beard, face and hat.
    let coat = curve(
        (-6.0, -2.0),
        &[
            [(-10.0, -18.0), (-4.0, -33.0), (7.0, -34.0)],
            [(20.0, -34.0), (27.0, -20.0), (26.0, 0.0)],
            [(16.0, 6.0), (2.0, 6.0), (-6.0, -2.0)],
        ],
        true,
    );
    fill(m, t, coat, &ramp((-6.0, -32.0), (24.0, 2.0), [226, 52, 54], [128, 16, 28]));
    stroke(m, t, quad((-7.0, -9.0), (10.0, -4.0), (26.0, -9.0)), INK, 255, 3.6);
    circle(m, t, 17.0, -6.8, 2.2, GOLD, 255);
    ball(m, t, 13.0, -43.0, 8.4, [255, 222, 196], [246, 192, 160], [206, 136, 110]);
    let beard = curve(
        (5.0, -43.0),
        &[
            [(6.0, -37.0), (13.0, -39.0), (20.5, -39.5)],
            [(23.0, -33.0), (19.0, -24.0), (12.0, -22.5)],
            [(3.0, -24.0), (0.0, -36.0), (5.0, -43.0)],
        ],
        true,
    );
    fill(m, t, beard, &ramp((4.0, -42.0), (16.0, -22.0), WHITE, [188, 202, 224]));
    stroke(m, t, quad((13.5, -39.6), (17.5, -37.0), (21.5, -39.4)), WHITE, 255, 2.6);
    circle(m, t, 21.0, -42.4, 2.1, [236, 142, 122], 255);
    circle(m, t, 16.6, -45.0, 1.1, INK, 255);
    let hat = curve(
        (4.0, -47.0),
        &[
            [(5.0, -58.0), (0.0, -62.0), (-11.0, -57.0)],
            [(-4.0, -68.0), (17.0, -67.0), (21.5, -48.5)],
        ],
        true,
    );
    fill(m, t, hat, &ramp((0.0, -64.0), (14.0, -46.0), [226, 52, 54], [138, 18, 30]));
    stroke(m, t, quad((4.0, -47.5), (12.0, -51.5), (21.5, -48.5)), [206, 218, 236], 255, 5.0);
    stroke(m, t, quad((4.0, -48.0), (12.0, -52.0), (21.5, -49.0)), WHITE, 255, 3.4);
    ball(m, t, -11.5, -56.0, 3.8, WHITE, [238, 244, 252], [176, 192, 218]);
    stroke(m, t, quad((9.0, -25.0), (18.0, -14.0), (31.0, -14.0)), [142, 20, 32], 255, 8.4);
    stroke(m, t, quad((9.0, -26.0), (18.0, -15.4), (31.0, -15.4)), [214, 46, 50], 255, 5.4);
    line(m, t, &[(31.0, -17.4), (31.4, -11.6)], WHITE, 3.8);
    circle(m, t, HAND.0, HAND.1, 3.8, [44, 38, 46], 255);

    // Sleigh.
    for (x, foot) in [(-34.0, -38.0), (18.0, 22.0)] {
        brass(m, polyline(&[(x, 22.0), (foot, 39.0)], false), 3.0);
    }
    let runner = curve((-60.0, 39.0), &[[(-30.0, 40.0), (10.0, 40.0), (36.0, 39.0)], [(64.0, 38.0), (74.0, 18.0), (62.0, 12.0)], [(55.0, 9.0), (51.0, 17.0), (57.0, 20.0)]], false);
    brass(m, runner, 3.8);
    let shell = curve(
        (-62.0, -16.0),
        &[
            [(-58.0, 14.0), (-42.0, 25.0), (-10.0, 25.0)],
            [(4.0, 25.0), (14.0, 25.0), (26.0, 25.0)],
            [(48.0, 25.0), (60.0, 10.0), (57.0, -9.0)],
            [(55.0, -20.0), (43.0, -19.0), (44.0, -10.0)],
            [(44.0, -2.0), (34.0, 2.0), (22.0, 0.0)],
            [(8.0, -2.0), (-4.0, -1.0), (-16.0, -5.0)],
            [(-32.0, -10.0), (-40.0, -27.0), (-54.0, -27.0)],
            [(-62.0, -27.0), (-64.0, -21.0), (-62.0, -16.0)],
        ],
        true,
    );
    fill(m, t, shell.clone(), &ramp((-20.0, -24.0), (0.0, 25.0), [216, 42, 48], [96, 10, 24]));
    brass(m, shell, 2.6);
    let scroll = curve((-50.0, -10.0), &[[(-44.0, 10.0), (-24.0, 17.0), (0.0, 16.0)], [(22.0, 16.0), (42.0, 16.0), (49.0, 0.0)]], false);
    stroke(m, t, scroll, [255, 206, 104], 210, 1.3);
    star(m, t, -2.0, 8.0, 5.0);
    stroke(m, t, quad((-50.0, -22.0), (-36.0, -16.0), (-24.0, -5.0)), WHITE, 70, 1.4);
}

fn tilted(size: f32, i: usize, s: f32, paint: impl FnOnce(&mut Pixmap, Transform)) -> Sprite {
    let half = size / 2.0;
    Sprite::new(size, size, half, half, s, |m, t| {
        paint(m, t.pre_translate(half, half).pre_concat(Transform::from_rotate(tilt_degrees(i))));
    })
}

/// Santa's team and everything he leaves behind. Winter Mode has no use for it.
struct SantaArt {
    sleigh: Vec<Sprite>,
    deer: Vec<Sprite>,
    rein: Sprite,
    nose: Sprite,
    dust_glint: Sprite,
    dust_soft: Sprite,
    parcel: Sprite,
    parcel_glow: Sprite,
}

impl SantaArt {
    fn new(s: f32) -> SantaArt {
        let parcel_wrap = Wrap { paper: [200, 36, 46], ribbon: [250, 200, 96], dots: false };
        SantaArt {
            sleigh: (0..TILTS).map(|i| tilted(160.0, i, s, sleigh)).collect(),
            deer: (0..TILTS * GAITS)
                .map(|n| {
                    let phase = (n % GAITS) as f32 * TAU / GAITS as f32;
                    tilted(120.0, n / GAITS, s, |m, t| reindeer(m, t, phase))
                })
                .collect(),
            rein: Sprite::new(4.0, 4.0, 2.0, 2.0, s, |m, t| {
                circle(m, t, 2.0, 2.0, 1.1, [92, 44, 26], 255);
                circle(m, t, 1.9, 1.7, 0.6, [226, 166, 84], 255);
            }),
            nose: bloom(17.0, [255, 52, 40], 0.95, s),
            dust_glint: glint(10.0, GOLD, s),
            dust_soft: bloom(20.0, [255, 190, 88], 0.42, s),
            parcel: Sprite::new(40.0, 44.0, 20.0, 36.0, s, |m, t| gift(m, t, 20.0, 36.0, 23.0, 19.0, &parcel_wrap)),
            parcel_glow: bloom(44.0, [255, 204, 116], 0.6, s),
        }
    }
}

// ---------------------------------------------------------------- aurora

/// The aurora is painted this small and stretched over the top of the screen.
const SKY_W: usize = 160;
const SKY_H: usize = 48;
/// Share of the screen height it covers.
const SKY_SHARE: f32 = 0.26;

struct Ribbon {
    colour: Rgb,
    /// Resting height of the lower edge, in buffer rows.
    base: f32,
    /// How far up the curtain fades out, in rows.
    tail: f32,
    wave: f32,
    speed: f32,
    phase: f32,
}

const RIBBONS: [Ribbon; 3] = [
    Ribbon { colour: [150, 96, 236], base: 22.0, tail: 15.0, wave: 5.1, speed: 0.11, phase: 4.2 },
    Ribbon { colour: [38, 196, 200], base: 27.0, tail: 14.0, wave: 7.3, speed: -0.14, phase: 1.9 },
    Ribbon { colour: [54, 232, 144], base: 32.0, tail: 13.0, wave: 6.2, speed: 0.17, phase: 0.0 },
];

/// Buffers of the aurora; they exist only while it is on.
struct Aurora {
    /// The low resolution sky, premultiplied.
    sky: Vec<u32>,
    /// For every screen column how far it is from one sky column to the next,
    /// in 1/256, repeated for the four channels.
    weights: Vec<u64>,
    /// Screen columns per sky column, 16.16 fixed point, inverted.
    step: usize,
}

impl Aurora {
    /// `w` is the width of the screen.
    fn new(w: i32) -> Aurora {
        let step = ((SKY_W - 1) << 16) / (w - 1).max(1) as usize;
        let weight = |x: usize| ((x * step) >> 8 & 255) as u64 * 0x0001_0001_0001_0001;
        Aurora { sky: vec![0; SKY_W * SKY_H], weights: (0..w as usize).map(weight).collect(), step }
    }

    /// The screen rows it covers.
    fn rows(w: i32, h: i32) -> i32 {
        let rows = ((h as f32 * SKY_SHARE) as i32).min(h);
        if rows < 2 || w < 2 {
            0
        } else {
            rows
        }
    }
}

/// Paints the low resolution sky for `time` into `sky` (premultiplied).
fn paint_aurora(sky: &mut [u32], time: f32) {
    // Fade to nothing before the bottom row, so no edge shows.
    let fades: [f32; SKY_H] =
        std::array::from_fn(|y| smooth(SKY_H as f32 - 1.0, SKY_H as f32 - 10.0, y as f32));
    // Every pixel of a column shares the shape of the ribbons there.
    for x in 0..SKY_W {
        let u = x as f32 / (SKY_W - 1) as f32;
        let columns = RIBBONS.map(|r| {
            let sway = (u * r.wave + time * r.speed + r.phase).sin() * 5.0
                + (u * r.wave * 2.3 - time * r.speed * 1.7 + r.phase).sin() * 2.2;
            let patch = 0.5 + 0.5 * (u * r.wave * 0.8 - time * r.speed * 2.1 + r.phase * 2.0).sin();
            let rays = 0.82 + 0.18 * (u * 58.0 + (u * 17.0 + time * 0.23 + r.phase).sin() * 3.0).sin();
            (r.base + sway, 0.3 * ((0.25 + 0.75 * patch) * rays))
        });
        for (y, &fade) in fades.iter().enumerate() {
            let fy = y as f32;
            let mut sum = [0.0f32; 4];
            for (r, &(edge, strength)) in RIBBONS.iter().zip(&columns) {
                let d = fy - edge;
                // A crisp lower edge and a long tail upwards.
                let a = strength * fade * bell(d / if d > 0.0 { 3.0 } else { r.tail });
                for (total, c) in sum.iter_mut().zip(r.colour) {
                    *total += c as f32 * a;
                }
                sum[3] += 255.0 * a;
            }
            let [red, green, blue, alpha] = sum.map(|v| v.min(255.0) as u32);
            sky[y * SKY_W + x] = alpha << 24 | red << 16 | green << 8 | blue;
        }
    }
}

impl Stage<'_> {
    /// Stretches the sky bilinearly over the top `rows` rows. It replaces what
    /// is there, so it has to be drawn first.
    fn stretch_sky(&mut self, aurora: &Aurora, rows: i32, alpha: f32) {
        let a = opacity(alpha);
        let shown = rows.min(self.floor);
        if shown <= 0 {
            return;
        }
        self.touch(0, 0, self.w, shown);
        let (sky, step) = (&aurora.sky, aurora.step);
        let mut line = [0u32; SKY_W + 1];
        for (row, out) in self.px.chunks_exact_mut(self.w as usize).take(shown as usize).enumerate() {
            let at = row * ((SKY_H - 1) << 8) / (rows - 1) as usize;
            let (top, f) = (at >> 8, (at & 255) as u32);
            let below = (top + 1).min(SKY_H - 1);
            for x in 0..SKY_W {
                line[x] = scale_px(lerp_px(sky[top * SKY_W + x], sky[below * SKY_W + x], f), a);
            }
            line[SKY_W] = line[SKY_W - 1];
            // One run of screen columns between each two sky columns.
            let mut from = 0;
            for i in 0..SKY_W {
                let to = if step == 0 { out.len() } else { (((i + 1) << 16).div_ceil(step)).min(out.len()) };
                if to <= from {
                    continue;
                }
                let (dst, weights) = (&mut out[from..to], &aurora.weights[from..to]);
                let (p, q) = (line[i], line[i + 1]);
                let done = simd::stretch(dst, p, q, weights);
                for (dst, &f) in dst[done..].iter_mut().zip(&weights[done..]) {
                    *dst = lerp_px(p, q, f as u32 & 0xFFFF);
                }
                from = to;
            }
        }
    }
}

// ---------------------------------------------------------------- frost

/// Side of the square each frosted corner is painted in, logical units.
const FROST: f32 = 260.0;

/// A fern of ice: a spine with shorter spines along it, `depth` times over.
fn fern(m: &mut Pixmap, t: Transform, rng: &mut Rng, from: P, angle: f32, length: f32, depth: u32) {
    let bend = rng.range(-0.25, 0.25);
    let at = |p: f32| {
        let a = angle + bend * p;
        (from.0 + a.cos() * length * p, from.1 + a.sin() * length * p)
    };
    // Fainter the further it has grown from the corner.
    let far = smooth(FROST * 0.8, 0.0, at(0.5).0.hypot(at(0.5).1));
    let alpha = (far * (70.0 + 40.0 * depth as f32)) as u8;
    let spine = polyline(&[from, at(0.5), at(1.0)], false);
    stroke(m, t, spine, [214, 234, 255], alpha, 0.35 + 0.3 * depth as f32);
    if depth == 0 {
        return;
    }
    let nodes = (length / 9.0).clamp(2.0, 7.0) as i32;
    for i in 1..=nodes {
        let p = i as f32 / (nodes + 1) as f32;
        for side in [-1.0f32, 1.0] {
            let reach = length * 0.42 * (1.0 - p) * rng.range(0.6, 1.2);
            let turn = angle + bend * p + side * rng.range(0.85, 1.15);
            fern(m, t, rng, at(p), turn, reach, depth - 1);
        }
    }
}

/// Frost for the top left and top right corners. The bottom ones are the same
/// pictures upside down.
fn frost_corners(w: f32, h: f32, s: f32) -> [Sprite; 2] {
    let size = FROST.min(w.min(h) / s * 0.4);
    let k = size / FROST;
    let mut ice = Sprite::shaded_uncut(size, size, 0.0, 0.0, s, &|x, y| {
        let (x, y) = (x / k, y / k);
        // A misty rim hugging both edges, broken up by slow noise.
        let noise = (x * 0.11 + (y * 0.07).sin() * 2.0).sin() * (y * 0.13 + (x * 0.05).sin() * 2.0).sin();
        let near = smooth(FROST * 0.85, 0.0, x.hypot(y));
        let rim = bell(x.min(y) / 34.0);
        ([190, 218, 255], near * near * (0.16 + 0.22 * rim) * (1.0 + 0.45 * noise))
    });
    let needles = Sprite::uncut(size, size, 0.0, 0.0, s, |m, t| {
        let t = t.pre_scale(k, k);
        let mut rng = Rng(0x0F05_7ED1);
        for (angle, length) in [(0.18, 120.0), (0.5, 92.0), (0.8, 140.0), (1.12, 90.0), (1.4, 112.0)] {
            fern(m, t, &mut rng, (0.0, 0.0), angle, length, 2);
        }
        // Shorter growths creeping in from the two edges.
        for i in 0..5 {
            let along = 34.0 + i as f32 * 34.0 + rng.range(-9.0, 9.0);
            let length = (78.0 - i as f32 * 12.0) * rng.range(0.8, 1.15);
            let (down, across) = (rng.range(0.7, 1.5), rng.range(0.07, 0.87));
            fern(m, t, &mut rng, (along, 0.0), down, length, 1);
            fern(m, t, &mut rng, (0.0, along), across, length, 1);
        }
    });
    for (dst, &src) in ice.px.iter_mut().zip(&needles.px) {
        over(dst, src, 255);
    }
    let ice = ice.cut();
    let right = ice.mirrored();
    [ice, right]
}

// ---------------------------------------------------------------- snowflakes

/// Cached orientations of a flake across the 60 degrees after which a
/// six-armed shape repeats. One step moves the tip of the largest crystal by
/// about 0.15 logical pixels, too little to see.
const TURNS: usize = 64;

/// A foreground crystal: radius and its V-shaped side branches as
/// (position along the arm, length), both relative to the radius.
const CRYSTALS: [(f32, &[(f32, f32)]); 4] = [
    (5.5, &[(0.55, 0.36)]),
    (6.5, &[(0.42, 0.3), (0.72, 0.22)]),
    (7.5, &[(0.64, 0.34)]),
    (8.8, &[(0.34, 0.24), (0.56, 0.3), (0.78, 0.18)]),
];
/// Midground sprites: two six-ray stars, then two dots.
const MID_KINDS: usize = 4;
const FAR_KINDS: usize = 2;

/// Six-armed snowflake with a tight glow.
fn crystal(r: f32, branches: &[(f32, f32)], turn: f32, s: f32) -> Sprite {
    let half = r + 2.5;
    Sprite::new(half * 2.0, half * 2.0, half, half, s, |m, t| {
        glow(m, t, half, half, half, half, WHITE, 52);
        let t = t.pre_translate(half, half);
        let mut pb = PathBuilder::new();
        for arm in 0..6 {
            let a = arm as f32 * PI / 3.0 + turn;
            let (sin, cos) = a.sin_cos();
            pb.move_to(0.0, 0.0);
            pb.line_to(cos * r, sin * r);
            for &(along, length) in branches {
                let node = (cos * r * along, sin * r * along);
                let tip = |side: f32| {
                    let (sin, cos) = (a + side).sin_cos();
                    (node.0 + cos * r * length, node.1 + sin * r * length)
                };
                let (one, other) = (tip(-0.85), tip(0.85));
                pb.move_to(one.0, one.1);
                pb.line_to(node.0, node.1);
                pb.line_to(other.0, other.1);
            }
        }
        let shape = pb.finish();
        // A whisper of an edge, only there for light wallpapers.
        stroke(m, t, shape.clone(), [96, 132, 188], 46, 1.9);
        stroke(m, t, shape, WHITE, 255, 0.95);
        circle(m, t, 0.0, 0.0, 1.1, WHITE, 255);
    })
}

/// Small six-ray star without branches.
fn star_flake(r: f32, turn: f32, s: f32) -> Sprite {
    crystal(r, &[], turn, s)
}

/// Round flake, centred on a pixel. Its edge fades over `soft` pixels to either
/// side; a dot of about one pixel needs some, or its brightness would pulse as
/// it glides from pixel to pixel.
pub fn speck(r: f32, soft: f32, s: f32) -> Sprite {
    let r = r * s;
    let half = (r + soft + 0.7).ceil() + 0.5;
    Sprite::shaded(half * 2.0, half * 2.0, half, half, 1.0, |x, y| {
        let d = (x - half).hypot(y - half);
        let core = smooth(r + soft, r - soft, d);
        let edge = 0.16 * smooth(r + soft + 0.7, r, d);
        let a = core + edge * (1.0 - core);
        (mix([96, 132, 188], WHITE, if a > 0.0 { core / a } else { 0.0 }), a)
    })
}

/// 32bpp BGRA pixels with straight alpha, as `CreateIconIndirect` expects.
pub fn tray_icon(size: u32) -> Vec<u32> {
    let mut map = Pixmap::new(size, size).expect("icon allocation");
    let t = Transform::from_scale(size as f32 / 32.0, size as f32 / 32.0);
    line(&mut map, t, &[(16.0, 26.0), (16.0, 31.0)], [92, 56, 34], 4.0);
    for (apex, base, half) in [(13.0, 28.0, 14.0), (8.0, 20.0, 11.0), (4.0, 13.0, 8.0)] {
        let points = [(16.0, apex), (16.0 + half, base), (16.0 - half, base)];
        fill(&mut map, t, polyline(&points, true), &solid([40, 170, 85], 255));
    }
    star(&mut map, t, 16.0, 6.0, 6.0);
    for (x, y, c) in [(12.0, 17.0, CRIMSON), (20.0, 23.0, GOLD), (10.0, 25.0, ICE)] {
        circle(&mut map, t, x, y, 2.2, c, 255);
    }
    map.pixels()
        .iter()
        .map(|p| {
            let c = p.demultiply();
            u32::from_le_bytes([c.blue(), c.green(), c.red(), c.alpha()])
        })
        .collect()
}

/// Rounded rectangle; `r` is the corner radius.
#[inline(never)]
fn rounded(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<Path> {
    let r = r.min(w / 2.0).min(h / 2.0);
    let k = r * 0.4477; // control points of a quarter circle, from the corner
    let (x1, y1) = (x + w, y + h);
    curve(
        (x + r, y),
        &[
            [(x + r, y), (x1 - r, y), (x1 - r, y)],
            [(x1 - k, y), (x1, y + k), (x1, y + r)],
            [(x1, y + r), (x1, y1 - r), (x1, y1 - r)],
            [(x1, y1 - k), (x1 - k, y1), (x1 - r, y1)],
            [(x1 - r, y1), (x + r, y1), (x + r, y1)],
            [(x + k, y1), (x, y1 - k), (x, y1 - r)],
            [(x, y1 - r), (x, y + r), (x, y + r)],
            [(x, y + k), (x + k, y), (x + r, y)],
        ],
        true,
    )
}

/// A dark surface with a hairline border just inside its edge (device pixels).
fn surface(m: &mut Pixmap, x: f32, y: f32, w: f32, h: f32, r: f32, line: f32, body: (Rgb, u8), edge: u8) {
    let t = Transform::identity();
    fill(m, t, rounded(x, y, w, h, r), &solid(body.0, body.1));
    let half = line / 2.0;
    let inner = rounded(x + half, y + half, w - line, h - line, r - half);
    stroke(m, t, inner, WHITE, edge, line);
}

/// Logical top and height of the visible pill inside its hitbox.
const PILL_TOP: f32 = 4.0;
const PILL_SIZE: (f32, f32) = (56.0, 14.0);

/// The quick menu pill, floating just below the top of its hitbox.
pub struct Handle(Sprite);

impl Handle {
    /// `w` and `h` are device pixels, `s` is the DPI scale.
    pub fn new(w: i32, h: i32, s: f32) -> Handle {
        Handle(Sprite::uncut(w as f32, h as f32, 0.0, 0.0, 1.0, |m, _| {
            let (pw, ph) = ((PILL_SIZE.0 * s).round(), (PILL_SIZE.1 * s).round());
            let (x, y) = (((w as f32 - pw) / 2.0).round(), (PILL_TOP * s).round());
            let line = s.floor().max(1.0);
            surface(m, x, y, pw, ph, ph / 2.0, line, ([24, 24, 28], 199), 36);
            // Grabber bar.
            let (bw, bh) = ((20.0 * s).round(), (3.0 * s).round());
            let bar = rounded(x + (pw - bw) / 2.0, y + ((ph - bh) / 2.0).round(), bw, bh, bh / 2.0);
            fill(m, Transform::identity(), bar, &solid(WHITE, 150));
        }))
    }

    /// Draws at opacity `shade` (0..=255). No pixel ever drops below alpha 1:
    /// Windows passes clicks through fully transparent ones.
    pub fn draw(&self, c: &mut Canvas, shade: u32) {
        for (dst, &src) in c.px.iter_mut().zip(&self.0.px) {
            *dst = scale_px(src, shade).max(0x0100_0000);
        }
    }
}

// ---------------------------------------------------------------- popover menu

/// Rows of the popover, top to bottom: Santa, shoveler, clear snow, pause or
/// resume, settings, exit.
pub const MENU_ROWS: usize = 6;
const EXIT_ROW: usize = MENU_ROWS - 1;
const SOFT_RED: Rgb = [255, 69, 58];
const RED_TEXT: Rgb = [255, 105, 97];

/// A box in device pixels.
#[derive(Clone, Copy)]
pub struct Frame {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Frame {
    pub fn contains(&self, x: i32, y: i32) -> bool {
        x >= self.x && x < self.x + self.w && y >= self.y && y < self.y + self.h
    }
}

/// A rounded box in device pixels, for drawing; `r` is the corner radius.
#[derive(Clone, Copy)]
pub struct Shape {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub r: f32,
}

impl Shape {
    /// The same outline moved inwards by `d`, or outwards if negative.
    pub fn inset(self, d: f32) -> Shape {
        Shape {
            x: self.x + d,
            y: self.y + d,
            w: self.w - 2.0 * d,
            h: self.h - 2.0 * d,
            r: (self.r - d).max(0.0),
        }
    }

    fn path(self) -> Option<Path> {
        rounded(self.x, self.y, self.w, self.h, self.r)
    }
}

impl Frame {
    pub fn shape(&self, r: f32) -> Shape {
        Shape { x: self.x as f32, y: self.y as f32, w: self.w as f32, h: self.h as f32, r }
    }
}

/// Thickness of a hairline at scale `s`, in whole pixels.
pub fn hairline(s: f32) -> f32 {
    s.floor().max(1.0)
}

/// Tint of the glass, and its opacity over the blur and without one.
const GLASS: Rgb = [18, 20, 26];
const GLASS_ALPHA: (u8, u8) = (143, 242);
const COOL_WHITE: Rgb = [226, 236, 255];
/// Highlight colour of the rim where the light hits it.
const RIM_LIGHT: Rgb = [244, 248, 255];

/// The body of a glass window: tint, sheen and specular rim, as premultiplied
/// pixels. It fills the window; the compositor cuts corners of `radius`.
pub fn glass_art(size: (i32, i32), radius: f32, s: f32, blurred: bool) -> Vec<u32> {
    let mut p = Painter::new(size.0, size.1);
    let whole = Frame { x: 0, y: 0, w: size.0, h: size.1 }.shape(0.0);
    let (w, h) = (whole.w, whole.h);
    p.fill(whole, GLASS, if blurred { GLASS_ALPHA.0 } else { GLASS_ALPHA.1 });
    p.shade(Shape { h: h * 0.28, ..whole }, (COOL_WHITE, 18), (COOL_WHITE, 0));

    // Lit from above, slightly from the left.
    let line = hairline(s);
    let stops = [(0.0, RIM_LIGHT, 71), (0.3, WHITE, 36), (1.0, WHITE, 20)];
    let light = wash((0.0, 0.0), (w * 0.35, h), &stops);
    let rim = Shape { r: radius, ..whole }.inset(line / 2.0);
    stroke_with(&mut p.0, Transform::identity(), rim.path(), &light, line);

    let mut px = vec![0; (size.0 * size.1) as usize];
    p.onto(&mut Canvas { px: &mut px, w: size.0, h: size.1 });
    px
}

/// A transparent layer for flat vector shapes, in device pixels.
pub struct Painter(Pixmap);

impl Painter {
    pub fn new(w: i32, h: i32) -> Painter {
        Painter(Pixmap::new(w.max(1) as u32, h.max(1) as u32).expect("layer allocation"))
    }

    /// A radius of half the height gives a pill.
    pub fn fill(&mut self, shape: Shape, c: Rgb, a: u8) {
        fill(&mut self.0, Transform::identity(), shape.path(), &solid(c, a));
    }

    /// Fills with a gradient from the top of the shape to its bottom.
    pub fn shade(&mut self, shape: Shape, top: (Rgb, u8), bottom: (Rgb, u8)) {
        let paint = wash((0.0, shape.y), (0.0, shape.y + shape.h), &[(0.0, top.0, top.1), (1.0, bottom.0, bottom.1)]);
        fill(&mut self.0, Transform::identity(), shape.path(), &paint);
    }

    /// A border just inside the shape, its opacity running from `top` to
    /// `bottom`.
    pub fn rim(&mut self, shape: Shape, line: f32, c: Rgb, top: u8, bottom: u8) {
        let paint = wash((0.0, shape.y), (0.0, shape.y + shape.h), &[(0.0, c, top), (1.0, c, bottom)]);
        stroke_with(&mut self.0, Transform::identity(), shape.inset(line / 2.0).path(), &paint, line);
    }

    /// The white glass knob of a toggle or slider. `dim` scales opacities.
    pub fn knob(&mut self, x: f32, y: f32, r: f32, s: f32, dim: impl Fn(u8) -> u8) {
        // Stacked discs make a small soft shadow.
        for (grow, a) in [(1.8, 14), (1.1, 22), (0.4, 34)] {
            circle(&mut self.0, Transform::identity(), x, y + 0.8 * s, r + grow * s, BLACK, dim(a));
        }
        let disc = Shape { x: x - r, y: y - r, w: 2.0 * r, h: 2.0 * r, r };
        self.shade(disc, (WHITE, dim(255)), ([230, 234, 241], dim(255)));
        self.rim(disc, 0.75 * s, WHITE, dim(255), dim(90));
    }

    pub fn line(&mut self, from: (f32, f32), to: (f32, f32), c: Rgb, a: u8, width: f32) {
        stroke(&mut self.0, Transform::identity(), polyline(&[from, to], false), c, a, width);
    }

    /// Composites the layer over a canvas of the same size.
    pub fn onto(&self, canvas: &mut Canvas) {
        for (dst, p) in canvas.px.iter_mut().zip(self.0.data().chunks_exact(4)) {
            if p[3] != 0 {
                over(dst, u32::from_le_bytes([p[2], p[1], p[0], p[3]]), 255);
            }
        }
    }
}

/// Paints a coverage mask of width `mask_w` with its top left corner at (x, y).
pub fn ink_mask(c: &mut Canvas, mask: &[u8], mask_w: i32, x: i32, y: i32, rgb: Rgb, a: u8) {
    let colour = scale_px(u32::from_be_bytes([255, rgb[0], rgb[1], rgb[2]]), a as u32);
    for (i, &cover) in mask.iter().enumerate() {
        let (px, py) = (x + i as i32 % mask_w, y + i as i32 / mask_w);
        if cover != 0 && px >= 0 && py >= 0 && px < c.w && py < c.h {
            over(&mut c.px[(py * c.w + px) as usize], colour, cover as u32);
        }
    }
}

/// Popover geometry in device pixels, relative to its window.
#[derive(Clone, Copy)]
pub struct MenuLayout {
    pub size: (i32, i32),
    /// Hover and hit area of each row.
    pub rows: [Frame; MENU_ROWS],
    /// Where a label starts within its row, and how wide it may be.
    pub label_x: i32,
    pub label_w: i32,
    divider_y: i32,
    s: f32,
}

impl MenuLayout {
    pub fn new(s: f32) -> MenuLayout {
        let px = |v: f32| (v * s).round() as i32;
        let (pad, row, gap) = (px(6.0), px(30.0), px(9.0));
        let size = (px(180.0), 2 * pad + MENU_ROWS as i32 * row + gap);
        let at = |y| Frame { x: pad, y, w: size.0 - 2 * pad, h: row };
        let label_x = px(32.0);
        MenuLayout {
            size,
            rows: std::array::from_fn(|i| at(pad + i as i32 * row + if i == EXIT_ROW { gap } else { 0 })),
            label_x,
            label_w: size.0 - 2 * pad - label_x,
            divider_y: pad + EXIT_ROW as i32 * row + gap / 2,
            s,
        }
    }

    pub fn row_at(&self, x: i32, y: i32) -> Option<usize> {
        self.rows.iter().position(|r| r.contains(x, y))
    }
}

pub struct MenuArt {
    pub layout: MenuLayout,
    /// Glass and divider, which never change.
    base: Vec<u32>,
}

impl MenuArt {
    /// `radius` and `blurred` are as for `glass_art`.
    pub fn new(layout: MenuLayout, radius: f32, blurred: bool) -> MenuArt {
        let (s, (w, h)) = (layout.s, layout.size);
        let mut base = glass_art((w, h), radius, s, blurred);
        let inset = (12.0 * s).round();
        let mut rule = Painter::new(w, h);
        let divider = Shape { x: inset, y: layout.divider_y as f32, w: w as f32 - 2.0 * inset, h: hairline(s), r: 0.0 };
        rule.fill(divider, WHITE, 20);
        rule.onto(&mut Canvas { px: &mut base, w, h });
        MenuArt { layout, base }
    }

    /// `labels` are coverage masks of `label_w` by row height, one per row.
    /// `dimmed` rows are unavailable.
    pub fn draw(&self, c: &mut Canvas, hover: Option<usize>, paused: bool, dimmed: [bool; MENU_ROWS], labels: &[Vec<u8>]) {
        c.px.copy_from_slice(&self.base);
        let l = &self.layout;
        let s = l.s;
        let ink = |row: usize| match (hover == Some(row), row == EXIT_ROW) {
            _ if dimmed[row] => (WHITE, 80),
            (true, true) => (RED_TEXT, 255),
            (true, false) => (WHITE, 255),
            _ => (WHITE, 220),
        };

        let mut layer = Painter::new(l.size.0, l.size.1);
        if let Some(row) = hover {
            let pill = l.rows[row].shape(5.0 * s);
            let (c, body) = if row == EXIT_ROW { (SOFT_RED, 51) } else { (WHITE, 31) };
            layer.fill(pill, c, body);
            layer.rim(pill, hairline(s), if row == EXIT_ROW { RED_TEXT } else { WHITE }, 46, 13);
        }
        {
            let m = &mut layer.0;
            for (row, r) in l.rows.iter().enumerate() {
                // Icons are designed on a 14 x 14 grid.
                let left = r.x as f32 + (9.0 * s).round();
                let top = r.y as f32 + ((r.h as f32 - 14.0 * s) / 2.0).round();
                let t = Transform::from_row(s, 0.0, 0.0, s, left, top);
                let (rgb, a) = ink(row);
                match row {
                    0 => sparkle_icon(m, t, rgb, a),
                    1 => shovel_icon(m, t, rgb, a),
                    2 => snowflake_icon(m, t, rgb, a),
                    3 if paused => play_icon(m, t, rgb, a),
                    3 => pause_icon(m, t, rgb, a),
                    4 => gear_icon(m, t, rgb, a),
                    _ => power_icon(m, t, rgb, a),
                }
            }
        }
        layer.onto(c);

        for (row, (r, mask)) in l.rows.iter().zip(labels).enumerate() {
            let (rgb, a) = ink(row);
            ink_mask(c, mask, l.label_w, r.x + l.label_x, r.y, rgb, a);
        }
    }
}

/// A cog: eight stubby teeth on a ring, open in the middle.
fn gear_icon(m: &mut Pixmap, t: Transform, c: Rgb, a: u8) {
    stroke(m, t, PathBuilder::from_circle(7.0, 7.0, 3.6), c, a, 1.6);
    for i in 0..8 {
        let (x, y) = rotate((0.0, 1.0), i as f32 * 45.0);
        let tooth = [(7.0 + x * 4.3, 7.0 + y * 4.3), (7.0 + x * 5.6, 7.0 + y * 5.6)];
        stroke(m, t, polyline(&tooth, false), c, a, 1.9);
    }
    stroke(m, t, PathBuilder::from_circle(7.0, 7.0, 1.2), c, a, 1.0);
}

/// A large four-pointed sparkle with a small companion.
fn sparkle_icon(m: &mut Pixmap, t: Transform, c: Rgb, a: u8) {
    for (x, y, r) in [(6.0, 8.0, 6.0), (11.5, 2.5, 2.5)] {
        let mut pb = PathBuilder::new();
        pb.move_to(x, y - r);
        pb.quad_to(x, y, x + r, y);
        pb.quad_to(x, y, x, y + r);
        pb.quad_to(x, y, x - r, y);
        pb.quad_to(x, y, x, y - r);
        pb.close();
        fill(m, t, pb.finish(), &solid(c, a));
    }
}

/// A snow shovel leaning to the right.
fn shovel_icon(m: &mut Pixmap, t: Transform, c: Rgb, a: u8) {
    stroke(m, t, polyline(&[(3.0, 2.5), (9.0, 8.5)], false), c, a, 1.4);
    stroke(m, t, polyline(&[(1.6, 3.9), (4.4, 1.1)], false), c, a, 1.4);
    let blade = [(6.8, 9.8), (10.2, 6.4), (13.0, 10.2), (10.6, 12.6)];
    fill(m, t, polyline(&blade, true), &solid(c, a));
}

/// Six spokes of a snowflake.
fn snowflake_icon(m: &mut Pixmap, t: Transform, c: Rgb, a: u8) {
    for i in 0..3 {
        let (x, y) = rotate((0.0, 5.6), i as f32 * 60.0);
        stroke(m, t, polyline(&[(7.0 - x, 7.0 - y), (7.0 + x, 7.0 + y)], false), c, a, 1.3);
    }
    circle(m, t, 7.0, 7.0, 1.8, c, a);
}

fn pause_icon(m: &mut Pixmap, t: Transform, c: Rgb, a: u8) {
    for x in [3.0, 8.0] {
        fill(m, t, rounded(x, 2.0, 3.0, 10.0, 1.0), &solid(c, a));
    }
}

fn play_icon(m: &mut Pixmap, t: Transform, c: Rgb, a: u8) {
    let triangle = [(4.0, 2.5), (11.5, 7.0), (4.0, 11.5)];
    fill(m, t, polyline(&triangle, true), &solid(c, a));
}

/// Open ring with a bar through the gap.
fn power_icon(m: &mut Pixmap, t: Transform, c: Rgb, a: u8) {
    let ring: [P; 25] = std::array::from_fn(|i| {
        let (x, y) = rotate((0.0, -5.0), 40.0 + 280.0 * i as f32 / 24.0);
        (7.0 + x, 7.5 + y)
    });
    stroke(m, t, polyline(&ring, false), c, a, 1.4);
    stroke(m, t, polyline(&[(7.0, 1.2), (7.0, 6.5)], false), c, a, 1.4);
}

// ---------------------------------------------------------------- animation

#[derive(Clone, Copy, PartialEq)]
enum Layer {
    Far,
    Mid,
    Near,
}

struct Flake {
    layer: Layer,
    x: f32,
    y: f32,
    speed: f32,
    /// How strongly the wind carries it.
    drift: f32,
    sway: f32,
    frequency: f32,
    /// Runs by itself: the scene time gets too coarse for this after hours.
    phase: f32,
    alpha: f32,
    kind: usize,
    /// Place in its layer's queue: low ranks fall even in light snow.
    rank: f32,
    /// 0 = absent, 1 = fully there; eases between snowfall levels.
    presence: f32,
    /// Orientation of a foreground crystal and how fast it turns, radians.
    angle: f32,
    spin: f32,
    /// Extra velocity given by the cursor, dying away.
    push: P,
}

impl Flake {
    /// Horizontal position including the sway.
    fn sway_x(&self) -> f32 {
        self.x + self.phase.sin() * self.sway
    }
}

/// Active share of each layer (far, mid, near) relative to normal snowfall.
const DENSITY: [[f32; 3]; 3] = [[0.45, 0.45, 0.45], [1.0, 1.0, 1.0], [1.9, 1.7, 1.7]];

/// Wind gain, steady side wind (logical px/s) and fall speed gain.
fn weather(level: Snowfall) -> [f32; 3] {
    match level {
        Snowfall::Light => [0.7, 0.0, 0.9],
        Snowfall::Normal => [1.0, 0.0, 1.0],
        Snowfall::Blizzard => [2.4, 55.0, 1.45],
    }
}

fn is_active(f: &Flake, level: Snowfall) -> bool {
    let layer = f.layer as usize;
    f.rank < DENSITY[level as usize][layer] / DENSITY[Snowfall::Blizzard as usize][layer]
}

/// A shooting star on its way across the upper sky.
struct Meteor {
    x: f32,
    y: f32,
    dir: P,
    speed: f32,
    age: f32,
    life: f32,
}

/// 1 at night, 0 during the day, easing over an hour around 07:00 and 17:00.
fn night(hour: f32) -> f32 {
    1.0 - smooth(6.5, 7.5, hour) + smooth(16.5, 17.5, hour)
}

struct Santa {
    x: f32,
    y: f32,
    drop_at: f32,
    dropped: bool,
}

struct Dust {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    age: f32,
    life: f32,
    /// Glints twinkle; the others form the soft ribbon.
    glint: bool,
}

struct Parcel {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    age: f32,
    landed: f32,
}

struct Twinkle {
    /// Logical position along the snowbank.
    x: f32,
    /// How far under the snow surface it sits, logical units.
    depth: f32,
    rate: f32,
    phase: f32,
}

const PARCEL_REST: f32 = 20.0;
const PARCEL_FADE: f32 = 3.0;

pub struct Scene {
    w: f32,
    h: f32,
    s: f32,
    time: f32,
    rng: Rng,

    config: Config,
    /// Art of a feature exists only while the feature is on.
    strings: Option<Strings>,
    mound: Option<Sprite>,
    drift: Drift,
    shoveler: Shoveler,
    corner: Option<Corner>,
    twinkle: Sprite,
    twinkles: Vec<Twinkle>,
    santa_art: Option<SantaArt>,

    specks: Vec<Sprite>,
    mids: Vec<Sprite>,
    crystals: Vec<Sprite>,

    snow: Vec<Flake>,
    aurora: Option<Aurora>,
    /// How visible the aurora is at this hour.
    sky_alpha: f32,
    frost: Option<[Sprite; 2]>,
    /// Current `weather`, easing towards the chosen level.
    weather: [f32; 3],
    /// Cursor position last frame, in overlay pixels.
    cursor: Option<P>,
    /// Strength of the decorative glows; follows the time of day.
    glow: f32,
    meteor: Option<Meteor>,
    next_meteor: f32,
    meteor_dot: Sprite,
    meteor_head: Sprite,
    /// Seconds into the current gust; negative while the air is calm.
    gust: f32,
    gust_dir: f32,
    santa: Option<Santa>,
    next_santa: f32,
    dust: Vec<Dust>,
    dust_debt: f32,
    parcels: Vec<Parcel>,
    residue: Residue,
}

impl Scene {
    pub fn new(w: i32, h: i32, s: f32, config: Config) -> Scene {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |d| d.subsec_nanos());
        let mut rng = Rng(seed | 1);
        let (fw, fh) = (w as f32, h as f32);
        let width = fw / s;
        let side = corner_side(&config);

        // Density follows the logical screen area (baseline 1920x1080).
        let density = (fw * fh / (s * s) / (1920.0 * 1080.0)).clamp(0.4, 2.5);
        // Crystals in front make up about a sixth of all flakes.
        let layers = [
            // layer, count, kinds, fall speed, wind, sway, alpha
            (Layer::Far, 170.0, FAR_KINDS, (15.0, 26.0), 0.35, (2.0, 7.0), (0.7, 0.95)),
            (Layer::Mid, 75.0, MID_KINDS, (28.0, 44.0), 0.7, (7.0, 18.0), (0.85, 1.0)),
            (Layer::Near, 48.0, CRYSTALS.len(), (42.0, 68.0), 1.1, (12.0, 28.0), (0.92, 1.0)),
        ];
        let mut snow = Vec::new();
        for (layer, count, kinds, fall, drift, sway, alpha) in layers {
            // Room for a blizzard; calmer levels leave the higher ranks idle.
            let pool = (count * density * DENSITY[Snowfall::Blizzard as usize][layer as usize]) as usize;
            for i in 0..pool {
                let mut flake = Flake {
                    layer,
                    x: rng.range(0.0, fw),
                    y: rng.range(0.0, fh),
                    speed: rng.range(fall.0, fall.1) * s,
                    drift: drift * rng.range(0.8, 1.2),
                    sway: rng.range(sway.0, sway.1) * s,
                    frequency: rng.range(0.35, 0.95),
                    phase: rng.range(0.0, TAU),
                    alpha: rng.range(alpha.0, alpha.1),
                    kind: (rng.next() * kinds as f32) as usize % kinds,
                    rank: i as f32 / pool as f32,
                    presence: 0.0,
                    angle: rng.range(0.0, TAU),
                    spin: rng.range(0.25, 0.8) * if i % 2 == 0 { 1.0 } else { -1.0 },
                    push: (0.0, 0.0),
                };
                flake.presence = if is_active(&flake, config.snowfall) { 1.0 } else { 0.0 };
                snow.push(flake);
            }
        }
        // Sparkles on the snow surface.
        let twinkles = (0..(width / 60.0) as usize)
            .map(|_| {
                let x = rng.range(0.0, width);
                Twinkle {
                    x,
                    depth: rng.range(2.0, 14.0),
                    rate: rng.range(0.5, 1.1),
                    phase: rng.range(0.0, TAU),
                }
            })
            .collect();

        let next_santa = rng.range(45.0, 90.0);
        let next_meteor = rng.range(90.0, 180.0);
        Scene {
            w: fw,
            h: fh,
            s,
            time: 0.0,
            config,
            strings: strings(w, s, &config),
            mound: mound(w, s, side),
            drift: Drift::new(w, h, s),
            shoveler: Shoveler::new(width, s, seed.rotate_left(13), config.shoveler),
            corner: place_corner(fw, fh, s, side, config.lights != Lights::Off),
            twinkle: glint(7.0, [214, 232, 255], s),
            twinkles,
            santa_art: (!config.winter_mode).then(|| SantaArt::new(s)),
            specks: [0.6, 0.95].iter().map(|&r| speck(r, 0.8, s)).collect(),
            mids: vec![star_flake(3.2, 0.0, s), star_flake(4.0, PI / 6.0, s), speck(1.3, 0.8, s), speck(1.8, 0.8, s)],
            crystals: CRYSTALS
                .iter()
                .flat_map(|&(r, branches)| {
                    (0..TURNS).map(move |i| crystal(r, branches, i as f32 * PI / 3.0 / TURNS as f32, s))
                })
                .collect(),
            snow,
            aurora: config.aurora.then(|| Aurora::new(w)),
            sky_alpha: 1.0,
            frost: config.frost.then(|| frost_corners(fw, fh, s)),
            weather: weather(config.snowfall),
            cursor: None,
            glow: 1.0,
            meteor: None,
            next_meteor,
            meteor_dot: bloom(3.0, [206, 224, 255], 0.9, s),
            meteor_head: glint(7.0, [226, 238, 255], s),
            gust: -rng.range(4.0, 10.0),
            gust_dir: 1.0,
            santa: None,
            next_santa,
            dust: Vec::new(),
            dust_debt: 0.0,
            parcels: Vec::new(),
            residue: Residue::default(),
            rng,
        }
    }

    /// Takes over changed settings, repainting only the art they affect.
    pub fn apply(&mut self, config: Config) {
        if config == self.config {
            return;
        }
        let old = std::mem::replace(&mut self.config, config);
        let (w, s) = (self.w as i32, self.s);
        if config.winter_mode != old.winter_mode {
            self.santa = None;
            self.dust.clear();
            self.parcels.clear();
            self.santa_art = (!config.winter_mode).then(|| SantaArt::new(s));
        }
        if (config.lights, config.winter_mode) != (old.lights, old.winter_mode) {
            self.strings = strings(w, s, &config);
        }
        let (side, moved) = (corner_side(&config), corner_side(&config) != corner_side(&old));
        if moved {
            self.mound = mound(w, s, side);
        }
        if moved || (config.lights == Lights::Off) != (old.lights == Lights::Off) {
            self.corner = place_corner(self.w, self.h, s, side, config.lights != Lights::Off);
        }
        if config.frost != old.frost {
            self.frost = config.frost.then(|| frost_corners(self.w, self.h, s));
        }
        if config.aurora != old.aurora {
            self.aurora = config.aurora.then(|| Aurora::new(w));
        }
        if !config.shooting_stars {
            self.meteor = None;
        }
        if config.shoveler != old.shoveler {
            self.shoveler.enable(config.shoveler);
        }
    }

    /// Call when the frame buffer is replaced by a new one, which is empty.
    pub fn forget_frame(&mut self) {
        self.residue.rows.fill(0);
        self.residue.touched.clear();
    }

    /// Call when frames stop, so the next one sees no sudden cursor movement.
    pub fn forget_cursor(&mut self) {
        self.cursor = None;
    }

    pub fn trigger_santa(&mut self) {
        if self.config.winter_mode || self.santa.is_some() {
            return;
        }
        // Keep the whole arc in the upper sky, clear of the fairy lights.
        let room = (self.h / self.s * 0.42 - 210.0).max(0.0);
        self.santa = Some(Santa {
            x: -(TEAM[2] + 70.0) * self.s,
            y: (170.0 + self.climb() / self.s + self.rng.range(0.0, room * 0.6)) * self.s,
            drop_at: self.w * self.rng.range(0.2, 0.6),
            dropped: false,
        });
    }

    /// Brings the snowbank back down to the ground.
    pub fn clear_snow(&mut self) {
        self.drift.reset();
    }

    /// Keeps the snow that had piled up in the scene this one replaces.
    pub fn adopt_snow(&mut self, old: &Scene) {
        self.drift.adopt(&old.drift);
    }

    pub fn send_shoveler(&mut self) {
        if self.config.shoveler {
            self.shoveler.send();
        }
    }

    /// Height of the flight arc in pixels.
    fn climb(&self) -> f32 {
        (self.w * 0.045).min(self.h * 0.12)
    }

    /// Flight path height offset and slope in degrees at screen `x`.
    fn arc(&self, x: f32) -> (f32, f32) {
        let margin = 420.0 * self.s;
        let length = self.w + 2.0 * margin;
        let p = (x + margin) / length * PI;
        let climb = self.climb();
        (-climb * p.sin(), (-climb * p.cos() * PI / length).atan().to_degrees())
    }

    /// Screen position and tilt of a team member `ahead` of the sleigh.
    fn flight(&self, santa: &Santa, ahead: f32) -> (P, usize) {
        let x = santa.x + ahead * self.s;
        let (rise, slope) = self.arc(x);
        let bob = (self.time * 2.1 - ahead * 0.012).sin() * 3.0 * self.s;
        let tilt = (slope / TILT_STEP).round() + (TILTS / 2) as f32;
        ((x, santa.y + rise + bob), tilt.clamp(0.0, (TILTS - 1) as f32) as usize)
    }

    /// `cursor` is in overlay pixels, `hour` is the local time of day.
    pub fn update(&mut self, dt: f32, cursor: Option<P>, hour: f32) {
        let (w, h, s) = (self.w, self.h, self.s);
        self.time += dt;
        let time = self.time;
        if let Some(aurora) = &mut self.aurora {
            paint_aurora(&mut aurora.sky, time);
        }
        let dark = if self.config.day_night_glow { night(hour) } else { 1.0 };
        self.glow = if self.config.day_night_glow { 0.6 + 0.55 * dark } else { 1.0 };
        self.sky_alpha = 0.4 + 0.6 * dark;

        // A light breeze that wanders, plus a gust now and then.
        const GUST: f32 = 5.0;
        self.gust += dt;
        if self.gust > GUST {
            self.gust = -self.rng.range(9.0, 20.0);
            self.gust_dir = if self.rng.next() < 0.7 { 1.0 } else { -1.0 };
        }
        let push = (self.gust.max(0.0) / GUST * PI).sin().powi(2) * self.gust_dir;
        let ease = 1.0 - (-1.2 * dt).exp();
        for (now, goal) in self.weather.iter_mut().zip(weather(self.config.snowfall)) {
            *now += (goal - *now) * ease;
        }
        let [gain, side, fall] = self.weather;
        let breeze = (time * 0.13).sin() * 7.0 + (time * 0.31 + 1.0).sin() * 4.0 + push * 62.0;
        let wind = (breeze * gain + side) * s;

        // How the cursor moved since the last frame, if fast enough to matter.
        let previous = std::mem::replace(&mut self.cursor, cursor);
        let stir = match (previous, cursor) {
            (Some(from), Some(to)) if dt > 0.0 => {
                let (vx, vy) = ((to.0 - from.0) / dt, (to.1 - from.1) / dt);
                let speed = vx.hypot(vy);
                let limit = (1400.0 * s / speed).min(1.0);
                (speed > 20.0 * s).then_some((to, (vx * limit, vy * limit), speed * limit))
            }
            _ => None,
        };
        let reach = 85.0 * s;
        let calm = (-2.4 * dt).exp();

        let margin = 45.0 * s;
        for f in &mut self.snow {
            let wanted = is_active(f, self.config.snowfall);
            f.presence = (f.presence + if wanted { dt } else { -dt } / 1.5).clamp(0.0, 1.0);
            if f.presence == 0.0 {
                continue;
            }
            if let Some(((cx, cy), (vx, vy), speed)) = stir {
                // Cheap rejection first; the sway needs a sine.
                if (f.y - cy).abs() < reach && (f.x - cx).abs() < reach + f.sway {
                    let dx = f.sway_x() - cx;
                    let dy = f.y - cy;
                    let d = dx.hypot(dy);
                    if d < reach {
                        // Carried along, and curled round the side it is on.
                        let curl = (vx * dy - vy * dx).signum() * speed * 0.3 / d.max(1.0);
                        let goal = (vx * 0.3 - dy * curl, vy * 0.3 + dx * curl);
                        let grip = ((1.0 - d / reach) * 9.0 * dt).min(1.0);
                        f.push.0 += (goal.0 - f.push.0) * grip;
                        f.push.1 += (goal.1 - f.push.1) * grip;
                    }
                }
            }
            let above = f.y < h;
            f.angle = (f.angle + f.spin * dt).rem_euclid(TAU);
            f.phase = (f.phase + f.frequency * dt).rem_euclid(TAU);
            f.y = (f.y + (f.speed * fall + f.push.1) * dt).max(-margin);
            f.x += (wind * f.drift + f.push.0) * dt;
            f.push = (f.push.0 * calm, f.push.1 * calm);
            // Reaching the bottom edge adds to the snowbank.
            if above && f.y >= h {
                self.drift.deposit(f.sway_x() / s);
            }
            if f.y > h + margin {
                f.y = -margin;
                f.x = self.rng.range(0.0, w);
                f.push = (0.0, 0.0);
            }
            if f.x < -margin {
                f.x += w + 2.0 * margin;
            } else if f.x > w + margin {
                f.x -= w + 2.0 * margin;
            }
        }

        if self.config.shoveler {
            self.shoveler.update(dt, &mut self.drift);
        }
        let uncapped = self.config.unlimited_snow_height && !self.config.shoveler;
        self.drift.update(dt, h, uncapped, self.config.snowfall as usize);

        self.update_meteor(dt);

        if self.santa.is_none() && !self.config.winter_mode {
            self.next_santa -= dt;
            if self.next_santa <= 0.0 {
                self.trigger_santa();
            }
        }

        // About 14 seconds to cross a 1080p screen.
        let speed = 175.0 * s;
        if let Some(mut santa) = self.santa.take() {
            santa.x += speed * dt;
            let ((x, y), _) = self.flight(&santa, 0.0);

            self.dust_debt += dt * 120.0;
            while self.dust_debt >= 1.0 {
                self.dust_debt -= 1.0;
                let glint = self.rng.next() < 0.62;
                self.dust.push(Dust {
                    x: x + self.rng.range(-72.0, 20.0) * s,
                    y: y + self.rng.range(14.0, 42.0) * s,
                    vx: self.rng.range(-26.0, 14.0) * s,
                    vy: self.rng.range(-7.0, 17.0) * s,
                    age: 0.0,
                    life: if glint { self.rng.range(1.2, 3.4) } else { self.rng.range(1.0, 2.2) },
                    glint,
                });
            }

            if !santa.dropped && x >= santa.drop_at {
                santa.dropped = true;
                let (x, y) = (x - 30.0 * s, y + 50.0 * s);
                self.parcels.push(Parcel { x, y, vx: speed * 0.45, vy: 0.0, age: 0.0, landed: 0.0 });
            }
            if santa.x < w + 90.0 * s {
                self.santa = Some(santa);
            } else {
                self.next_santa = self.rng.range(45.0, 90.0);
            }
        }

        for p in &mut self.dust {
            p.x += p.vx * dt;
            p.y += p.vy * dt;
            p.vx *= 1.0 - 0.5 * dt;
            p.age += dt;
        }
        self.dust.retain(|p| p.age < p.life);

        let side_of_scene = corner_side(&self.config);
        for g in &mut self.parcels {
            g.age += dt;
            // Sinks a little into whatever snow lies here.
            let from_edge = match side_of_scene {
                Side::Left => g.x / s,
                Side::Right => (w - g.x) / s,
                Side::Off => f32::MAX,
            };
            let snow = self.drift.height_at(g.x / s).max(mound_height(from_edge));
            let floor = h - (snow - 7.0).max(1.0) * s;
            if g.landed > 0.0 {
                g.landed += dt;
                // Settles down when the snow under it is shovelled away.
                g.y = floor.min(g.y + 40.0 * s * dt).max(g.y);
                continue;
            }
            g.vy = (g.vy + 150.0 * s * dt).min(125.0 * s);
            g.vx *= (-0.9 * dt).exp();
            g.x += (g.vx + (g.age * 2.2).sin() * 16.0 * s) * dt;
            g.y += g.vy * dt;
            if g.y >= floor {
                g.y = floor;
                g.landed = dt;
            }
        }
        self.parcels.retain(|g| g.landed < PARCEL_REST + PARCEL_FADE);
    }

    fn update_meteor(&mut self, dt: f32) {
        if let Some(m) = &mut self.meteor {
            m.age += dt;
            if m.age >= m.life {
                self.meteor = None;
            }
            return;
        }
        if !self.config.shooting_stars {
            return;
        }
        self.next_meteor -= dt;
        if self.next_meteor > 0.0 {
            return;
        }
        self.next_meteor = self.rng.range(90.0, 180.0);
        let (sin, cos) = self.rng.range(16.0, 27.0f32).to_radians().sin_cos();
        let length = (self.w * self.rng.range(0.2, 0.32)).min(self.h * 0.24 / sin);
        let rightwards = self.rng.next() < 0.5;
        // Start and end both stay in the upper 30% of the screen.
        let top = self.h * 0.03;
        let y = self.rng.range(top, (self.h * 0.3 - length * sin).max(top));
        let x = self.rng.range(self.w * 0.05, (self.w * 0.95 - length * cos).max(self.w * 0.05));
        let speed = self.rng.range(620.0, 840.0) * self.s;
        self.meteor = Some(Meteor {
            x: if rightwards { x } else { self.w - x },
            y,
            dir: (if rightwards { cos } else { -cos }, sin),
            speed,
            age: 0.0,
            life: length / speed,
        });
    }

    fn draw_meteor(&self, c: &mut Stage) {
        let Some(m) = &self.meteor else { return };
        let s = self.s;
        let fade = (m.age / m.life * PI).sin().max(0.0);
        let travelled = m.speed * m.age;
        let head = (m.x + m.dir.0 * travelled, m.y + m.dir.1 * travelled);
        let tail = travelled.min(130.0 * s);
        let steps = (tail / (1.6 * s)) as i32;
        for i in 0..steps {
            let f = i as f32 / steps as f32;
            let (x, y) = (head.0 - m.dir.0 * tail * f, head.1 - m.dir.1 * tail * f);
            c.glide(&self.meteor_dot, x, y, fade * 0.6 * (1.0 - f) * (1.0 - f));
        }
        c.glide(&self.meteor_head, head.0, head.1, fade * 0.85);
    }

    /// `c` must hold the last frame, or zeros after `forget_frame`.
    pub fn draw(&mut self, c: &mut Canvas) {
        let mut residue = std::mem::take(&mut self.residue);
        let floor = self.drift.solid_from(c.h);
        let sky = if self.aurora.is_some() { Aurora::rows(c.w, c.h) } else { 0 };
        residue.wipe(c, &self.drift, floor, sky.min(floor));

        // The deep part of the bank hides whatever is drawn before it.
        let mut stage = Stage { px: &mut *c.px, w: c.w, h: c.h, floor, touched: &mut residue.touched };
        self.draw_layers(&mut stage, sky);
        self.residue = residue;
    }

    fn draw_layers(&self, c: &mut Stage, sky: i32) {
        if let Some(aurora) = &self.aurora {
            c.stretch_sky(aurora, sky, self.sky_alpha);
        }
        self.draw_meteor(c);
        if let Some(art) = &self.santa_art {
            self.draw_santa(c, art);
        }
        if let Some(strings) = &self.strings {
            self.draw_lights(c, strings);
        }
        self.draw_ground(c);
        self.draw_snow(c);
        self.draw_frost(c);
    }

    fn draw_frost(&self, c: &mut Stage) {
        let Some(corners) = &self.frost else { return };
        // Thicker in a blizzard, following the wind as it picks up.
        let blizzard = ((self.weather[0] - 1.0) / (weather(Snowfall::Blizzard)[0] - 1.0)).clamp(0.0, 1.0);
        let alpha = 0.7 + 0.3 * blizzard;
        for (sprite, x) in corners.iter().zip([0.0, self.w]) {
            c.blit(sprite, x, 0.0, alpha);
            c.blit_flipped(sprite, x, self.h, alpha);
        }
    }

    fn draw_lights(&self, c: &mut Stage, strings: &Strings) {
        c.blit(&strings.cord, 0.0, 0.0, 1.0);
        for b in &strings.bulbs {
            // Slow breathing; the squared second wave adds a rare deeper dip.
            let wave = 0.5 + 0.5 * (self.time * b.rate + b.phase).sin();
            let dip = (0.5 + 0.5 * (self.time * b.rate * 0.37 + b.phase * 2.0).sin()).powi(6);
            let level = (0.62 + 0.38 * wave) * (1.0 - 0.45 * dip);
            c.blit(&strings.halo[b.kind], b.x, b.y, level * self.glow);
            c.blit(&strings.lit[b.kind * BULB_TILTS.len() + b.tilt], b.x, b.y, 0.3 + 0.7 * level);
        }
    }

    fn draw_santa(&self, c: &mut Stage, art: &SantaArt) {
        let (s, t) = (self.s, self.time);
        for p in &self.dust {
            let k = p.age / p.life;
            let fade = (k * 8.0).min(1.0) * (1.0 - k);
            if p.glint {
                let shimmer = 0.55 + 0.45 * (t * 9.0 + p.x * 0.7 + p.y).sin();
                c.glide(&art.dust_glint, p.x, p.y, fade * shimmer * 2.2);
            } else {
                c.blit(&art.dust_soft, p.x, p.y, fade * 1.2);
            }
        }
        let Some(santa) = &self.santa else { return };

        let (body, body_tilt) = self.flight(santa, 0.0);
        let pin = |at: P, offset: P, tilt: usize| -> P {
            let o = rotate(offset, tilt_degrees(tilt));
            (at.0 + o.0 * s, at.1 + o.1 * s)
        };
        // Reins run from hand to collar to collar, stamped as a dotted cord.
        let mut from = pin(body, HAND, body_tilt);
        for (i, ahead) in TEAM.into_iter().enumerate() {
            let (at, tilt) = self.flight(santa, ahead);
            let gait = (t * 11.0 + i as f32 * 2.7) as usize % GAITS;
            c.glide(&art.deer[tilt * GAITS + gait], at.0, at.1, 1.0);
            let to = pin(at, COLLAR, tilt);
            let sag = ((from.0 + to.0) / 2.0, (from.1 + to.1) / 2.0 + if i == 0 { 26.0 } else { 12.0 } * s);
            let steps = ((to.0 - from.0) / s) as i32;
            for k in 0..steps {
                let p = quad_at(from, sag, to, k as f32 / steps as f32);
                c.glide(&art.rein, p.0, p.1, 0.85);
            }
            from = to;
            if i == TEAM.len() - 1 {
                let nose = pin(at, NOSE, tilt);
                c.blit(&art.nose, nose.0, nose.1, 0.85 + 0.15 * (t * 4.0).sin());
            }
        }
        c.glide(&art.sleigh[body_tilt], body.0, body.1, 1.0);
    }

    fn draw_ground(&self, c: &mut Stage) {
        let (s, t) = (self.s, self.time);
        // Nothing to draw once the scene is snowed under, glows included.
        let corner = self.corner.as_ref().filter(|corner| {
            let left = corner.at.0.round() as i32 - corner.sprite.ax;
            let top = corner.at.1 - corner.sprite.ay as f32 - 70.0 * s;
            !self.drift.buries(left, left + corner.sprite.box_w, top)
        });
        if let Some(corner) = corner {
            self.draw_corner(c, corner);
        }
        self.draw_parcels(c);
        if let Some(mound) = &self.mound {
            let x = if corner_side(&self.config) == Side::Left { 0.0 } else { self.w - mound.box_w as f32 };
            c.blit(mound, x, self.h, 1.0);
        }
        self.drift.draw(c);
        // From here on things lie on top of the snow.
        c.floor = c.h;
        if let Some(corner) = &self.corner {
            let breath = 0.5 + 0.5 * (t * 1.1).sin();
            // The pool of light goes dark as the snow rises over the tree.
            let open = 1.0 - smooth(32.0, 70.0, self.drift.height_at(corner.tree_x / s));
            c.blit(&corner.pool, corner.tree_x, self.h - 40.0 * s, (0.6 + 0.4 * breath) * self.glow * open);
        }
        for k in &self.twinkles {
            let wave = (t * k.rate + k.phase).sin().max(0.0).powi(10);
            let height = self.drift.height_at(k.x);
            if height > k.depth + 1.0 {
                c.blit(&self.twinkle, k.x * s, self.h - (height - k.depth) * s, wave * self.glow);
            }
        }
        self.shoveler.draw(c, self.h);
    }

    /// The tree, snowman and gifts.
    fn draw_corner(&self, c: &mut Stage, corner: &Corner) {
        let (t, glow) = (self.time, self.glow);
        c.blit(&corner.sprite, corner.at.0, corner.at.1, 1.0);

        if self.config.lights != Lights::Off {
            for (i, &(x, y)) in corner.lights.iter().enumerate() {
                let n = i as f32;
                let wave = 0.5 + 0.5 * (t * (0.7 + (n * 0.618).fract()) + n * 2.4).sin();
                c.blit(&corner.tree_light, x, y, (0.4 + 0.6 * wave * wave) * glow);
            }
        }
        let (x, y) = corner.star;
        let breath = 0.5 + 0.5 * (t * 1.1).sin();
        c.blit(&corner.star_halo, x, y, (0.7 + 0.3 * breath) * glow);
        c.blit(&corner.star_art, x, y, 1.0);
        c.blit(&corner.star_rays, x, y, (0.3 + 0.3 * breath) * glow);
    }

    /// What Santa dropped; behind the snowbank, so it looks sunk in.
    fn draw_parcels(&self, c: &mut Stage) {
        let Some(art) = &self.santa_art else { return };
        let (s, glow) = (self.s, self.glow);
        for g in &self.parcels {
            let fade = 1.0 - (g.landed - PARCEL_REST).max(0.0) / PARCEL_FADE;
            let pulse = 0.8 + 0.2 * (g.age * 2.6).sin();
            c.blit(&art.parcel_glow, g.x, g.y - 10.0 * s, fade * pulse * glow);
            c.glide(&art.parcel, g.x, g.y, fade);
        }
    }

    /// Back to front; the vector is ordered by layer.
    fn draw_snow(&self, c: &mut Stage) {
        for f in &self.snow {
            if f.presence == 0.0 {
                continue;
            }
            let alpha = f.alpha * f.presence;
            let sprite = match f.layer {
                Layer::Far => &self.specks[f.kind],
                Layer::Mid => &self.mids[f.kind],
                Layer::Near => {
                    let turn = (f.angle.rem_euclid(PI / 3.0) / (PI / 3.0) * TURNS as f32) as usize;
                    &self.crystals[f.kind * TURNS + turn.min(TURNS - 1)]
                }
            };
            c.glide(sprite, f.sway_x(), f.y, alpha);
        }
    }
}
