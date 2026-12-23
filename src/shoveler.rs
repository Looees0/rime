//! A tiny winter character who walks along the bottom edge and shovels the
//! snowbank. All poses are painted once; a frame only blits them.

use std::f32::consts::{PI, TAU};

use tiny_skia::{Pixmap, Transform};

use crate::renderer::{circle, curve, fill, line, polyline, ramp, smooth, solid, speck, Rgb, Rng, Sprite, Stage};
use crate::snowdrift::{Drift, CLEARED, MAX_HEIGHT};

/// Walking speed and the ground covered by one full step cycle, logical px.
const SPEED: f32 = 62.0;
const STRIDE: f32 = 15.0;
const GAITS: usize = 16;
/// The toss as (seconds from its start, shovel angle in degrees); negative
/// lifts the blade. The angle eases from each key to the next.
const TOSS: [(f32, f32); 5] = [(0.0, 0.0), (0.11, 9.0), (0.24, -42.0), (0.32, -58.0), (0.52, 0.0)];
/// Range and spacing of the painted shovel angles.
const LOWEST: f32 = -60.0;
const HIGHEST: f32 = 10.0;
const ANGLE_STEP: f32 = 2.0;
/// The moment of the toss at which the snow leaves the blade.
const RELEASE: f32 = 0.23;
const RELEASE_ANGLE: f32 = -42.0;
/// Painted sizes of the heap on the blade, and the load that fills it.
const MOUNDS: usize = 16;
const FULL_LOAD: f32 = 90.0;
/// Where the arms turn, and the edge of the blade, relative to the feet.
const SHOULDER: (f32, f32) = (1.0, -13.0);
const BLADE: (f32, f32) = (14.0, -2.5);
/// How far ahead of the feet the snow gets cleared.
const REACH: f32 = 14.0;
const GRAVITY: f32 = 150.0;
/// The bank is full enough to call him out.
const CALL_AT: f32 = 0.7 * MAX_HEIGHT;

struct Walk {
    /// Logical position of his feet.
    x: f32,
    /// 1 walks to the right, -1 to the left.
    dir: f32,
    travelled: f32,
    /// Snow piled up in front of the blade, and the eased amount on show.
    load: f32,
    shown: f32,
    /// Seconds since the last toss began.
    toss: f32,
    until_next: f32,
    released: bool,
}

struct Puff {
    x: f32,
    /// Height above the bottom edge.
    y: f32,
    vx: f32,
    vy: f32,
    age: f32,
    life: f32,
    big: bool,
}

/// Poses for one walking direction.
struct Poses {
    legs: Vec<Sprite>,
    torso: Sprite,
    shovel: Vec<Sprite>,
}

struct Art {
    /// Right-facing first, then left-facing.
    poses: [Poses; 2],
    mounds: Vec<Sprite>,
    puff: [Sprite; 2],
}

pub struct Shoveler {
    s: f32,
    /// Screen width, logical.
    width: f32,
    rng: Rng,
    /// Exists only while he is enabled.
    art: Option<Art>,
    walk: Option<Walk>,
    puffs: Vec<Puff>,
    /// Seconds until he comes even if there is little snow.
    fallback: f32,
}

impl Art {
    fn new(s: f32) -> Art {
        let right = Poses {
            legs: (0..GAITS).map(|i| posed(s, |m, t| legs(m, t, i as f32 * TAU / GAITS as f32))).collect(),
            torso: posed(s, torso),
            shovel: (0..=((HIGHEST - LOWEST) / ANGLE_STEP) as usize)
                .map(|i| posed(s, |m, t| shovel(m, t, LOWEST + i as f32 * ANGLE_STEP)))
                .collect(),
        };
        let left = Poses {
            legs: right.legs.iter().map(Sprite::mirrored).collect(),
            torso: right.torso.mirrored(),
            shovel: right.shovel.iter().map(Sprite::mirrored).collect(),
        };
        Art {
            poses: [right, left],
            mounds: (0..MOUNDS)
                .map(|i| {
                    let t = i as f32 / (MOUNDS - 1) as f32;
                    mound(2.5 + 6.0 * t, 1.8 + 8.7 * t, s)
                })
                .collect(),
            puff: [speck(1.1, 0.5, s), speck(1.7, 0.5, s)],
        }
    }
}

impl Shoveler {
    pub fn new(width: f32, s: f32, seed: u32, enabled: bool) -> Shoveler {
        let mut rng = Rng(seed | 1);
        let fallback = rng.range(75.0, 140.0);
        Shoveler {
            s,
            width,
            rng,
            art: enabled.then(|| Art::new(s)),
            walk: None,
            puffs: Vec::new(),
            fallback,
        }
    }

    /// Paints his poses, or drops them along with him and his snow.
    pub fn enable(&mut self, on: bool) {
        self.walk = None;
        self.puffs.clear();
        self.art = on.then(|| Art::new(self.s));
    }

    /// Sends him across now, unless he is already on his way.
    pub fn send(&mut self) {
        if self.walk.is_some() {
            return;
        }
        let dir = if self.rng.next() < 0.75 { 1.0 } else { -1.0 };
        let x = if dir > 0.0 { -24.0 } else { self.width + 24.0 };
        self.walk = Some(Walk {
            x,
            dir,
            travelled: 0.0,
            load: 0.0,
            shown: 0.0,
            toss: 1.0,
            until_next: self.rng.range(0.6, 0.9),
            released: true,
        });
    }

    pub fn update(&mut self, dt: f32, drift: &mut Drift) {
        for p in &mut self.puffs {
            p.age += dt;
            p.vy -= GRAVITY * dt;
            p.x += p.vx * dt;
            p.y += p.vy * dt;
        }
        self.puffs.retain(|p| p.age < p.life && p.y > 0.0);

        if self.walk.is_none() {
            self.fallback -= dt;
            if self.fallback <= 0.0 || drift.average() >= CALL_AT {
                self.send();
            }
        }
        let Some(mut walk) = self.walk.take() else { return };

        walk.x += walk.dir * SPEED * dt;
        walk.travelled += SPEED * dt;
        let taken = drift.carve(walk.x + walk.dir * REACH, walk.dir, dt);
        walk.load = (walk.load + taken * 0.5).min(FULL_LOAD);
        walk.shown += (walk.load - walk.shown) * (1.0 - (-9.0 * dt).exp());

        walk.toss += dt;
        walk.until_next -= dt;
        if walk.until_next <= 0.0 {
            walk.toss = 0.0;
            walk.released = false;
            walk.until_next = self.rng.range(0.6, 0.9);
        }
        if !walk.released && walk.toss >= RELEASE {
            walk.released = true;
            walk.load *= 0.55;
            self.burst(&walk);
        }

        let gone = if walk.dir > 0.0 { walk.x > self.width + 30.0 } else { walk.x < -30.0 };
        if gone {
            self.fallback = self.rng.range(75.0, 140.0);
        } else {
            self.walk = Some(walk);
        }
    }

    /// 6 to 10 puffs leave the raised blade.
    fn burst(&mut self, walk: &Walk) {
        let (x, y) = turned(BLADE, RELEASE_ANGLE);
        let count = 6 + (self.rng.next() * 5.0) as usize;
        for _ in 0..count {
            self.puffs.push(Puff {
                x: walk.x + walk.dir * (x + self.rng.range(-2.0, 2.0)),
                y: CLEARED - y + self.rng.range(-2.0, 2.0),
                // Forward of him, on top of his own walking speed.
                vx: walk.dir * (SPEED + self.rng.range(-22.0, 34.0)),
                vy: self.rng.range(45.0, 95.0),
                age: 0.0,
                life: self.rng.range(0.8, 1.3),
                big: self.rng.next() < 0.4,
            });
        }
    }

    /// `ground` is the canvas row of the bottom edge.
    pub fn draw(&self, c: &mut Stage, ground: f32) {
        let Some(art) = &self.art else { return };
        let s = self.s;
        if let Some(walk) = &self.walk {
            let poses = &art.poses[usize::from(walk.dir < 0.0)];
            let feet = ground - (CLEARED - 1.0) * s;
            let x = walk.x * s;
            let cycle = walk.travelled / STRIDE;
            let gait = (cycle * GAITS as f32) as usize % GAITS;
            // Two soft rises per step cycle, shared by coat and shovel.
            let bob = (0.5 - 0.5 * (cycle * 2.0 * TAU).cos()) * 0.8 * s;
            let angle = toss_angle(walk.toss).clamp(LOWEST, HIGHEST);
            let pose = ((angle - LOWEST) / ANGLE_STEP).round() as usize;
            c.glide(&poses.legs[gait], x, feet, 1.0);
            c.glide(&poses.torso, x, feet - bob, 1.0);
            c.glide(&poses.shovel[pose], x, feet - bob, 1.0);
            // The pile stays on the ground while the blade is up.
            let full = (walk.shown / FULL_LOAD).clamp(0.0, 1.0);
            let size = (full * (MOUNDS - 1) as f32).round() as usize;
            let ahead = 17.5 + full * 5.0;
            let fade = (walk.shown / 8.0).min(1.0);
            c.glide(&art.mounds[size], x + walk.dir * ahead * s, ground - (CLEARED - 1.5) * s, fade);
        }
        for p in &self.puffs {
            let fade = ((p.life - p.age) / (p.life * 0.45)).min(1.0);
            c.glide(&art.puff[usize::from(p.big)], p.x * s, ground - p.y * s, fade);
        }
    }
}

/// The shovel angle `time` seconds into a toss.
fn toss_angle(time: f32) -> f32 {
    TOSS.windows(2)
        .find(|k| time < k[1].0)
        .map_or(0.0, |k| k[0].1 + (k[1].1 - k[0].1) * smooth(k[0].0, k[1].0, time))
}

/// A point of the shovel after turning it about the shoulder.
fn turned(p: (f32, f32), degrees: f32) -> (f32, f32) {
    let (sin, cos) = degrees.to_radians().sin_cos();
    let (x, y) = (p.0 - SHOULDER.0, p.1 - SHOULDER.1);
    (SHOULDER.0 + x * cos - y * sin, SHOULDER.1 + x * sin + y * cos)
}

/// A pose anchored at the feet; `paint` faces right.
fn posed(s: f32, paint: impl FnOnce(&mut Pixmap, Transform)) -> Sprite {
    Sprite::new(48.0, 40.0, 24.0, 34.0, s, |m, t| paint(m, t.pre_translate(24.0, 34.0)))
}

/// Both legs; `phase` runs through one step cycle.
fn legs(m: &mut Pixmap, t: Transform, phase: f32) {
    const BOOT: Rgb = [34, 26, 30];
    // The far leg first, a shade darker.
    for (offset, trousers) in [(PI, [38, 40, 62]), (0.0, [62, 66, 96])] {
        let a = phase + offset;
        let (x, lift) = (a.sin() * 3.6, a.cos().max(0.0) * 2.2);
        line(m, t, &[(0.0, -8.0), (x, -2.2 - lift)], trousers, 2.6);
        line(m, t, &[(x - 0.3, -1.4 - lift), (x + 2.0, -1.4 - lift)], BOOT, 2.8);
    }
}

/// Coat, head and hat.
fn torso(m: &mut Pixmap, t: Transform) {
    let coat = curve(
        (-4.6, -6.6),
        &[
            [(-4.6, -11.0), (-3.6, -16.2), (0.2, -16.2)],
            [(3.6, -16.2), (4.4, -11.0), (4.6, -6.6)],
            [(1.6, -5.6), (-1.6, -5.6), (-4.6, -6.6)],
        ],
        true,
    );
    fill(m, t, coat, &ramp((-4.0, -16.0), (4.0, -6.0), [240, 62, 60], [160, 18, 32]));
    line(m, t, &[(-4.0, -6.8), (4.0, -6.8)], [255, 255, 255], 1.3);
    // Face, eye and rosy nose.
    circle(m, t, 0.8, -17.8, 3.3, [248, 200, 168], 255);
    circle(m, t, 2.4, -18.2, 0.65, [36, 28, 34], 255);
    circle(m, t, 4.0, -17.1, 0.8, [232, 128, 110], 255);
    // Hat with a white brim and pom-pom.
    let hat = curve(
        (-3.0, -19.6),
        &[[(-3.0, -23.8), (0.0, -24.4), (1.2, -24.0)], [(3.4, -23.4), (4.6, -21.6), (4.4, -19.6)]],
        true,
    );
    fill(m, t, hat, &solid([214, 36, 46], 255));
    line(m, t, &[(-2.8, -19.9), (4.2, -19.9)], [255, 255, 255], 1.5);
    circle(m, t, -2.4, -23.6, 2.3, [120, 140, 180], 90);
    circle(m, t, -2.4, -23.6, 1.8, [255, 255, 255], 255);
}

/// Arms and shovel, turned by `degrees` about the shoulder.
fn shovel(m: &mut Pixmap, t: Transform, degrees: f32) {
    let t = t.pre_concat(Transform::from_rotate_at(degrees, SHOULDER.0, SHOULDER.1));
    line(m, t, &[(0.2, -11.4), (11.6, -4.4)], [128, 84, 48], 1.4);
    let blade = [(10.4, -6.0), (12.4, -6.6), (14.6, -2.4), (17.4, -2.0), (17.0, -0.4), (12.6, -0.8)];
    fill(m, t, polyline(&blade, true), &ramp((11.0, -6.0), (16.0, -0.5), [128, 164, 208], [62, 88, 132]));
    line(m, t, &[(12.6, -5.8), (14.6, -2.6), (17.0, -1.8)], [220, 236, 255], 0.7);
    // Sleeve and mitten.
    line(m, t, &[SHOULDER, (3.2, -10.2), (5.6, -9.0)], [186, 26, 40], 2.6);
    circle(m, t, 6.0, -8.6, 1.6, [42, 36, 48], 255);
}

/// The heap of snow being pushed, anchored at the middle of its base.
fn mound(rx: f32, ry: f32, s: f32) -> Sprite {
    let (w, h) = (rx * 2.0 + 4.0, ry + 4.0);
    Sprite::new(w, h, w / 2.0, h - 1.0, s, |m, t| {
        let t = t.pre_translate(w / 2.0, h - 1.0);
        let heap = curve(
            (-rx, 0.0),
            &[
                [(-rx * 0.85, -ry * 0.7), (-rx * 0.45, -ry * 0.55), (-rx * 0.3, -ry * 0.8)],
                [(-rx * 0.05, -ry * 1.15), (rx * 0.45, -ry * 0.95), (rx * 0.5, -ry * 0.6)],
                [(rx * 0.85, -ry * 0.55), (rx, -ry * 0.25), (rx, 0.0)],
            ],
            true,
        );
        fill(m, t.pre_translate(0.0, -0.7), heap.clone(), &solid([140, 172, 220], 200));
        fill(m, t, heap, &ramp((0.0, -ry), (0.0, 0.0), [255, 255, 255], [212, 228, 250]));
    })
}
