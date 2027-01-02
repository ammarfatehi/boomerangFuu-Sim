//! The matrix unit of Apple's processors (Arm's SME2, M4 and later), spoken to directly (Speed 45). Accelerate packs the weights anew on every call, which for the six rows a
//! rollout worker has per opponent takes longer than the sums. Here they lie packed in the order they are read: 64 outputs side by side, input after input. Every sum starts
//! with its bias and takes its products in the order of the inputs, each rounded once: the bits of `allen_net::Linear::run`, however many rows there are.
//! "Hello SME!" (Remke and Breuer 2024, arXiv 2409.18779): only all four tiles in turns reach the unit's full speed. Arm's manual: entering and leaving the mode clears all z and p registers.

use std::arch::asm;

pub const WIDE: usize = 64; // outputs side by side: four tiles
const ROWS: usize = 16; // of a tile

extern "C" {
    fn sysctlbyname(name: *const std::ffi::c_char, old: *mut std::ffi::c_void, old_len: *mut usize, new: *mut std::ffi::c_void, new_len: usize) -> i32;
}

/// Does this Mac have the unit, with the 512 bits this is written for?
pub fn there() -> bool {
    static YES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let ask = |name: &std::ffi::CStr| {
        let (mut v, mut n) = (0u64, 8usize); // the answer is an int or a long: either fits, little end first
        let ok = unsafe { sysctlbyname(name.as_ptr(), (&raw mut v).cast(), &mut n, std::ptr::null_mut(), 0) } == 0;
        if ok { v } else { 0 }
    };
    *YES.get_or_init(|| std::env::var("ALLEN_SME").as_deref() != Ok("0") && ask(c"hw.optional.arm.FEAT_SME2") == 1 && ask(c"hw.optional.arm.sme_max_svl_b") == 64)
}

/// weight(output, input) of a layer -> its weights in the order `run` reads them
pub fn pack(i: usize, o: usize, weight: impl Fn(usize, usize) -> f32) -> Vec<f32> {
    let mut w = vec![0.0; o.div_ceil(WIDE) * WIDE * i];
    for r in 0..o {
        for c in 0..i {
            w[r / WIDE * WIDE * i + c * WIDE + r % WIDE] = weight(r, c);
        }
    }
    w
}

/// From this many rows on a layer of i x o is done sooner here than by `Linear::run`'s own loop
pub fn from(i: usize, o: usize) -> usize {
    LEAST.div_ceil(i * o).max(1)
}
const LEAST: usize = 40_000; // products: starting the unit and turning the rows costs about a microsecond

thread_local! { static TURNED: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) }; }

/// out (n x o) = x (n x i) W^T + b. w: from `pack`; b: at least o.
pub fn run(w: &[f32], b: &[f32], i: usize, o: usize, x: &[f32], n: usize, out: &mut [f32]) {
    assert!(there() && w.len() >= o.div_ceil(WIDE) * WIDE * i && b.len() >= o && x.len() >= n * i && out.len() >= n * o);
    TURNED.with_borrow_mut(|t| {
        let blocks = n.div_ceil(ROWS);
        t.clear();
        t.resize(blocks * ROWS * i, 0.0); // for every input its 16 rows
        for (r, x) in x[..n * i].chunks_exact(i).enumerate() {
            let t = &mut t[r / ROWS * ROWS * i..][..ROWS * i];
            for (to, v) in t[r % ROWS..].iter_mut().step_by(ROWS).zip(x) {
                *to = *v;
            }
        }
        let mut acc = [0.0f32; ROWS * WIDE];
        for (s, w) in w.chunks_exact(WIDE * i).enumerate() {
            let (at, wide) = (s * WIDE, WIDE.min(o - s * WIDE));
            for (q, t) in t.chunks_exact(ROWS * i).enumerate() {
                let m = ROWS.min(n - q * ROWS);
                for a in acc.chunks_exact_mut(WIDE).take(m) {
                    a[..wide].copy_from_slice(&b[at..at + wide]);
                }
                // the unit is there, w holds 64 x i numbers, t 16 x i and acc 16 x 64: checked above
                unsafe { tiles(w.as_ptr(), t.as_ptr(), i, acc.as_mut_ptr()) };
                for (r, a) in acc.chunks_exact(WIDE).take(m).enumerate() {
                    out[(q * ROWS + r) * o + at..][..wide].copy_from_slice(&a[..wide]);
                }
            }
        }
    });
}

/// acc (16 rows x 64 outputs) += i products each. Four inputs at a time go round the four tiles, the rest one by one.
unsafe fn tiles(w: *const f32, x: *const f32, i: usize, acc: *mut f32) {
    asm!(
        ".arch_extension sme2",
        "smstart",
        "ptrue p0.s", "ptrue pn8.s", "mov w12, #0", "mov {t}, {acc}",
        "2:", // acc into the tiles
        "ld1w {{z0.s-z3.s}}, pn8/z, [{t}]",
        "mov za0h.s[w12, 0], p0/m, z0.s", "mov za1h.s[w12, 0], p0/m, z1.s", "mov za2h.s[w12, 0], p0/m, z2.s", "mov za3h.s[w12, 0], p0/m, z3.s",
        "add {t}, {t}, #256", "add w12, w12, #1", "cmp w12, #16", "b.lt 2b",
        "cbz {four}, 4f",
        "3:", // four inputs; the weights that are needed 4 kB later are asked for now
        "prfm pldl2strm, [{a}, #4096]", "prfm pldl2strm, [{a}, #4224]", "prfm pldl2strm, [{a}, #4352]", "prfm pldl2strm, [{a}, #4480]", "prfm pldl2strm, [{a}, #4608]", "prfm pldl2strm, [{a}, #4736]", "prfm pldl2strm, [{a}, #4864]", "prfm pldl2strm, [{a}, #4992]",
        "ld1w {{z0.s-z3.s}}, pn8/z, [{x}]",
        "ld1w {{z16.s-z19.s}}, pn8/z, [{a}]", "ld1w {{z20.s-z23.s}}, pn8/z, [{a}, #4, mul vl]", "ld1w {{z24.s-z27.s}}, pn8/z, [{a}, #8, mul vl]", "ld1w {{z28.s-z31.s}}, pn8/z, [{a}, #12, mul vl]",
        "fmopa za0.s, p0/m, p0/m, z0.s, z16.s", "fmopa za1.s, p0/m, p0/m, z0.s, z17.s", "fmopa za2.s, p0/m, p0/m, z0.s, z18.s", "fmopa za3.s, p0/m, p0/m, z0.s, z19.s",
        "fmopa za0.s, p0/m, p0/m, z1.s, z20.s", "fmopa za1.s, p0/m, p0/m, z1.s, z21.s", "fmopa za2.s, p0/m, p0/m, z1.s, z22.s", "fmopa za3.s, p0/m, p0/m, z1.s, z23.s",
        "fmopa za0.s, p0/m, p0/m, z2.s, z24.s", "fmopa za1.s, p0/m, p0/m, z2.s, z25.s", "fmopa za2.s, p0/m, p0/m, z2.s, z26.s", "fmopa za3.s, p0/m, p0/m, z2.s, z27.s",
        "fmopa za0.s, p0/m, p0/m, z3.s, z28.s", "fmopa za1.s, p0/m, p0/m, z3.s, z29.s", "fmopa za2.s, p0/m, p0/m, z3.s, z30.s", "fmopa za3.s, p0/m, p0/m, z3.s, z31.s",
        "add {x}, {x}, #256", "add {a}, {a}, #1024", "subs {four}, {four}, #1", "b.ne 3b",
        "4:", "cbz {one}, 6f",
        "5:", // one input
        "ld1w {{z0.s}}, p0/z, [{x}]", "ld1w {{z16.s-z19.s}}, pn8/z, [{a}]",
        "fmopa za0.s, p0/m, p0/m, z0.s, z16.s", "fmopa za1.s, p0/m, p0/m, z0.s, z17.s", "fmopa za2.s, p0/m, p0/m, z0.s, z18.s", "fmopa za3.s, p0/m, p0/m, z0.s, z19.s",
        "add {x}, {x}, #64", "add {a}, {a}, #256", "subs {one}, {one}, #1", "b.ne 5b",
        "6:", "mov w12, #0",
        "7:", // and back
        "mov z0.s, p0/m, za0h.s[w12, 0]", "mov z1.s, p0/m, za1h.s[w12, 0]", "mov z2.s, p0/m, za2h.s[w12, 0]", "mov z3.s, p0/m, za3h.s[w12, 0]",
        "st1w {{z0.s-z3.s}}, pn8, [{acc}]",
        "add {acc}, {acc}, #256", "add w12, w12, #1", "cmp w12, #16", "b.lt 7b",
        "smstop",
        t = out(reg) _, acc = inout(reg) acc => _, x = inout(reg) x => _, a = inout(reg) w => _, four = inout(reg) i / 4 => _, one = inout(reg) i % 4 => _, out("x12") _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
        out("p0") _, out("p1") _, out("p2") _, out("p3") _, out("p4") _, out("p5") _, out("p6") _, out("p7") _, out("p8") _, out("p9") _, out("p10") _, out("p11") _, out("p12") _, out("p13") _, out("p14") _, out("p15") _, out("ffr") _,
        options(nostack)
    );
}
