// Sanity check: death curves hit captures/anim_audit/deaths.md key values.
// Run: npx esbuild scripts/check-deaths.ts --bundle --platform=node --format=esm --log-level=warning | node --input-type=module
import { burntDy, burntPitchDeg, fallArmsUp, fallDy, fallLeanDeg, slicedPitchDeg, topSliceDy } from '../src/anim/deaths';

let fail = 0;
const near = (name: string, got: number, want: number, tol: number) => {
  const ok = Math.abs(got - want) <= tol;
  if (!ok) fail++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: ${got.toFixed(3)} (want ${want} +-${tol})`);
};
near('sliced pitch t=0', slicedPitchDeg(0), 0, 1e-6);
near('sliced pitch flat at 0.93s', slicedPitchDeg(0.933), 90, 0.5);
near('sliced pitch holds 1.4s', slicedPitchDeg(1.4), 90, 1e-6);
near('sliced pitch half-way ~0.73s (ease-in)', slicedPitchDeg(0.733), 47, 6);
near('top pop peak 0.2s', topSliceDy(0.2), 0.25, 0.01);
near('top 1st landing 0.6s', topSliceDy(0.6), -1.46, 0.01);
near('top bounce peak 0.85s', topSliceDy(0.85), -0.73, 0.01);
near('top 2nd landing 1.1s', topSliceDy(1.1), -1.53, 0.01);
near('burnt pitch flat at 0.67s', burntPitchDeg(0.667), 90, 0.5);
near('burnt pitch holds 1.2s', burntPitchDeg(1.2), 90, 1e-6);
near('burnt hips peak 0.33s', burntDy(0.33), 0.0192, 1e-3);
near('burnt hips drop end', burntDy(0.7), (0.34 - 0.53) * 0.64, 1e-3);
near('fall peak 0.333s', fallDy(1 / 3), (2.66 - 0.59) * 0.64, 1e-3);
near('fall crosses rest ~0.57s', fallDy(0.567), 0, 0.15);
near('fall lean 0.1s', fallLeanDeg(0.1), 20, 1e-6);
near('fall lean 0.6s', fallLeanDeg(0.6), 10, 1e-6);
near('arms down 0.43s', fallArmsUp(0.43), 0, 1e-6);
near('arms up 0.63s', fallArmsUp(0.63), 1, 1e-6);
if (fail) { console.error(`${fail} check(s) failed`); process.exit(1); }
console.log('all death-curve checks passed');
