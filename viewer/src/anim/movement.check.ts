// Sanity check: movement curves hit the spec's key values (captures/anim_audit/movement.md).
// Run: node --experimental-strip-types src/anim/movement.check.ts
import { appearLift, appearPitch, appearSquash, dashLift, dashPitch, dashSquash, heroLift, walkSquash } from './movement.ts';

const near = (name: string, got: number, want: number, tol = 0.01) => {
  if (Math.abs(got - want) > tol) throw new Error(`${name}: got ${got}, want ${want}`);
  console.log(`ok  ${name} = ${got.toFixed(3)}`);
};
near('dash peak @0.117s', dashLift(7 / 60), 1.384);
near('dash pitch take-off', dashPitch(0), 36.8);
near('dash pitch back @0.217s', dashPitch(13 / 60), -10.4);
near('dash apex squash', dashSquash(7 / 60), 0.946);
near('DashEnd landing squash @0.3s', dashSquash(18 / 60), 0.865);
near('DashEnd lurch @0.333s', dashPitch(20 / 60), 15.0);
near('walk squash min @0.45s', walkSquash(0.45 / 0.65), 0.903);
near('appear start below floor', appearLift(0), -3.086);
near('appear peak @0.25s', appearLift(0.25), 3.809);
near('appear flips @0.4s', appearPitch(0.4), 724, 0.5);
near('appear landing squash @0.55s', appearSquash(0.55), 0.871);
near('hero squat @0.1s', heroLift(0.1), -0.087);
near('hero pop @0.25s', heroLift(0.25), 0.093);
