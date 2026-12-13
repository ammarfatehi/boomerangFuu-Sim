// Sanity check that combat.ts curves hit the key values in captures/anim_audit/combat.md.
// Run: npx tsx src/anim/combat.check.ts
import { aimPose, meleePose, stunPose, disarmPose, telekinesisPose } from './combat';
const D=180/Math.PI, M=0.64; let bad=0;
const eq=(n:string,a:number,b:number,tol=0.6)=>{const ok=Math.abs(a-b)<=tol; if(!ok)bad++; console.log(ok?'ok ':'BAD',n,a.toFixed(3),b);};
eq('aim yaw@0.067',aimPose(0.067).ry*D,-90); eq('aim back lean',aimPose(0.2).rz*D,15);
eq('aim yaw@0.03 partial',aimPose(0.0335).ry*D,-45,1); eq('aim bob peak',aimPose(0.067+0.2415-0.067).dy/M,0.19,0.005);
eq('aim bob loop',aimPose(0.483).dy/M,0.16,0.005);
eq('melee yaw@.05',meleePose(0.05).ry*D,40); eq('melee yaw@.2',meleePose(0.2).ry*D,50); eq('melee lean@.15',meleePose(0.15).rz*D,-30);
eq('melee @.45',meleePose(0.45).ry*D,0);
eq('stun hop@.05',stunPose(0.05).dy/M,0.97,0.01); eq('stun land@.2',stunPose(0.2).dy/M,0.02,0.01);
eq('stun tilt@.2 (2.2x clip, claude_real2 clashes)',stunPose(0.2).rz*D,-30.8); eq('stun upright@.4',stunPose(0.4).rz*D,0); eq('stun rec@.75',stunPose(0.75).rz*D,0);
eq('disarm hop@.15',disarmPose(0.15).dy/M,0.82,0.01); eq('disarm yaw',disarmPose(0.2).ry*D,92);
eq('tk yaw',telekinesisPose(0).ry*D,-60); eq('tk squat',telekinesisPose(0).dy/M,-0.04,0.001);
if (bad) throw new Error(`${bad} combat curve checks failed`);
