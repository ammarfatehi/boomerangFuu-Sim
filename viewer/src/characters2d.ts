import { getCharacterDef, getHatDef } from './characterCatalog';

/**
 * Draws a crisp, unmistakable top-down/icon 2D replica of any of the 24 Boomerang Fu characters
 * centered at (0, 0) with radius `r`. Caller manages translate/rotate/scale around (0, 0).
 */
export function drawReplicaCharacter2D(
  ctx: CanvasRenderingContext2D,
  idOrIndex: string | number,
  radius: number,
  hatId?: string | null,
): void {
  const def = getCharacterDef(idOrIndex);
  const r = Math.max(4, radius);

  ctx.save();

  // Base circular plush body fill
  ctx.fillStyle = def.body;
  ctx.beginPath();
  ctx.arc(0, 0, r, 0, Math.PI * 2);
  ctx.fill();

  // Dedicated inner food-replica artwork per character
  switch (def.id) {
    case 'avocado': {
      ctx.fillStyle = '#c2ec66';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.74, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#7c4a21';
      ctx.beginPath();
      ctx.arc(0, r * 0.1, r * 0.34, 0, Math.PI * 2);
      ctx.fill();
      break;
    }
    case 'coffee': {
      // Ceramic handle nub on back (-X)
      ctx.strokeStyle = '#d8d7d1';
      ctx.lineWidth = Math.max(2, r * 0.2);
      ctx.beginPath();
      ctx.arc(-r * 0.9, 0, r * 0.3, Math.PI * 0.5, Math.PI * 1.5);
      ctx.stroke();
      // Espresso top & crema ring
      ctx.fillStyle = '#3b200f';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.74, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#9a6438';
      ctx.lineWidth = Math.max(1.2, r * 0.1);
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.56, 0, Math.PI * 2);
      ctx.stroke();
      break;
    }
    case 'bacon': {
      ctx.fillStyle = '#f6c9b8';
      ctx.fillRect(-r * 0.72, -r * 0.38, r * 1.44, r * 0.2);
      ctx.fillRect(-r * 0.72, r * 0.18, r * 1.44, r * 0.2);
      break;
    }
    case 'donut': {
      // Dough underside rim + pink frosting + real center hole + sprinkles
      ctx.strokeStyle = '#e4aa60';
      ctx.lineWidth = Math.max(1.5, r * 0.18);
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.88, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = '#e4aa60';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.28, 0, Math.PI * 2);
      ctx.fill();
      const sp: Array<[number, number, string]> = [
        [-0.52, -0.38, '#fef08a'],
        [0.34, -0.45, '#38bdf8'],
        [0.32, 0.38, '#4ade80'],
        [-0.44, 0.42, '#ffffff'],
      ];
      for (const [sx, sy, col] of sp) {
        ctx.fillStyle = col;
        ctx.fillRect(r * sx, r * sy, r * 0.22, r * 0.1);
      }
      break;
    }
    case 'sushi': {
      // Coral salmon bar with marbling + dark nori belt
      ctx.fillStyle = '#ff7a45';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.72, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#ffd1ba';
      ctx.lineWidth = Math.max(1.2, r * 0.1);
      ctx.beginPath();
      ctx.moveTo(-r * 0.45, -r * 0.4);
      ctx.lineTo(r * 0.45, -r * 0.1);
      ctx.moveTo(-r * 0.45, r * 0.1);
      ctx.lineTo(r * 0.45, r * 0.4);
      ctx.stroke();
      ctx.fillStyle = '#26332e';
      ctx.fillRect(-r * 0.22, -r * 0.96, r * 0.44, r * 1.92);
      break;
    }
    case 'eggplant': {
      ctx.fillStyle = 'rgba(255,255,255,0.22)';
      ctx.beginPath();
      ctx.ellipse(-r * 0.28, -r * 0.26, r * 0.22, r * 0.36, -0.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#4ade80';
      ctx.beginPath();
      ctx.arc(0, -r * 0.68, r * 0.28, 0, Math.PI * 2);
      ctx.fill();
      break;
    }
    case 'banana': {
      // Three yellow peel petals framing creamy pale inner fruit
      ctx.fillStyle = '#fef3b3';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.62, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#5c3d1e';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.16, 0, Math.PI * 2);
      ctx.fill();
      break;
    }
    case 'milk': {
      // Sky-blue roof stripe & crimped center ridge
      ctx.fillStyle = '#5babfa';
      ctx.fillRect(-r * 0.85, -r * 0.42, r * 1.7, r * 0.84);
      ctx.fillStyle = '#f8fafc';
      ctx.fillRect(-r * 0.12, -r * 0.88, r * 0.24, r * 1.76);
      break;
    }
    case 'watermelon': {
      // Green rind ring + mint inner rim + black teardrop seeds
      ctx.strokeStyle = '#2f8f46';
      ctx.lineWidth = Math.max(2, r * 0.24);
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.88, 0, Math.PI * 2);
      ctx.stroke();
      ctx.strokeStyle = '#d9f99d';
      ctx.lineWidth = Math.max(1, r * 0.1);
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.72, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = '#1e1b18';
      for (const [sx, sy] of [
        [-0.3, -0.25],
        [0.3, -0.25],
        [0, 0.3],
        [-0.28, 0.25],
        [0.28, 0.25],
      ]) {
        ctx.beginPath();
        ctx.arc(r * sx, r * sy, r * 0.08, 0, Math.PI * 2);
        ctx.fill();
      }
      break;
    }
    case 'ice_cream': {
      // Frosted mint popsicle stripes + pink swirl band
      ctx.fillStyle = '#a7f3d0';
      ctx.fillRect(-r * 0.4, -r * 0.75, r * 0.22, r * 1.5);
      ctx.fillRect(r * 0.18, -r * 0.75, r * 0.22, r * 1.5);
      ctx.fillStyle = '#f472b6';
      ctx.fillRect(-r * 0.8, r * 0.25, r * 1.6, r * 0.22);
      break;
    }
    case 'bread': {
      // Rich toasted crust border around warm cream crumb
      ctx.strokeStyle = '#ab8c4a';
      ctx.lineWidth = Math.max(2.2, r * 0.26);
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.86, 0, Math.PI * 2);
      ctx.stroke();
      break;
    }
    case 'carrot': {
      // Green fern rosette in center of top-down carrot
      ctx.fillStyle = '#4ade80';
      for (let i = 0; i < 4; i++) {
        const a = (i / 4) * Math.PI * 2 + 0.4;
        ctx.beginPath();
        ctx.ellipse(
          Math.cos(a) * r * 0.24,
          Math.sin(a) * r * 0.24,
          r * 0.28,
          r * 0.14,
          a,
          0,
          Math.PI * 2,
        );
        ctx.fill();
      }
      break;
    }
    case 'burger': {
      // Green lettuce peek + pale sesame seeds on brioche bun
      ctx.strokeStyle = '#4ade80';
      ctx.lineWidth = Math.max(1.5, r * 0.16);
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.92, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = '#fef9c3';
      for (let i = 0; i < 6; i++) {
        const a = (i / 6) * Math.PI * 2;
        ctx.beginPath();
        ctx.ellipse(
          Math.cos(a) * r * 0.46,
          Math.sin(a) * r * 0.46,
          r * 0.11,
          r * 0.055,
          a,
          0,
          Math.PI * 2,
        );
        ctx.fill();
      }
      break;
    }
    case 'hot_sauce': {
      // Yellow spice label ring + dark bottle cap center
      ctx.strokeStyle = '#fef08a';
      ctx.lineWidth = Math.max(2, r * 0.22);
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.68, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = '#1f2937';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.34, 0, Math.PI * 2);
      ctx.fill();
      break;
    }
    case 'boba_tea': {
      // Dark tapioca pearls + pink boba straw circle
      ctx.fillStyle = '#3b1f14';
      for (let i = 0; i < 5; i++) {
        const a = (i / 5) * Math.PI * 2;
        ctx.beginPath();
        ctx.arc(Math.cos(a) * r * 0.54, Math.sin(a) * r * 0.54, r * 0.14, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = '#ff79b0';
      ctx.beginPath();
      ctx.arc(r * 0.12, -r * 0.12, r * 0.22, 0, Math.PI * 2);
      ctx.fill();
      break;
    }
    case 'fries': {
      // Red fry carton lower band + golden fry sticks poking up
      ctx.fillStyle = '#dc2626';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.92, 0, Math.PI);
      ctx.fill();
      ctx.fillStyle = '#fef08a';
      for (let i = -2; i <= 2; i++) {
        ctx.fillRect(i * r * 0.28 - r * 0.09, -r * 0.78, r * 0.18, r * 0.85);
      }
      break;
    }
    case 'pineapple': {
      // Cross-hatch amber grid + green spiky crown center
      ctx.strokeStyle = '#b45309';
      ctx.lineWidth = Math.max(1, r * 0.08);
      ctx.beginPath();
      ctx.moveTo(-r * 0.6, -r * 0.6);
      ctx.lineTo(r * 0.6, r * 0.6);
      ctx.moveTo(r * 0.6, -r * 0.6);
      ctx.lineTo(-r * 0.6, r * 0.6);
      ctx.stroke();
      ctx.fillStyle = '#22c55e';
      for (let i = 0; i < 5; i++) {
        const a = (i / 5) * Math.PI * 2;
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(Math.cos(a) * r * 0.55, Math.sin(a) * r * 0.55);
        ctx.lineTo(Math.cos(a + 0.45) * r * 0.28, Math.sin(a + 0.45) * r * 0.28);
        ctx.closePath();
        ctx.fill();
      }
      break;
    }
    case 'ramen': {
      // Red bowl rim + golden noodle circle + pink narutomaki + chopsticks
      ctx.strokeStyle = '#dc2626';
      ctx.lineWidth = Math.max(1.5, r * 0.14);
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.86, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = '#fbbf24';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.72, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(r * 0.25, -r * 0.22, r * 0.24, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#f472b6';
      ctx.lineWidth = Math.max(1.2, r * 0.09);
      ctx.beginPath();
      ctx.arc(r * 0.25, -r * 0.22, r * 0.12, 0, Math.PI * 1.8);
      ctx.stroke();
      break;
    }
    case 'chocolate': {
      // Milk-chocolate upper squares + mint wrapper lower half
      ctx.fillStyle = '#6b3a24';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.92, Math.PI, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#3f1f12';
      ctx.lineWidth = Math.max(1, r * 0.08);
      ctx.strokeRect(-r * 0.45, -r * 0.62, r * 0.42, r * 0.42);
      ctx.strokeRect(r * 0.03, -r * 0.62, r * 0.42, r * 0.42);
      break;
    }
    case 'jello': {
      // Glossy highlight ring + swirled white whipped cream top
      ctx.strokeStyle = 'rgba(255,255,255,0.4)';
      ctx.lineWidth = Math.max(1.5, r * 0.12);
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.72, -2.4, -0.7);
      ctx.stroke();
      ctx.fillStyle = '#fff7ed';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.34, 0, Math.PI * 2);
      ctx.fill();
      break;
    }
    case 'grapes': {
      // Cluster of glossy lime-green grape circles
      ctx.fillStyle = '#7ccf45';
      for (let i = 0; i < 6; i++) {
        const a = (i / 6) * Math.PI * 2;
        ctx.beginPath();
        ctx.arc(Math.cos(a) * r * 0.45, Math.sin(a) * r * 0.45, r * 0.34, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = '#a3e635';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.32, 0, Math.PI * 2);
      ctx.fill();
      break;
    }
    case 'salt_and_pepper': {
      // Split Yin-Yang twin shakers (white Salt left, charcoal Pepper right)
      ctx.fillStyle = '#f8fafc';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.9, Math.PI * 0.5, Math.PI * 1.5);
      ctx.fill();
      ctx.fillStyle = '#334155';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.9, -Math.PI * 0.5, Math.PI * 0.5);
      ctx.fill();
      // Twin metallic silver caps
      ctx.fillStyle = '#cbd5e1';
      ctx.beginPath();
      ctx.arc(-r * 0.38, 0, r * 0.22, 0, Math.PI * 2);
      ctx.arc(r * 0.38, 0, r * 0.22, 0, Math.PI * 2);
      ctx.fill();
      break;
    }
    case 'fish': {
      // Pale belly highlight + dorsal fin stripe
      ctx.fillStyle = '#e0f2fe';
      ctx.beginPath();
      ctx.arc(r * 0.14, 0, r * 0.55, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#0284c7';
      ctx.fillRect(-r * 0.85, -r * 0.14, r * 0.72, r * 0.28);
      break;
    }
    case 'coconut': {
      // Three dark coconut dimple pores + fibrous white crack
      ctx.fillStyle = '#3b1d0e';
      for (const [dx, dy] of [
        [-0.25, -0.22],
        [-0.25, 0.22],
        [-0.5, 0],
      ]) {
        ctx.beginPath();
        ctx.arc(r * dx, r * dy, r * 0.14, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.strokeStyle = '#f8fafc';
      ctx.lineWidth = Math.max(1.2, r * 0.1);
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.8, -0.6, 0.6);
      ctx.stroke();
      break;
    }
    default:
      break;
  }

  // Crisp pastel outline ring
  ctx.lineWidth = Math.max(1.8, r * 0.12);
  ctx.strokeStyle = def.outline;
  ctx.beginPath();
  ctx.arc(0, 0, r, 0, Math.PI * 2);
  ctx.stroke();

  // Optional hat badge rendered cleanly on crown edge
  if (hatId && hatId.toLowerCase() !== 'none') {
    const hat = getHatDef(hatId);
    if (hat) {
      ctx.fillStyle = hat.color;
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = Math.max(1.2, r * 0.08);
      ctx.beginPath();
      ctx.arc(0, -r * 0.72, r * 0.34, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  ctx.restore();
}
