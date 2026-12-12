import type {
  ArenaData,
  BoomerangSnapshot,
  FrameSnapshot,
  PlayerSnapshot,
  PowerupBookSnapshot,
  ReplayData,
  SimEvent,
} from './types';

function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function createDemoArena(): ArenaData {
  return {
    id: 'demo_bamboo_courtyard',
    name: 'Bamboo Courtyard (Built-in Demo)',
    source_scene: 'demo_synthetic_courtyard',
    bounds: { min_x: -13, max_x: 13, min_y: -8.5, max_y: 8.5 },
    solid_walls: [
      { type: 'obb', cx: -5.5, cy: 3.4, half_w: 1.9, half_h: 0.65, angle_rad: 0.12, tag: 'wood_wall' },
      { type: 'obb', cx: 5.5, cy: -3.4, half_w: 1.9, half_h: 0.65, angle_rad: 0.12, tag: 'wood_wall' },
      { type: 'circle', cx: -5.4, cy: -3.4, radius: 1.15, tag: 'stone_pillar' },
      { type: 'circle', cx: 5.4, cy: 3.4, radius: 1.15, tag: 'stone_pillar' },
      {
        type: 'polygon',
        tag: 'stone_shrine',
        vertices: [
          { x: 0, y: 1.3 },
          { x: 1.2, y: 0.45 },
          { x: 0.75, y: -1.0 },
          { x: -0.75, y: -1.0 },
          { x: -1.2, y: 0.45 },
        ],
      },
    ],
    breakable_props: [
      {
        id: 'crate_nw',
        kind: 'wood_crate',
        shape: { type: 'obb', cx: -2.4, cy: 4.9, half_w: 0.6, half_h: 0.6, angle_rad: 0.2 },
        blocks_movement: true,
        blocks_boomerang: true,
        breaks_on: ['slash', 'boomerang', 'dash', 'explosion'],
      },
      {
        id: 'crate_se',
        kind: 'wood_crate',
        shape: { type: 'obb', cx: 2.4, cy: -4.9, half_w: 0.6, half_h: 0.6, angle_rad: -0.2 },
        blocks_movement: true,
        blocks_boomerang: true,
        breaks_on: ['slash', 'boomerang', 'dash', 'explosion'],
      },
      {
        id: 'bush_w',
        kind: 'bamboo_bush',
        shape: { type: 'circle', cx: -8.8, cy: 0.0, radius: 0.85 },
        blocks_movement: false,
        blocks_boomerang: false,
        breaks_on: ['slash', 'boomerang', 'explosion'],
      },
      {
        id: 'bush_e',
        kind: 'bamboo_bush',
        shape: { type: 'circle', cx: 8.8, cy: 0.0, radius: 0.85 },
        blocks_movement: false,
        blocks_boomerang: false,
        breaks_on: ['slash', 'boomerang', 'explosion'],
      },
    ],
    lethal_hazards: [
      {
        kind: 'water',
        shape: { type: 'obb', cx: -11.4, cy: -6.4, half_w: 1.5, half_h: 1.9, angle_rad: 0 },
        kills_player: true,
        blocks_boomerang: false,
      },
      {
        kind: 'water',
        shape: { type: 'obb', cx: 11.4, cy: 6.4, half_w: 1.5, half_h: 1.9, angle_rad: 0 },
        kills_player: true,
        blocks_boomerang: false,
      },
    ],
    player_spawns: [
      { x: -9.5, y: 5.2 },
      { x: 0.0, y: 6.2 },
      { x: 9.2, y: 2.4 },
      { x: 9.5, y: -5.2 },
      { x: 0.0, y: -6.2 },
      { x: -9.2, y: -2.4 },
    ],
    powerup_spawns: [
      { x: -2.6, y: 0.0 },
      { x: 2.6, y: 0.0 },
      { x: 0.0, y: 3.4 },
      { x: 0.0, y: -3.4 },
    ],
  };
}

interface SimPlayer extends PlayerSnapshot {
  dashTimer: number;
  dashCooldown: number;
  slashCooldown: number;
  chargeTicks: number;
  orbitAngle: number;
  orbitRadius: number;
  orbitSpeed: number;
  targetOffset: number;
}

interface SimBoomerang extends BoomerangSnapshot {
  age: number;
  maxAge: number;
}

export function generateDemoReplay(seed = 2026): ReplayData {
  const rng = createRng(seed);
  const arena = createDemoArena();
  const hz = 60;
  const dt = 1 / hz;
  const totalTicks = 660; // 11 seconds of high-action 6-player combat

  const players: SimPlayer[] = arena.player_spawns.map((sp, id) => ({
    id,
    x: sp.x,
    y: sp.y,
    vx: 0,
    vy: 0,
    facing: Math.atan2(-sp.y, -sp.x),
    alive: true,
    dashing: false,
    slashing: false,
    slash_timer: 0,
    charging: false,
    charge_level: 0,
    boomerangs_held: 1,
    shield: id === 1, // Coffee starts near a shield narrative
    powerups: id === 1 ? ['shield'] : [],
    kills: 0,
    dashTimer: 0,
    dashCooldown: 0.4 + id * 0.25,
    slashCooldown: 0.6 + id * 0.15,
    chargeTicks: 0,
    orbitAngle: Math.atan2(sp.y, sp.x),
    orbitRadius: 4.5 + (id % 3) * 1.4,
    orbitSpeed: (id % 2 === 0 ? 1 : -1) * (0.55 + rng() * 0.35),
    targetOffset: rng() * Math.PI * 2,
  }));

  let nextRangId = 1;
  let nextBookId = 1;
  const boomerangs: SimBoomerang[] = [];
  const books: PowerupBookSnapshot[] = [
    { id: nextBookId++, x: -2.6, y: 0.0, kind: 'explosive' },
    { id: nextBookId++, x: 2.6, y: 0.0, kind: 'caffeinated' },
    { id: nextBookId++, x: 0.0, y: 3.4, kind: 'extra_boomerang' },
    { id: nextBookId++, x: 0.0, y: -3.4, kind: 'dash_through_walls' },
  ];
  const brokenProps = new Set<string>();
  const frames: FrameSnapshot[] = [];

  let winnerId: number | null = null;
  let endTick = totalTicks;

  for (let tick = 0; tick < totalTicks; tick++) {
    const events: SimEvent[] = [];
    const aliveList = players.filter((p) => p.alive);
    const zoneRadius = tick < 360 ? 18.0 : Math.max(3.2, 16.0 - ((tick - 360) / hz) * 2.25);

    // Move & act each alive player
    for (const p of aliveList) {
      // Find nearest enemy
      let nearest: SimPlayer | null = null;
      let nearestDist = Infinity;
      for (const other of aliveList) {
        if (other.id === p.id) continue;
        const d = Math.hypot(other.x - p.x, other.y - p.y);
        if (d < nearestDist) {
          nearestDist = d;
          nearest = other;
        }
      }

      // Smooth steering around arena & staying inside sudden-death zone
      p.orbitAngle += p.orbitSpeed * dt;
      const desiredR = Math.min(p.orbitRadius, Math.max(1.8, zoneRadius - 2.1));
      let tx = Math.cos(p.orbitAngle) * desiredR * 1.35 + Math.sin(tick * 0.03 + p.targetOffset) * 1.4;
      let ty = Math.sin(p.orbitAngle) * desiredR * 0.85 + Math.cos(tick * 0.025 + p.targetOffset) * 1.1;

      // Steer toward nearby powerup book if close
      for (const bk of books) {
        const bd = Math.hypot(bk.x - p.x, bk.y - p.y);
        if (bd < 3.6 && p.powerups.length < 3) {
          tx = bk.x;
          ty = bk.y;
          break;
        }
      }

      // Keep away from center shrine
      const distCenter = Math.hypot(p.x, p.y);
      if (distCenter < 2.2) {
        tx += (p.x / (distCenter + 0.01)) * 4;
        ty += (p.y / (distCenter + 0.01)) * 4;
      }

      const toX = tx - p.x;
      const toY = ty - p.y;
      const toLen = Math.hypot(toX, toY) + 1e-6;
      const spdMult = p.powerups.includes('caffeinated') ? 1.32 : 1.0;

      if (p.dashTimer > 0) {
        p.dashTimer -= dt;
        p.dashing = p.dashTimer > 0;
      } else {
        p.dashing = false;
        const baseSpd = (p.charging ? 3.2 : 5.8) * spdMult;
        const dvx = (toX / toLen) * baseSpd;
        const dvy = (toY / toLen) * baseSpd;
        p.vx += (dvx - p.vx) * Math.min(1, dt * 10);
        p.vy += (dvy - p.vy) * Math.min(1, dt * 10);
      }

      p.dashCooldown = Math.max(0, p.dashCooldown - dt);
      p.slashCooldown = Math.max(0, p.slashCooldown - dt);

      // Aim toward nearest enemy when fighting
      if (nearest) {
        p.facing = Math.atan2(nearest.y - p.y, nearest.x - p.x);
      } else if (Math.hypot(p.vx, p.vy) > 0.2) {
        p.facing = Math.atan2(p.vy, p.vx);
      }

      // Periodic dash
      if (p.dashCooldown <= 0 && !p.dashing && rng() < 0.03) {
        p.dashing = true;
        p.dashTimer = 0.2;
        p.dashCooldown = p.powerups.includes('caffeinated') ? 1.1 : 1.7;
        const dashAngle = p.facing + (rng() - 0.5) * 0.9;
        p.vx = Math.cos(dashAngle) * 16.5;
        p.vy = Math.sin(dashAngle) * 16.5;
        events.push({ type: 'dash', tick, killer_id: p.id, victim_id: null, cause: null, x: p.x, y: p.y });
      }

      // Melee slash when enemy or incoming enemy boomerang is close
      const incomingRang = boomerangs.find(
        (b) => b.owner_id !== p.id && Math.hypot(b.x - p.x, b.y - p.y) < 1.9 && Math.hypot(b.vx, b.vy) > 3,
      );
      if (p.slashCooldown <= 0 && ((nearest && nearestDist < 2.15) || incomingRang)) {
        p.slashing = true;
        p.slash_timer = 0.18;
        p.slashCooldown = p.powerups.includes('caffeinated') ? 0.65 : 0.95;
        if (incomingRang) {
          p.facing = Math.atan2(incomingRang.y - p.y, incomingRang.x - p.x);
          // Mid-air parry!
          incomingRang.vx = -incomingRang.vx * 1.25;
          incomingRang.vy = -incomingRang.vy * 1.25;
          incomingRang.owner_id = p.id;
          incomingRang.returning = false;
          events.push({
            type: 'parry',
            tick,
            killer_id: p.id,
            victim_id: null,
            cause: 'slash',
            x: incomingRang.x,
            y: incomingRang.y,
          });
        }
        events.push({ type: 'slash', tick, killer_id: p.id, victim_id: null, cause: null, x: p.x, y: p.y });
      } else if (p.slash_timer > 0) {
        p.slash_timer = Math.max(0, p.slash_timer - dt);
        p.slashing = p.slash_timer > 0;
      } else {
        p.slashing = false;
      }

      // Charge & throw boomerang
      if (p.boomerangs_held > 0 && nearest && !p.dashing) {
        if (!p.charging && rng() < 0.032) {
          p.charging = true;
          p.chargeTicks = 0;
        }
        if (p.charging) {
          p.chargeTicks++;
          p.charge_level = Math.min(1, p.chargeTicks / 28);
          if (p.chargeTicks >= 16 + Math.floor(rng() * 14)) {
            p.charging = false;
            p.boomerangs_held--;
            const speed = 12 + p.charge_level * 10;
            const aim = p.facing + (rng() - 0.5) * 0.14;
            const explosive = p.powerups.includes('explosive');
            boomerangs.push({
              id: nextRangId++,
              owner_id: p.id,
              x: p.x + Math.cos(aim) * 0.75,
              y: p.y + Math.sin(aim) * 0.75,
              vx: Math.cos(aim) * speed,
              vy: Math.sin(aim) * speed,
              spin_angle: 0,
              state: 'flying',
              explosive,
              returning: false,
              age: 0,
              maxAge: 2.4,
            });
            p.charge_level = 0;
            events.push({ type: 'throw', tick, killer_id: p.id, victim_id: null, cause: null, x: p.x, y: p.y });
          }
        }
      } else {
        p.charging = false;
        p.charge_level = 0;
      }

      // Integrate position & clamp inside safe arena bounds (avoiding water/walls smoothly)
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.x = Math.max(arena.bounds.min_x + 1.0, Math.min(arena.bounds.max_x - 1.0, p.x));
      p.y = Math.max(arena.bounds.min_y + 1.0, Math.min(arena.bounds.max_y - 1.0, p.y));

      // Push out of center shrine & circular pillars
      for (const pillar of [
        { cx: 0, cy: 0, r: 1.75 },
        { cx: -5.4, cy: -3.4, r: 1.72 },
        { cx: 5.4, cy: 3.4, r: 1.72 },
      ]) {
        const dx = p.x - pillar.cx;
        const dy = p.y - pillar.cy;
        const d = Math.hypot(dx, dy);
        if (d < pillar.r && d > 1e-4) {
          p.x = pillar.cx + (dx / d) * pillar.r;
          p.y = pillar.cy + (dy / d) * pillar.r;
        }
      }

      // Powerup pickup
      for (let bi = books.length - 1; bi >= 0; bi--) {
        const bk = books[bi];
        if (Math.hypot(bk.x - p.x, bk.y - p.y) < 1.15 && p.powerups.length < 3) {
          if (!p.powerups.includes(bk.kind)) {
            p.powerups.push(bk.kind);
            if (bk.kind === 'shield') p.shield = true;
            if (bk.kind === 'extra_boomerang') p.boomerangs_held = Math.min(2, p.boomerangs_held + 1);
          }
          events.push({
            type: 'powerup_pickup',
            tick,
            killer_id: p.id,
            victim_id: null,
            cause: bk.kind,
            x: bk.x,
            y: bk.y,
          });
          books.splice(bi, 1);
        }
      }

      // Slash hits enemy or breakable props
      if (p.slashing && p.slash_timer > 0.11) {
        for (const prop of arena.breakable_props) {
          if (brokenProps.has(prop.id)) continue;
          const pcx = prop.shape.type === 'polygon' ? 0 : prop.shape.cx;
          const pcy = prop.shape.type === 'polygon' ? 0 : prop.shape.cy;
          if (Math.hypot(pcx - p.x, pcy - p.y) < 2.2) {
            brokenProps.add(prop.id);
            events.push({ type: 'prop_break', tick, killer_id: p.id, victim_id: null, cause: 'slash', x: pcx, y: pcy });
          }
        }
        for (const victim of aliveList) {
          if (victim.id === p.id || !victim.alive || victim.dashing) continue;
          if (Math.hypot(victim.x - p.x, victim.y - p.y) < 1.65) {
            if (victim.shield) {
              victim.shield = false;
              victim.powerups = victim.powerups.filter((k) => k !== 'shield');
              events.push({
                type: 'shield_break',
                tick,
                killer_id: p.id,
                victim_id: victim.id,
                cause: 'slash',
                x: victim.x,
                y: victim.y,
              });
            } else {
              victim.alive = false;
              p.kills++;
              events.push({
                type: 'kill',
                tick,
                killer_id: p.id,
                victim_id: victim.id,
                cause: 'slash',
                x: victim.x,
                y: victim.y,
              });
            }
          }
        }
      }
    }

    // Update boomerangs
    for (let i = boomerangs.length - 1; i >= 0; i--) {
      const b = boomerangs[i];
      b.age += dt;
      b.spin_angle += 24 * dt;

      const owner = players[b.owner_id];
      if (!b.returning && b.age > 0.65 && owner && owner.alive) {
        b.returning = true;
        b.state = 'returning';
        events.push({ type: 'recall', tick, killer_id: owner.id, victim_id: null, cause: null, x: b.x, y: b.y });
      }

      if (b.returning && owner && owner.alive) {
        const dx = owner.x - b.x;
        const dy = owner.y - b.y;
        const d = Math.hypot(dx, dy) + 1e-6;
        b.vx += ((dx / d) * 18 - b.vx) * Math.min(1, dt * 6);
        b.vy += ((dy / d) * 18 - b.vy) * Math.min(1, dt * 6);
        if (d < 0.95) {
          owner.boomerangs_held = Math.min(owner.powerups.includes('extra_boomerang') ? 2 : 1, owner.boomerangs_held + 1);
          boomerangs.splice(i, 1);
          continue;
        }
      } else {
        // Gentle curved flight + drag
        const perpX = -b.vy * 0.35;
        const perpY = b.vx * 0.35;
        b.vx += perpX * dt;
        b.vy += perpY * dt;
        b.vx *= 0.992;
        b.vy *= 0.992;
      }

      b.x += b.vx * dt;
      b.y += b.vy * dt;

      // Wall bounce on arena borders
      let bounced = false;
      if (b.x < arena.bounds.min_x + 0.4 || b.x > arena.bounds.max_x - 0.4) {
        b.vx = -b.vx * 0.92;
        b.x = Math.max(arena.bounds.min_x + 0.4, Math.min(arena.bounds.max_x - 0.4, b.x));
        bounced = true;
      }
      if (b.y < arena.bounds.min_y + 0.4 || b.y > arena.bounds.max_y - 0.4) {
        b.vy = -b.vy * 0.92;
        b.y = Math.max(arena.bounds.min_y + 0.4, Math.min(arena.bounds.max_y - 0.4, b.y));
        bounced = true;
      }

      // Breakable props hit by boomerang
      for (const prop of arena.breakable_props) {
        if (brokenProps.has(prop.id)) continue;
        const pcx = prop.shape.type === 'polygon' ? 0 : prop.shape.cx;
        const pcy = prop.shape.type === 'polygon' ? 0 : prop.shape.cy;
        if (Math.hypot(pcx - b.x, pcy - b.y) < 1.05) {
          brokenProps.add(prop.id);
          events.push({ type: 'prop_break', tick, killer_id: b.owner_id, victim_id: null, cause: 'boomerang', x: pcx, y: pcy });
        }
      }

      // Explosive detonation on bounce or proximity
      let detonated = false;
      if (b.explosive && (bounced || b.age > 1.15)) {
        detonated = true;
        events.push({ type: 'explosion', tick, killer_id: b.owner_id, victim_id: null, cause: 'explosive', x: b.x, y: b.y });
        for (const victim of players) {
          if (!victim.alive || victim.id === b.owner_id) continue;
          if (Math.hypot(victim.x - b.x, victim.y - b.y) < 3.1) {
            if (victim.shield) {
              victim.shield = false;
              victim.powerups = victim.powerups.filter((k) => k !== 'shield');
              events.push({ type: 'shield_break', tick, killer_id: b.owner_id, victim_id: victim.id, cause: 'explosion', x: victim.x, y: victim.y });
            } else {
              victim.alive = false;
              if (owner) owner.kills++;
              events.push({ type: 'kill', tick, killer_id: b.owner_id, victim_id: victim.id, cause: 'explosion', x: victim.x, y: victim.y });
            }
          }
        }
      }

      if (detonated || b.age > b.maxAge) {
        if (owner && owner.alive) {
          owner.boomerangs_held = Math.min(owner.powerups.includes('extra_boomerang') ? 2 : 1, owner.boomerangs_held + 1);
        }
        boomerangs.splice(i, 1);
        continue;
      }

      // Direct boomerang hit check
      for (const victim of players) {
        if (!victim.alive || victim.id === b.owner_id || victim.dashing) continue;
        if (Math.hypot(victim.x - b.x, victim.y - b.y) < 0.85) {
          if (victim.shield) {
            victim.shield = false;
            victim.powerups = victim.powerups.filter((k) => k !== 'shield');
            b.vx = -b.vx * 0.8;
            b.vy = -b.vy * 0.8;
            events.push({
              type: 'shield_break',
              tick,
              killer_id: b.owner_id,
              victim_id: victim.id,
              cause: 'boomerang',
              x: victim.x,
              y: victim.y,
            });
          } else {
            victim.alive = false;
            if (owner) owner.kills++;
            events.push({
              type: 'kill',
              tick,
              killer_id: b.owner_id,
              victim_id: victim.id,
              cause: 'boomerang',
              x: victim.x,
              y: victim.y,
            });
          }
        }
      }
    }

    // Sudden death zone elimination
    for (const p of players) {
      if (p.alive && Math.hypot(p.x, p.y) > zoneRadius) {
        p.alive = false;
        events.push({
          type: 'kill',
          tick,
          killer_id: null,
          victim_id: p.id,
          cause: 'sudden_death',
          x: p.x,
          y: p.y,
        });
      }
    }

    frames.push({
      tick,
      zone_radius: Number(zoneRadius.toFixed(3)),
      players: players.map((p) => ({
        id: p.id,
        x: Number(p.x.toFixed(3)),
        y: Number(p.y.toFixed(3)),
        vx: Number(p.vx.toFixed(3)),
        vy: Number(p.vy.toFixed(3)),
        facing: Number(p.facing.toFixed(3)),
        alive: p.alive,
        dashing: p.dashing,
        slashing: p.slashing,
        slash_timer: Number(p.slash_timer.toFixed(3)),
        charging: p.charging,
        charge_level: Number(p.charge_level.toFixed(3)),
        boomerangs_held: p.boomerangs_held,
        shield: p.shield,
        powerups: [...p.powerups],
        kills: p.kills,
      })),
      boomerangs: boomerangs.map((b) => ({
        id: b.id,
        owner_id: b.owner_id,
        x: Number(b.x.toFixed(3)),
        y: Number(b.y.toFixed(3)),
        vx: Number(b.vx.toFixed(3)),
        vy: Number(b.vy.toFixed(3)),
        spin_angle: Number(b.spin_angle.toFixed(3)),
        state: b.state,
        explosive: b.explosive,
        returning: b.returning,
      })),
      powerups: books.map((bk) => ({ ...bk })),
      broken_prop_ids: [...brokenProps],
      events,
    });

    const stillAlive = players.filter((p) => p.alive);
    if (stillAlive.length <= 1 && endTick === totalTicks) {
      winnerId = stillAlive.length === 1 ? stillAlive[0].id : null;
      endTick = Math.min(totalTicks, tick + 60); // 1 second victory hold
    }
    if (tick >= endTick - 1) break;
  }

  return {
    schema_version: 1,
    hz,
    seed,
    arena_id: arena.id,
    arena,
    frames,
    winner_id: winnerId,
    duration_ticks: frames.length,
  };
}
