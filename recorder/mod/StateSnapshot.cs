using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using HarmonyLib;
using Newtonsoft.Json;
using UnityEngine;

namespace BfuBridge
{
    public struct CapturedInput
    {
        public float move_x;
        public float move_y;
        public bool dash;
        public bool attack;
        public bool throw_rel;
        public bool throw_held;
        public bool dash_fired;
        public bool attack_fired;
        public bool throw_fired;
    }

    public static class StateSnapshot
    {
        private static readonly FieldInfo F_DashTimer = AccessTools.Field(typeof(Actor), "dashTimer");
        private static readonly FieldInfo F_DashCooldownTimer = AccessTools.Field(typeof(Actor), "dashCooldownTimer");
        private static readonly FieldInfo F_DashDirection = AccessTools.Field(typeof(Actor), "dashDirection");
        private static readonly FieldInfo F_LungeDirection = AccessTools.Field(typeof(Actor), "lungeDirection");
        private static readonly FieldInfo F_PushTimer = AccessTools.Field(typeof(Actor), "pushTimer");
        private static readonly FieldInfo F_StunTimer = AccessTools.Field(typeof(Actor), "stunTimer");
        private static readonly FieldInfo F_PushDuration = AccessTools.Field(typeof(Actor), "pushDuration");
        private static readonly FieldInfo F_PushDirection = AccessTools.Field(typeof(Actor), "pushDirection");
        private static readonly FieldInfo F_PushStrength = AccessTools.Field(typeof(Actor), "pushStrength");
        private static readonly FieldInfo F_PushStunDuration = AccessTools.Field(typeof(Actor), "pushStunDuration");
        private static readonly FieldInfo F_LungeCooldownTimer = AccessTools.Field(typeof(Actor), "lungeCooldownTimer");
        private static readonly FieldInfo F_LastInputMove = AccessTools.Field(typeof(Actor), "lastInputMove");
        private static readonly FieldInfo F_DamageRadius = AccessTools.Field(typeof(Actor), "damageColliderRadius");
        private static readonly FieldInfo F_AimMoveLag = AccessTools.Field(typeof(Actor), "aimMoveLag");
        private static readonly FieldInfo F_Drag = AccessTools.Field(typeof(Actor), "drag");
        private static readonly FieldInfo F_ThrowTimer = AccessTools.Field(typeof(Projectile), "throwTimer");
        private static readonly FieldInfo F_ReturnTimer = AccessTools.Field(typeof(Disc), "returnTimer");
        private static readonly FieldInfo F_SpinTimer = AccessTools.Field(typeof(Disc), "spinTimer");
        private static readonly FieldInfo F_IsSpinning = AccessTools.Field(typeof(Disc), "isSpinning");

        public static Dictionary<int, CapturedInput> LastConsumedInputs = new Dictionary<int, CapturedInput>();

        private struct TrackedProp
        {
            public DestructableObstacle comp;
            public string name;
            public float x;
            public float y;
        }

        private static readonly List<TrackedProp> _trackedProps = new List<TrackedProp>();
        private static MovingObstacle[] _movingObstacles = new MovingObstacle[0];
        private static Switch[] _switches = new Switch[0];
        private static readonly FieldInfo F_ObstacleTransform = AccessTools.Field(typeof(MovingObstacle), "obstacleTransform");
        private static readonly FieldInfo F_MovePercent = AccessTools.Field(typeof(MovingObstacle), "movePercent");

        public static void ResetTickState(Level level)
        {
            LastConsumedInputs.Clear();
            CacheLevelDestructables(level);
            _movingObstacles = level != null ? (level.allMovingObstacles ?? new MovingObstacle[0]) : new MovingObstacle[0];
            _switches = level != null ? (level.allSwitches ?? new Switch[0]) : new Switch[0];
        }

        public static void CacheLevelDestructables(Level level)
        {
            _trackedProps.Clear();
            if (level == null) return;
            var destructables = level.GetComponentsInChildren<DestructableObstacle>(includeInactive: true);
            for (int i = 0; i < destructables.Length; i++)
            {
                var d = destructables[i];
                if (d == null || !d.gameObject.activeInHierarchy) continue;
                var pos = d.transform.position;
                _trackedProps.Add(new TrackedProp
                {
                    comp = d,
                    name = d.gameObject.name,
                    x = F(pos.x),
                    y = F(pos.y)
                });
            }
        }

        public static void LatchActionFired(int playerId, bool dash = false, bool attack = false, bool throwRel = false)
        {
            LastConsumedInputs.TryGetValue(playerId, out var inp);
            if (dash) { inp.dash = true; inp.dash_fired = true; }
            if (attack) { inp.attack = true; inp.attack_fired = true; }
            if (throwRel) { inp.throw_rel = true; inp.throw_fired = true; }
            LastConsumedInputs[playerId] = inp;
        }

        private static List<string> ExtractPowerupsList(PowerupType mask)
        {
            var list = new List<string>();
            if (mask == PowerupType.None) return list;
            if ((mask & PowerupType.Shield) != 0) list.Add("shield");
            if ((mask & PowerupType.MoveFaster) != 0) list.Add("caffeinated");
            if ((mask & PowerupType.ExtraDisc) != 0) list.Add("extra_boomerang");
            if ((mask & PowerupType.ExplosiveDisc) != 0) list.Add("explosive");
            if ((mask & PowerupType.DashThroughWalls) != 0) list.Add("dash_through_walls");
            if ((mask & PowerupType.MultiDisc) != 0) list.Add("multi_disc");
            if ((mask & PowerupType.TeleportDisc) != 0) list.Add("teleport");
            if ((mask & PowerupType.FireDisc) != 0) list.Add("fire");
            if ((mask & PowerupType.SlimeDisc) != 0) list.Add("slime");
            if ((mask & PowerupType.Disguise) != 0) list.Add("disguise");
            if ((mask & PowerupType.ControlledDisc) != 0) list.Add("controlled");
            if ((mask & PowerupType.Decoy) != 0) list.Add("decoy");
            if ((mask & PowerupType.DrillDisc) != 0) list.Add("drill");
            if ((mask & PowerupType.ReverseInputs) != 0) list.Add("reverse_inputs");
            return list;
        }

        private static string PowerupKindName(PowerupType p)
        {
            switch (p)
            {
                case PowerupType.Shield: return "shield";
                case PowerupType.MoveFaster: return "caffeinated";
                case PowerupType.ExtraDisc: return "extra_boomerang";
                case PowerupType.ExplosiveDisc: return "explosive";
                case PowerupType.DashThroughWalls: return "dash_through_walls";
                default: return p.ToString().ToLowerInvariant();
            }
        }

        public static string CaptureTickJson(int tick, string sceneName)
        {
            var gm = Singleton<GameManager>.Instance;
            if (gm == null) return null;
            var lm = Singleton<LevelManager>.Instance;

            var playersList = new List<object>(gm.players.Count);
            for (int i = 0; i < gm.players.Count; i++)
            {
                var p = gm.players[i];
                if (p == null) continue;

                LastConsumedInputs.TryGetValue(p.playerID, out var inp);
                Vector2 lastMove = (Vector2)(F_LastInputMove?.GetValue(p) ?? Vector2.zero);
                Vector2 dashDir = (Vector2)(F_DashDirection?.GetValue(p) ?? Vector2.zero);
                Vector2 lungeDir = (Vector2)(F_LungeDirection?.GetValue(p) ?? Vector2.zero);
                Vector2 pushDir = (Vector2)(F_PushDirection?.GetValue(p) ?? Vector2.zero);
                var activePowerups = ExtractPowerupsList(p.activePowerup);

                playersList.Add(new {
                    slot = i,
                    id = p.playerID,
                    is_bot = p.playerType == PlayerType.Bot,
                    state = p.actorState.ToString(),
                    pos = new[] { F(p.transform.position.x), F(p.transform.position.y) },
                    vel = new[] { F(p.velocity.x), F(p.velocity.y) },
                    vel_stored = new[] { F(p.velocityStored.x), F(p.velocityStored.y) },
                    rot_z = F(p.transform.eulerAngles.z),
                    up = new[] { F(p.transform.up.x), F(p.transform.up.y) },
                    last_input_move = new[] { F(lastMove.x), F(lastMove.y) },
                    has_discs = p.HasDiscs,
                    boomerangs_held = p.HasDiscs,
                    attacks_left = p.attacksLeft,
                    disarms_left = p.disarmsLeft,
                    is_dashing = p.IsDashing,
                    is_attacking = p.IsAttacking,
                    is_disarming = p.IsDisarming,
                    is_aiming = p.IsAiming,
                    is_stunned = p.IsStunned,
                    is_lunging = p.isLunging,
                    is_invulnerable = p.IsInvulnerable,
                    is_shielded = p.IsShielded,
                    is_spawning = p.isSpawningIn,
                    can_walk = p.canWalk,
                    can_dash = p.canDash,
                    can_rotate = p.canRotate,
                    slide_factor = F(p.slideFactor),
                    drag = F((float)(F_Drag?.GetValue(p) ?? 11f)),
                    aim_move_lag = F((float)(F_AimMoveLag?.GetValue(p) ?? 0f)),
                    dash_timer = F((float)(F_DashTimer?.GetValue(p) ?? 0f)),
                    dash_cd = F((float)(F_DashCooldownTimer?.GetValue(p) ?? 0f)),
                    dash_dir = new[] { F(dashDir.x), F(dashDir.y) },
                    attack_cd = F(p.attackCooldownTimer),
                    melee_timer = F(p.meleeTimer),
                    lunge_timer = F(p.lungeTimer),
                    lunge_cd = F(p.lungeCooldownTimer),
                    lunge_dir = new[] { F(lungeDir.x), F(lungeDir.y) },
                    aim_timer = F(p.aimTimer),
                    aim_power = F(p.aimPower),
                    retrieve_charge = F(p.retrieveCharge),
                    push_timer = F((float)(F_PushTimer?.GetValue(p) ?? 0f)),
                    stun_timer = F((float)(F_StunTimer?.GetValue(p) ?? 0f)),
                    push_duration = F((float)(F_PushDuration?.GetValue(p) ?? 0f)),
                    push_dir = new[] { F(pushDir.x), F(pushDir.y) },
                    push_strength = F((float)(F_PushStrength?.GetValue(p) ?? 0f)),
                    push_stun_duration = F((float)(F_PushStunDuration?.GetValue(p) ?? 0f)),
                    lunge_lock_timer = F((float)(F_LungeCooldownTimer?.GetValue(p) ?? 0f)),
                    is_disarmed = p.IsDisarmed,
                    physics_r = F(p.physicsColliderRadius),
                    damage_r = F((float)(F_DamageRadius?.GetValue(p) ?? 0f)),
                    active_powerups = activePowerups,
                    active_powerups_mask = (int)p.activePowerup,
                    input_enabled = p.playerInput != null && p.playerInput.inputIsEnabled,
                    inp = new {
                        mx = F(inp.move_x),
                        my = F(inp.move_y),
                        d = inp.dash ? 1 : 0,
                        a = inp.attack ? 1 : 0,
                        tr = inp.throw_rel ? 1 : 0,
                        th = inp.throw_held ? 1 : 0,
                        df = inp.dash_fired ? 1 : 0,
                        af = inp.attack_fired ? 1 : 0,
                        tf = inp.throw_fired ? 1 : 0
                    }
                });

                // Clear latched edge flags once consumed by this FixedUpdate snapshot
                inp.dash = false;
                inp.attack = false;
                inp.throw_rel = false;
                inp.dash_fired = false;
                inp.attack_fired = false;
                inp.throw_fired = false;
                LastConsumedInputs[p.playerID] = inp;
            }

            var discsList = new List<object>(gm.activeDiscs.Count);
            for (int i = 0; i < gm.activeDiscs.Count; i++)
            {
                var d = gm.activeDiscs[i];
                if (d == null || !d.gameObject.activeInHierarchy) continue;

                discsList.Add(new {
                    id = d.GetInstanceID(),
                    owner_id = d.DiscOwner != null ? d.DiscOwner.playerID : -1,
                    movement = d.movement.ToString(),
                    pos = new[] { F(d.transform.position.x), F(d.transform.position.y) },
                    vel = new[] { F(d.velocity.x), F(d.velocity.y) },
                    vel_stored = new[] { F(d.velocityStored.x), F(d.velocityStored.y) },
                    throw_dir = new[] { F(d.throwDirection.x), F(d.throwDirection.y) },
                    throw_timer = F((float)(F_ThrowTimer?.GetValue(d) ?? 0f)),
                    throw_dur = F(d.throwDuration),
                    return_timer = F((float)(F_ReturnTimer?.GetValue(d) ?? 0f)),
                    spin_timer = F((float)(F_SpinTimer?.GetValue(d) ?? 0f)),
                    is_spinning = (bool)(F_IsSpinning?.GetValue(d) ?? false),
                    spin_angle = F(d.spinAngle),
                    aim_power = F(d.aimPower),
                    speed_limit = F(d.speedLimit),
                    can_collide_owner = d.canCollideWithOwner,
                    just_deflected = d.wasJustDeflected,
                    is_mini = d.isMiniDisc,
                    is_golden = d.IsGoldenDisc,
                    explosive = d.IsAnExplosive()
                });
            }

            var booksList = new List<object>();
            if (gm.spawnedPowerups != null)
            {
                for (int i = 0; i < gm.spawnedPowerups.Count; i++)
                {
                    var go = gm.spawnedPowerups[i];
                    if (go == null || !go.activeInHierarchy) continue;
                    var pw = go.GetComponent<Powerup>();
                    if (pw == null || pw.powerupState == Powerup.PowerupState.Collected) continue;
                    booksList.Add(new {
                        id = go.GetInstanceID(),
                        kind = PowerupKindName(pw.power),
                        state = pw.powerupState.ToString(),
                        pos = new[] { F(go.transform.position.x), F(go.transform.position.y) }
                    });
                }
            }

            var brokenProps = new List<object>();
            for (int i = 0; i < _trackedProps.Count; i++)
            {
                var tp = _trackedProps[i];
                if (tp.comp == null || !tp.comp.gameObject.activeInHierarchy || tp.comp.hitsLeft <= 0)
                {
                    brokenProps.Add(new {
                        name = tp.name,
                        pos = new[] { tp.x, tp.y }
                    });
                }
            }

            float? zoneRadius = null;
            float[] boundarySize = null;
            float[] boundaryCenter = null;
            bool isShrinking = false;
            if (lm != null && lm.levelBoundary != null)
            {
                var lb = lm.levelBoundary;
                var lt = lb.transform;
                Vector3 bc = lt.TransformPoint(lb.offset);
                float bw = Mathf.Abs(lb.size.x * lt.lossyScale.x);
                float bh = Mathf.Abs(lb.size.y * lt.lossyScale.y);
                zoneRadius = F(0.5f * Mathf.Sqrt(bw * bw + bh * bh));
                boundarySize = new[] { F(bw), F(bh) };
                boundaryCenter = new[] { F(bc.x), F(bc.y) };
                isShrinking = lm.isLevelBoundaryShrinking;
            }

            var payload = new {
                type = "tick",
                tick = tick,
                round = gm.roundNumber,
                scene = sceneName,
                game_state = gm.gameState.ToString(),
                round_timer = F(gm.roundTimer),
                time_scale = F(Time.timeScale),
                fixed_dt = F(Time.fixedDeltaTime),
                zone_radius = zoneRadius,
                boundary_size = boundarySize,
                boundary_center = boundaryCenter,
                is_shrinking = isShrinking,
                players = playersList,
                discs = discsList,
                books = booksList,
                broken_props = brokenProps,
                moving_obstacles = CaptureMovingObstacles(),
                switches = CaptureSwitches()
            };

            return JsonConvert.SerializeObject(payload);
        }

        /// <summary>Live state of each MovingObstacle (sim can't move these walls without it).</summary>
        private static List<object> CaptureMovingObstacles()
        {
            var list = new List<object>(_movingObstacles.Length);
            foreach (var m in _movingObstacles)
            {
                if (m == null) continue;
                var ot = (F_ObstacleTransform?.GetValue(m) as Transform) ?? m.transform;
                list.Add(new {
                    name = m.gameObject.name,
                    pos = new[] { F(ot.position.x), F(ot.position.y) },
                    rot_z = F(ot.eulerAngles.z),
                    vel = new[] { F(m.velocity.x), F(m.velocity.y) },
                    state = m.movementState.ToString(),
                    move_percent = F(F_MovePercent != null ? (float)F_MovePercent.GetValue(m) : 0f)
                });
            }
            return list;
        }

        private static List<object> CaptureSwitches()
        {
            var list = new List<object>(_switches.Length);
            foreach (var sw in _switches)
            {
                if (sw == null) continue;
                list.Add(new { name = sw.gameObject.name, cooldown = F(sw.cooldownTimer), active = sw.isActive });
            }
            return list;
        }

        /// <summary>Preserve full IEEE-754 float32 precision (7 sig figs) while sanitizing NaN/Inf.</summary>
        private static float F(float v) => (float.IsNaN(v) || float.IsInfinity(v)) ? 0f : v;
    }

    public class RoundRecorder : IDisposable
    {
        private StreamWriter _writer;
        public string CurrentFile { get; private set; }
        public int RecordedRounds { get; private set; }
        public int TicksInRound { get; private set; }

        public void StartRound(string recordingsDir, string sceneName, int roundNumber)
        {
            StopRound();
            Directory.CreateDirectory(recordingsDir);
            string ts = DateTime.UtcNow.ToString("yyyyMMdd_HHmmss_fff");
            CurrentFile = Path.Combine(recordingsDir, $"round_{ts}_r{roundNumber}_{sceneName}.jsonl");
            _writer = new StreamWriter(CurrentFile, append: false);
            TicksInRound = 0;
        }

        public void WriteTick(string jsonLine)
        {
            if (_writer == null || string.IsNullOrEmpty(jsonLine)) return;
            _writer.WriteLine(jsonLine);
            TicksInRound++;
            if ((TicksInRound & 31) == 0) _writer.Flush();
        }

        public void StopRound()
        {
            if (_writer != null)
            {
                _writer.Flush();
                _writer.Dispose();
                _writer = null;
                if (TicksInRound > 0) RecordedRounds++;
            }
            CurrentFile = null;
            TicksInRound = 0;
        }

        public void Dispose() => StopRound();
    }
}
