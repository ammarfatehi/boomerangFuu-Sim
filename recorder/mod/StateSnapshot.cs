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
        private static readonly FieldInfo F_BurnTimer = AccessTools.Field(typeof(Actor), "burnTimer");
        private static readonly FieldInfo F_BurnDuration = AccessTools.Field(typeof(Actor), "burnDuration");
        private static readonly FieldInfo F_NumFireCells = AccessTools.Field(typeof(CellManager), "numFireCells");
        private static readonly FieldInfo F_KillerType = AccessTools.Field(typeof(Actor), "killerType");

        public struct AttackEventInfo
        {
            public float interp_factor;
            public float time_offset;
            public float pos_x;
            public float pos_y;
            public float rot_z;
            public bool melee_enabled;
            public string phase;
        }

        public class DiscSpawnInfo
        {
            public int spawn_tick;
            public string spawn_phase;
            public string spawn_source;
            public float spawn_time_offset;
            public float spawn_interp_factor;
            public float spawn_x;
            public float spawn_y;
            public int fixed_steps;
        }

        public static Dictionary<int, CapturedInput> LastConsumedInputs = new Dictionary<int, CapturedInput>();
        public static Dictionary<int, AttackEventInfo> LastAttackEvents = new Dictionary<int, AttackEventInfo>();
        public static Dictionary<int, DiscSpawnInfo> DiscSpawns = new Dictionary<int, DiscSpawnInfo>();
        public static Dictionary<int, string> DeathTypes = new Dictionary<int, string>();
        public static Player ActiveThrowDiscCaller = null;
        public static bool InDiscFixedUpdate = false;
        public static readonly List<int> DiscFixedOrder = new List<int>();
        public static readonly List<object> TriggerEvents = new List<object>();

        // Per-FixedUpdate Update() timing accumulator (updated in BridgeTickRunner.Update)
        public static float LastUpdateInterpFactor = 0f;
        public static float LastUpdateTimeOffset = 0f;
        public static float LastUpdateDeltaTime = 0f;
        public static float UpdateDtSumSinceFixed = 0f;
        public static int UpdateCountSinceFixed = 0;

        private struct TrackedProp
        {
            public DestructableObstacle comp;
            public string name;
            public float x;
            public float y;
            public int floor;        // index into moving_floors of the floor it stands on, else -1
            public float[] floorAt;  // that floor's x, y, rot_z when x and y were read
        }

        private static readonly List<TrackedProp> _trackedProps = new List<TrackedProp>();
        private static MovingObstacle[] _movingObstacles = new MovingObstacle[0];
        private static Switch[] _switches = new Switch[0];
        private static readonly FieldInfo F_ObstacleTransform = AccessTools.Field(typeof(MovingObstacle), "obstacleTransform");
        private static readonly FieldInfo F_MovePercent = AccessTools.Field(typeof(MovingObstacle), "movePercent");

        public static void ResetTickState(Level level)
        {
            LastConsumedInputs.Clear();
            LastAttackEvents.Clear();
            DiscSpawns.Clear();
            DeathTypes.Clear();
            DiscFixedOrder.Clear();
            TriggerEvents.Clear();
            InDiscFixedUpdate = false;
            ActiveThrowDiscCaller = null;
            UpdateDtSumSinceFixed = 0f;
            UpdateCountSinceFixed = 0;
            CacheLevelDestructables(level);
            _movingObstacles = level != null ? (level.allMovingObstacles ?? new MovingObstacle[0]) : new MovingObstacle[0];
            _switches = level != null ? (level.allSwitches ?? new Switch[0]) : new Switch[0];
        }

        public static void OnUpdateFrame()
        {
            LastUpdateInterpFactor = F(InterpolationController.InterpolationFactor);
            LastUpdateTimeOffset = F(Time.time - Time.fixedTime);
            LastUpdateDeltaTime = F(Time.deltaTime);
            UpdateDtSumSinceFixed += LastUpdateDeltaTime;
            UpdateCountSinceFixed++;
        }

        public static void RecordAttackFired(Player p)
        {
            if (p == null) return;
            var pos = p.transform.position;
            LastAttackEvents[p.playerID] = new AttackEventInfo
            {
                interp_factor = F(InterpolationController.InterpolationFactor),
                time_offset = F(Time.time - Time.fixedTime),
                pos_x = F(pos.x),
                pos_y = F(pos.y),
                rot_z = F(p.transform.eulerAngles.z),
                melee_enabled = p.meleeCollider != null && p.meleeCollider.enabled,
                phase = Time.inFixedTimeStep ? "FixedUpdate" : "Update"
            };
        }

        private static int PlayerSlotOf(Actor a)
        {
            var p = a as Player;
            if (p == null) return -1;
            var gm = Singleton<GameManager>.Instance;
            return gm != null ? gm.players.IndexOf(p) : -1;
        }

        private static string CurrentPhaseCode()
        {
            if (InDiscFixedUpdate) return "D";
            return Time.inFixedTimeStep ? "F" : "U";
        }

        public static void RecordPlayerDie(Player p, Actor.DeathType deathType)
        {
            if (p == null || p.actorState == Actor.ActorState.Dead) return;
            string dtName = deathType.ToString();
            DeathTypes[p.playerID] = dtName;
            if (TriggerEvents.Count < 128)
            {
                string kt = F_KillerType?.GetValue(p)?.ToString();
                TriggerEvents.Add(new {
                    k = "die",
                    a = PlayerSlotOf(p),
                    bt = dtName,
                    b = PlayerSlotOf(p.killer),
                    kt = kt,
                    ph = CurrentPhaseCode()
                });
            }
        }

        public static void RecordDiscFixedStart(Disc d)
        {
            InDiscFixedUpdate = true;
            if (d != null && DiscFixedOrder.Count < 32)
            {
                DiscFixedOrder.Add(d.GetInstanceID());
            }
        }

        public static void RecordPlayerTrigger(string kind, Player receiver, Collider2D other)
        {
            if (receiver == null || other == null || TriggerEvents.Count >= 128) return;
            string tag = other.tag;
            var disc = other.GetComponent<Disc>();
            bool isCombatTag = tag == "MeleeCollider" || tag == "DisarmCollider" || tag == "DamageCollider"
                || tag == "ShieldCollider" || tag == "InteractiveObstacle" || tag == "Switch"
                || tag == "MovingObstacle" || tag == "PickupCollider" || disc != null;
            if (!isCombatTag) return;
            if (kind == "pickup" && disc == null) return;

            int aSlot = PlayerSlotOf(receiver);
            int bId = -1;
            string bName = null;
            float? bZ = null;
            if (disc != null)
            {
                bId = disc.GetInstanceID();
                if (string.IsNullOrEmpty(tag) || tag == "Untagged") tag = "Projectile";
            }
            else if (tag == "MeleeCollider" || tag == "DisarmCollider" || tag == "DamageCollider"
                || tag == "ShieldCollider" || tag == "PickupCollider")
            {
                var otherActor = other.transform.parent != null
                    ? other.transform.parent.GetComponent<Actor>()
                    : other.GetComponent<Actor>();
                bId = PlayerSlotOf(otherActor);
            }
            else
            {
                bName = other.gameObject.name;
                bZ = F(other.transform.position.z);
            }

            TriggerEvents.Add(new {
                k = kind,
                a = aSlot,
                bt = tag,
                b = bId,
                bn = bName,
                bz = bZ,
                ph = CurrentPhaseCode()
            });
        }

        public static void RecordDiscTrigger(Disc receiver, Collider2D other)
        {
            if (receiver == null || other == null || TriggerEvents.Count >= 128) return;
            string tag = other.tag;
            var otherDisc = other.GetComponent<Disc>();
            bool isCombatTag = tag == "MeleeCollider" || tag == "DisarmCollider" || tag == "DamageCollider"
                || tag == "ShieldCollider" || tag == "PickupCollider" || tag == "Switch"
                || tag == "InteractiveObstacle" || otherDisc != null;
            if (!isCombatTag) return;

            int bId = -1;
            string bName = null;
            if (otherDisc != null)
            {
                bId = otherDisc.GetInstanceID();
                if (string.IsNullOrEmpty(tag) || tag == "Untagged") tag = "Projectile";
            }
            else if (tag == "MeleeCollider" || tag == "DisarmCollider" || tag == "DamageCollider"
                || tag == "ShieldCollider" || tag == "PickupCollider")
            {
                var otherActor = other.transform.parent != null
                    ? other.transform.parent.GetComponent<Actor>()
                    : other.GetComponent<Actor>();
                bId = PlayerSlotOf(otherActor);
            }
            else
            {
                bName = other.gameObject.name;
            }

            TriggerEvents.Add(new {
                k = "proj",
                a = receiver.GetInstanceID(),
                bt = tag,
                b = bId,
                bn = bName,
                ph = CurrentPhaseCode()
            });
        }

        public static void RecordDiscInit(Disc d, bool isDropped)
        {
            if (d == null) return;
            string source;
            if (ActiveThrowDiscCaller != null)
            {
                var gm = Singleton<GameManager>.Instance;
                int slot = gm != null ? gm.players.IndexOf(ActiveThrowDiscCaller) : -1;
                bool controlled = Plugin.Instance != null && slot >= 0 && Plugin.Instance.ControlledSlots.Contains(slot);
                if (controlled) source = "ThrowDisc_Controlled";
                else if (ActiveThrowDiscCaller.playerType == PlayerType.Bot) source = "ThrowDisc_AI";
                else source = "ThrowDisc_Human";
            }
            else
            {
                source = isDropped ? "Init_Dropped" : "Init_Other";
            }
            var pos = d.transform.position;
            DiscSpawns[d.GetInstanceID()] = new DiscSpawnInfo
            {
                spawn_tick = Plugin.Instance != null ? Plugin.Instance.CurrentTick : -1,
                spawn_phase = Time.inFixedTimeStep ? "FixedUpdate" : "Update",
                spawn_source = source,
                spawn_time_offset = F(Time.time - Time.fixedTime),
                spawn_interp_factor = F(InterpolationController.InterpolationFactor),
                spawn_x = F(pos.x),
                spawn_y = F(pos.y),
                fixed_steps = 0
            };
        }

        public static void RecordDiscFixedStep(Disc d)
        {
            if (d == null) return;
            if (DiscSpawns.TryGetValue(d.GetInstanceID(), out var info))
            {
                info.fixed_steps++;
            }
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
                var fl = d.GetComponentInParent<MovingFloor>();
                int floor = fl != null && level.allMovingFloors != null ? Array.IndexOf(level.allMovingFloors, fl) : -1;
                _trackedProps.Add(new TrackedProp
                {
                    comp = d,
                    name = d.gameObject.name,
                    x = F(pos.x),
                    y = F(pos.y),
                    floor = floor,
                    floorAt = floor >= 0 ? new[] { F(fl.transform.position.x), F(fl.transform.position.y), F(fl.transform.eulerAngles.z) } : null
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
                bool hasAtkEvt = LastAttackEvents.TryGetValue(p.playerID, out var atkEvt);
                var fireOwnerPlayer = p.fireOwner as Player;
                var killerPlayer = p.killer as Player;
                int killerSlot = killerPlayer != null ? gm.players.IndexOf(killerPlayer) : -1;
                bool logKiller = p.actorState == Actor.ActorState.Dead || p.killer != null;
                string killerTypeStr = logKiller ? F_KillerType?.GetValue(p)?.ToString() : null;
                DeathTypes.TryGetValue(p.playerID, out var deathTypeStr);

                playersList.Add(new {
                    slot = i,
                    id = p.playerID,
                    is_bot = p.playerType == PlayerType.Bot,
                    character = p.character != null ? p.character.characterType.ToString() : null,
                    state = p.actorState.ToString(),
                    pos = new[] { F(p.transform.position.x), F(p.transform.position.y) },
                    pos_z = F(p.transform.position.z),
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
                    is_out_of_bounds = p.isOutOfBounds,
                    oob_timer = F(p.outOfBoundsTimer),
                    oob_duration = F(Player.outOfBoundsDuration),
                    is_on_fire = p.isOnFire,
                    burn_timer = F((float)(F_BurnTimer?.GetValue(p) ?? 0f)),
                    burn_duration = F((float)(F_BurnDuration?.GetValue(p) ?? 2.5f)),
                    fire_owner_id = fireOwnerPlayer != null ? fireOwnerPlayer.playerID : -1,
                    attack_interp_factor = hasAtkEvt ? (float?)atkEvt.interp_factor : null,
                    attack_time_offset = hasAtkEvt ? (float?)atkEvt.time_offset : null,
                    attack_pos = hasAtkEvt ? new[] { atkEvt.pos_x, atkEvt.pos_y } : null,
                    attack_rot_z = hasAtkEvt ? (float?)atkEvt.rot_z : null,
                    attack_melee_enabled = hasAtkEvt ? (bool?)atkEvt.melee_enabled : null,
                    attack_phase = hasAtkEvt ? atkEvt.phase : null,
                    melee_collider_enabled = p.meleeCollider != null && p.meleeCollider.enabled,
                    disarm_collider_enabled = p.disarmCollider != null && p.disarmCollider.enabled,
                    killer_slot = killerSlot >= 0 ? (int?)killerSlot : null,
                    killer_id = killerPlayer != null ? (int?)killerPlayer.playerID : null,
                    killer_type = killerTypeStr,
                    kills_this_round = p.killsThisRound,  // the game's own tally (melee attribution clears within a frame)
                    death_type = deathTypeStr,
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
                if (hasAtkEvt) LastAttackEvents.Remove(p.playerID);
            }

            var discsList = new List<object>(gm.activeDiscs.Count);
            for (int i = 0; i < gm.activeDiscs.Count; i++)
            {
                var d = gm.activeDiscs[i];
                if (d == null || !d.gameObject.activeInHierarchy) continue;
                int did = d.GetInstanceID();
                DiscSpawns.TryGetValue(did, out var spInfo);

                discsList.Add(new {
                    id = did,
                    owner_id = d.DiscOwner != null ? d.DiscOwner.playerID : -1,
                    movement = d.movement.ToString(),
                    pos = new[] { F(d.transform.position.x), F(d.transform.position.y) },
                    pos_z = F(d.transform.position.z),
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
                    explosive = d.IsAnExplosive(),
                    spawn_tick = spInfo != null ? (int?)spInfo.spawn_tick : null,
                    spawn_phase = spInfo?.spawn_phase,
                    spawn_source = spInfo?.spawn_source,
                    spawn_time_offset = spInfo != null ? (float?)spInfo.spawn_time_offset : null,
                    spawn_interp_factor = spInfo != null ? (float?)spInfo.spawn_interp_factor : null,
                    spawn_pos = spInfo != null ? new[] { spInfo.spawn_x, spInfo.spawn_y } : null,
                    fixed_steps = spInfo != null ? (int?)spInfo.fixed_steps : null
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
                        pos = new[] { tp.x, tp.y },
                        floor = tp.floor,
                        floor_at = tp.floorAt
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
                // which start_match this tick belongs to (lets clients drop a previous match's late ticks)
                match_id = Plugin.MatchId,
                game_state = gm.gameState.ToString(),
                round_timer = F(gm.roundTimer),
                time = F(Time.time),
                fixed_time = F(Time.fixedTime),
                time_scale = F(Time.timeScale),
                fixed_dt = F(Time.fixedDeltaTime),
                interp_factor = F(InterpolationController.InterpolationFactor),
                update_interp_factor = F(LastUpdateInterpFactor),
                update_time_offset = F(LastUpdateTimeOffset),
                update_dt = F(LastUpdateDeltaTime),
                update_dt_sum = F(UpdateDtSumSinceFixed),
                update_count = UpdateCountSinceFixed,
                zone_radius = zoneRadius,
                boundary_size = boundarySize,
                boundary_center = boundaryCenter,
                is_shrinking = isShrinking,
                players = playersList,
                discs = discsList,
                books = booksList,
                fire_cells = CaptureFireCells(gm, lm),
                broken_props = brokenProps,
                moving_obstacles = CaptureMovingObstacles(),
                switches = CaptureSwitches(),
                moving_floors = CaptureMovingFloors(lm),
                falling_floors = lm != null && lm.level != null && lm.level.allFallingFloors != null
                    ? Array.ConvertAll(lm.level.allFallingFloors, f => f != null ? (int)f.fallState : 3) : new int[0],
                disc_fixed_order = new List<int>(DiscFixedOrder),
                triggers = new List<object>(TriggerEvents)
            };

            UpdateDtSumSinceFixed = 0f;
            UpdateCountSinceFixed = 0;
            DiscFixedOrder.Clear();
            TriggerEvents.Clear();

            return JsonConvert.SerializeObject(payload);
        }

        private static List<object> CaptureFireCells(GameManager gm, LevelManager lm)
        {
            var list = new List<object>();
            var cm = Singleton<CellManager>.Instance;
            var tk = Singleton<TimeKeeper>.Instance;
            float now = tk != null ? tk.CurrentTime : Time.time;

            if (cm != null)
            {
                int nFire = (int)(F_NumFireCells?.GetValue(cm) ?? 0);
                if (nFire > 0)
                {
                    AppendGridFires(list, cm.cellGridStatic, null, now, "grid");
                    if (lm != null && lm.level != null && lm.level.allMovingFloors != null)
                    {
                        for (int k = 0; k < lm.level.allMovingFloors.Length; k++)
                        {
                            var mf = lm.level.allMovingFloors[k];
                            if (mf != null && mf.cellGrid != null)
                            {
                                AppendGridFires(list, mf.cellGrid, mf.transform, now, "moving_floor");
                            }
                        }
                    }
                }
            }

            if (gm != null && gm.activeFires != null)
            {
                for (int i = 0; i < gm.activeFires.Count; i++)
                {
                    var go = gm.activeFires[i];
                    if (go == null || !go.activeInHierarchy) continue;
                    var fc = go.GetComponent<FireCell>();
                    if (fc == null || !fc.isBurning) continue;
                    var ownerP = fc.fireOwner as Player;
                    var pos = go.transform.position;
                    list.Add(new {
                        pos = new[] { F(pos.x), F(pos.y) },
                        remaining = F(Mathf.Max(0f, fc.lifetime)),
                        duration = F(Mathf.Max(0f, fc.lifetime)),
                        owner_id = ownerP != null ? ownerP.playerID : -1,
                        source = "fire_cell"
                    });
                }
            }
            return list;
        }

        private static void AppendGridFires(List<object> list, CellManager.Cell[][] grid, Transform parent, float now, string source)
        {
            if (grid == null || grid.Length == 0) return;
            int rows = grid.Length;
            int cols = grid[0].Length;
            int halfR = rows / 2;
            int halfC = cols / 2;
            float cs = CellManager.cellSize;
            for (int r = 0; r < rows; r++)
            {
                var row = grid[r];
                if (row == null) continue;
                for (int c = 0; c < cols; c++)
                {
                    var cell = row[c];
                    if (cell == null || cell.cellType != CellManager.CellType.Fire) continue;
                    float rem = cell.duration - (now - cell.timeStamp);
                    if (rem < 0f) rem = 0f;
                    Vector2 wp = new Vector2((c - halfC) * cs, (r - halfR) * cs);
                    if (parent != null)
                    {
                        Vector3 tp = parent.TransformPoint(wp);
                        wp = new Vector2(tp.x, tp.y);
                    }
                    var ownerP = cell.owner as Player;
                    list.Add(new {
                        pos = new[] { F(wp.x), F(wp.y) },
                        remaining = F(rem),
                        duration = F(cell.duration),
                        owner_id = ownerP != null ? ownerP.playerID : -1,
                        source = source
                    });
                }
            }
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

        private static List<object> CaptureMovingFloors(LevelManager lm)
        {
            var list = new List<object>();
            if (lm == null || lm.level == null || lm.level.allMovingFloors == null) return list;
            foreach (var m in lm.level.allMovingFloors)
            {
                if (m == null) continue;
                var t = m.transform;
                list.Add(new { pos = new[] { F(t.position.x), F(t.position.y) }, rot_z = F(t.eulerAngles.z), vel = new[] { F(m.velocity.x), F(m.velocity.y) } });
            }
            return list;
        }

        private static List<object> CaptureSwitches()
        {
            var list = new List<object>(_switches.Length);
            foreach (var sw in _switches)
            {
                if (sw == null) continue;
                list.Add(new { name = sw.gameObject.name, pos = new[] { F(sw.transform.position.x), F(sw.transform.position.y) }, cooldown = F(sw.cooldownTimer), active = sw.isActive });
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
            try { FullState.Start(CurrentFile, Singleton<LevelManager>.Instance?.level); }
            catch (Exception e) { Plugin.Log.LogError($"FullState start failed: {e}"); FullState.Stop(); }
            TicksInRound = 0;
        }

        public void WriteTick(string jsonLine)
        {
            if (_writer == null || string.IsNullOrEmpty(jsonLine)) return;
            _writer.WriteLine(jsonLine);
            try { FullState.Capture(Plugin.Instance.CurrentTick); }
            catch (Exception e) { Plugin.Log.LogError($"FullState capture failed: {e}"); FullState.Stop(); }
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
                FullState.Stop();
            }
            CurrentFile = null;
            TicksInRound = 0;
        }

        public void Dispose() => StopRound();
    }
}
