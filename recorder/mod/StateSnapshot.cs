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
        private static readonly FieldInfo F_ThrowTimer = AccessTools.Field(typeof(Projectile), "throwTimer");
        private static readonly FieldInfo F_ReturnTimer = AccessTools.Field(typeof(Disc), "returnTimer");
        private static readonly FieldInfo F_SpinTimer = AccessTools.Field(typeof(Disc), "spinTimer");
        private static readonly FieldInfo F_IsSpinning = AccessTools.Field(typeof(Disc), "isSpinning");

        public static Dictionary<int, CapturedInput> LastConsumedInputs = new Dictionary<int, CapturedInput>();

        public static string CaptureTickJson(int tick, string sceneName)
        {
            var gm = Singleton<GameManager>.Instance;
            if (gm == null) return null;

            var playersList = new List<object>(gm.players.Count);
            for (int i = 0; i < gm.players.Count; i++)
            {
                var p = gm.players[i];
                if (p == null) continue;

                LastConsumedInputs.TryGetValue(p.playerID, out var inp);
                Vector2 lastMove = (Vector2)(F_LastInputMove?.GetValue(p) ?? Vector2.zero);
                Vector2 dashDir = (Vector2)(F_DashDirection?.GetValue(p) ?? Vector2.zero);
                Vector2 lungeDir = (Vector2)(F_LungeDirection?.GetValue(p) ?? Vector2.zero);

                playersList.Add(new {
                    slot = i,
                    id = p.playerID,
                    is_bot = p.playerType == PlayerType.Bot,
                    state = p.actorState.ToString(),
                    pos = new[] { R(p.transform.position.x), R(p.transform.position.y) },
                    vel = new[] { R(p.velocity.x), R(p.velocity.y) },
                    vel_stored = new[] { R(p.velocityStored.x), R(p.velocityStored.y) },
                    rot_z = R(p.transform.eulerAngles.z),
                    up = new[] { R(p.transform.up.x), R(p.transform.up.y) },
                    last_input_move = new[] { R(lastMove.x), R(lastMove.y) },
                    has_discs = p.HasDiscs,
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
                    slide_factor = R(p.slideFactor),
                    dash_timer = R((float)(F_DashTimer?.GetValue(p) ?? 0f)),
                    dash_cd = R((float)(F_DashCooldownTimer?.GetValue(p) ?? 0f)),
                    dash_dir = new[] { R(dashDir.x), R(dashDir.y) },
                    attack_cd = R(p.attackCooldownTimer),
                    melee_timer = R(p.meleeTimer),
                    lunge_timer = R(p.lungeTimer),
                    lunge_cd = R(p.lungeCooldownTimer),
                    lunge_dir = new[] { R(lungeDir.x), R(lungeDir.y) },
                    aim_timer = R(p.aimTimer),
                    aim_power = R(p.aimPower),
                    retrieve_charge = R(p.retrieveCharge),
                    push_timer = R((float)(F_PushTimer?.GetValue(p) ?? 0f)),
                    stun_timer = R((float)(F_StunTimer?.GetValue(p) ?? 0f)),
                    // Added for sim_core parity (pushback dynamics, lunge lock, unarmed walk speed)
                    push_duration = R((float)(F_PushDuration?.GetValue(p) ?? 0f)),
                    push_dir = new[] { R(((Vector2)(F_PushDirection?.GetValue(p) ?? Vector2.zero)).x), R(((Vector2)(F_PushDirection?.GetValue(p) ?? Vector2.zero)).y) },
                    push_strength = R((float)(F_PushStrength?.GetValue(p) ?? 0f)),
                    push_stun_duration = R((float)(F_PushStunDuration?.GetValue(p) ?? 0f)),
                    lunge_lock_timer = R((float)(F_LungeCooldownTimer?.GetValue(p) ?? 0f)),
                    is_disarmed = p.IsDisarmed,
                    physics_r = R(p.physicsColliderRadius),
                    damage_r = R((float)(F_DamageRadius?.GetValue(p) ?? 0f)),
                    input_enabled = p.playerInput != null && p.playerInput.inputIsEnabled,
                    inp = new {
                        mx = R(inp.move_x),
                        my = R(inp.move_y),
                        d = inp.dash ? 1 : 0,
                        a = inp.attack ? 1 : 0,
                        tr = inp.throw_rel ? 1 : 0,
                        th = inp.throw_held ? 1 : 0
                    }
                });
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
                    pos = new[] { R(d.transform.position.x), R(d.transform.position.y) },
                    vel = new[] { R(d.velocity.x), R(d.velocity.y) },
                    vel_stored = new[] { R(d.velocityStored.x), R(d.velocityStored.y) },
                    throw_dir = new[] { R(d.throwDirection.x), R(d.throwDirection.y) },
                    throw_timer = R((float)(F_ThrowTimer?.GetValue(d) ?? 0f)),
                    throw_dur = R(d.throwDuration),
                    return_timer = R((float)(F_ReturnTimer?.GetValue(d) ?? 0f)),
                    spin_timer = R((float)(F_SpinTimer?.GetValue(d) ?? 0f)),
                    is_spinning = (bool)(F_IsSpinning?.GetValue(d) ?? false),
                    spin_angle = R(d.spinAngle),
                    aim_power = R(d.aimPower),
                    speed_limit = R(d.speedLimit),
                    can_collide_owner = d.canCollideWithOwner,
                    just_deflected = d.wasJustDeflected,
                    is_mini = d.isMiniDisc,
                    is_golden = d.IsGoldenDisc
                });
            }

            var payload = new {
                type = "tick",
                tick = tick,
                round = gm.roundNumber,
                scene = sceneName,
                game_state = gm.gameState.ToString(),
                round_timer = R(gm.roundTimer),
                time_scale = R(Time.timeScale),
                fixed_dt = R(Time.fixedDeltaTime),
                players = playersList,
                discs = discsList
            };

            return JsonConvert.SerializeObject(payload);
        }

        private static float R(float v) => (float)Math.Round(v, 5);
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
