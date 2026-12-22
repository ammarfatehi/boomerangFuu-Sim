using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using BepInEx;
using BepInEx.Logging;
using HarmonyLib;
using MonsterLove.StateMachine;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace BfuBridge
{
    [BepInPlugin("com.alljiang.bfubridge", "BFU Bot Bridge", "0.1.0")]
    public class Plugin : BaseUnityPlugin
    {
        public static Plugin Instance;
        public static ManualLogSource Log;

        public string DataDir { get; private set; }
        public string MapsDir => Path.Combine(DataDir, "maps");
        public string RecordingsDir => Path.Combine(DataDir, "recordings");

        public BridgeServer Server { get; private set; }
        public RoundRecorder Recorder { get; private set; }

        public bool RecordingEnabled = false;
        public bool CompetitiveMode = true;
        public bool LabSlowMo = false; // record with the game's kill slow-motion and freeze frames on
        public int DefaultDelayTicks = 3; // 50 ms at 60 Hz
        public int CurrentTick = 0;

        // Controlled slot state
        public readonly HashSet<int> ControlledSlots = new HashSet<int>();
        private readonly Dictionary<int, Queue<BotAction>> _actionQueues = new Dictionary<int, Queue<BotAction>>();
        private readonly Dictionary<int, BotAction> _lastApplied = new Dictionary<int, BotAction>();
        private readonly Dictionary<int, bool> _prevThrowHeld = new Dictionary<int, bool>();
        private readonly Dictionary<int, bool> _dashConsumed = new Dictionary<int, bool>();
        private readonly Dictionary<int, bool> _attackConsumed = new Dictionary<int, bool>();

        private GameManager.GameState _lastGameState = GameManager.GameState.Menu;
        private string _currentSceneName = "";
        private Harmony _harmony;

        private void Awake()
        {
            Instance = this;
            Log = Logger;
            // Bots drive the game over TCP while people use other windows: keep simulating when the
            // window loses focus, and use borderless fullscreen (exclusive fullscreen minimizes on alt-tab).
            Application.runInBackground = true;
            if (Screen.fullScreenMode == FullScreenMode.ExclusiveFullScreen)
                Screen.fullScreenMode = FullScreenMode.FullScreenWindow;
            DataDir = ResolveDataDir();
            Directory.CreateDirectory(MapsDir);
            Directory.CreateDirectory(RecordingsDir);

            Recorder = new RoundRecorder();
            Server = new BridgeServer();
            Server.Start(17777);

            _harmony = new Harmony("com.alljiang.bfubridge");
            _harmony.PatchAll(typeof(Patches));

            var runnerGo = new GameObject("BfuBridgeTickRunner");
            DontDestroyOnLoad(runnerGo);
            runnerGo.AddComponent<BridgeTickRunner>();

            Log.LogInfo($"BfuBridge v0.1.0 loaded. DataDir={DataDir}, TCP=127.0.0.1:17777");
        }

        private void OnDestroy()
        {
            Recorder?.Dispose();
            Server?.Dispose();
            _harmony?.UnpatchSelf();
        }

        private static string ResolveDataDir()
        {
            string boomerangDir = @"C:\Users\boomerang\bfu-data";
            try
            {
                Directory.CreateDirectory(boomerangDir);
                string probe = Path.Combine(boomerangDir, ".write_test");
                File.WriteAllText(probe, "ok");
                File.Delete(probe);
                return boomerangDir;
            }
            catch
            {
                string fallback = Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                    "bfu-data");
                Directory.CreateDirectory(fallback);
                return fallback;
            }
        }

        internal void ProcessCommands()
        {
            while (Server.CommandQueue.TryDequeue(out var item))
            {
                try
                {
                    HandleCommand(item.Client, item.Json);
                }
                catch (Exception ex)
                {
                    Log.LogError($"Command error: {ex}");
                    Server.SendLine(item.Client, JsonConvert.SerializeObject(new { type = "error", error = ex.Message }));
                }
            }
        }

        private void HandleCommand(BridgeServer.ClientConn client, JObject msg)
        {
            string cmd = msg.Value<string>("cmd") ?? "";
            switch (cmd)
            {
                case "ping":
                {
                    var gm = Singleton<GameManager>.Instance;
                    Server.SendLine(client, JsonConvert.SerializeObject(new {
                        type = "pong",
                        version = "0.1.0",
                        data_dir = DataDir,
                        game_state = gm != null ? gm.gameState.ToString() : "None",
                        scene = GetActiveLevelName(),
                        current_scene = Singleton<LevelManager>.Instance?.currentScene,
                        loaded_levels = LoadedLevelScenes().Select(x => x.name).ToArray(),
                        level_ok = LevelMatchesCurrentScene(),
                        match_id = MatchId,
                        menu = Singleton<UIManager>.Instance?.GetCurrentMenu()?.MenuID.ToString(),
                        lobby_waiting_for_humans = LobbyWaitingForHumans,
                        lobby_humans_ready = LobbyHumansReady,
                        tick = CurrentTick,
                        round = gm != null ? gm.roundNumber : 0,
                        players = gm != null ? gm.players.Count : 0,
                        recording = RecordingEnabled,
                        recorded_rounds = Recorder.RecordedRounds,
                        controlled_slots = ControlledSlots.OrderBy(x => x).ToArray(),
                        delay_ticks = DefaultDelayTicks,
                        fps_cap = Application.targetFrameRate,
                        // the game's own scoreboard, in slot order (rounds won), and slots that won the match
                        scores = gm != null ? gm.players.Select(p => gm.matchScores.ContainsKey(p.playerID) ? gm.matchScores[p.playerID].Points : 0).ToArray() : new int[0],
                        match_winners = gm != null ? gm.players.Select((p, i) => new { p, i }).Where(x => gm.matchWinners.Contains(x.p.playerID)).Select(x => x.i).ToArray() : new int[0]
                    }));
                    break;
                }

                case "subscribe":
                    client.Subscribed = true;
                    Server.SendLine(client, JsonConvert.SerializeObject(new { type = "ok", cmd = "subscribe" }));
                    break;

                case "unsubscribe":
                    client.Subscribed = false;
                    Server.SendLine(client, JsonConvert.SerializeObject(new { type = "ok", cmd = "unsubscribe" }));
                    break;

                case "list_levels":
                {
                    var lm = Singleton<LevelManager>.Instance;
                    var levels = new List<object>();
                    if (lm != null && lm.levelAssets != null)
                    {
                        for (int i = 0; i < lm.levelAssets.Count; i++)
                        {
                            var la = lm.levelAssets[i];
                            if (la == null) continue;
                            levels.Add(new {
                                index = i,
                                scene = Path.GetFileNameWithoutExtension(la.path),
                                path = la.path,
                                complexity = la.complexity.ToString(),
                                min_players = la.minPlayers,
                                max_players = la.maxPlayers,
                                dlc = la.requiredDLC.ToString()
                            });
                        }
                    }
                    Server.SendLine(client, JsonConvert.SerializeObject(new { type = "levels", levels }));
                    break;
                }

                case "dump_map":
                {
                    string path = MapDumper.DumpCurrentLevel(MapsDir);
                    Server.SendLine(client, JsonConvert.SerializeObject(new {
                        type = "map_dumped",
                        ok = path != null,
                        path = path
                    }));
                    break;
                }

                case "set_recording":
                {
                    RecordingEnabled = msg.Value<bool?>("enabled") ?? true;
                    if (!RecordingEnabled) Recorder.StopRound();
                    Server.SendLine(client, JsonConvert.SerializeObject(new {
                        type = "ok",
                        cmd = "set_recording",
                        recording = RecordingEnabled
                    }));
                    break;
                }

                case "set_competitive":
                {
                    CompetitiveMode = msg.Value<bool?>("enabled") ?? true;
                    ApplyCompetitiveSettings();
                    Server.SendLine(client, JsonConvert.SerializeObject(new {
                        type = "ok",
                        cmd = "set_competitive",
                        competitive = CompetitiveMode
                    }));
                    break;
                }

                case "continue_round":
                {
                    var uim = Singleton<UIManager>.Instance;
                    bool ok = false;
                    // The first round of a real match shows the CONTROLS (Instructions) screen; StartMatch
                    // waits until it is no longer the current menu.
                    var cur = uim?.GetCurrentMenu();
                    // Its UIResponse_Continue also unpauses the game (ShowInstructionPanels paused it).
                    if (cur is UIMenuInstructions instr)
                    {
                        instr.UIResponse_Continue();
                        ok = true;
                    }
                    // "Character/Costume unlocked!" popups appear after a match ends and block the next one.
                    if (!ok && cur is UIMenuUnlocked unl && unl.continueButton != null && unl.continueButton.gameObject.activeInHierarchy)
                    {
                        unl.continueButton.onClick.Invoke();
                        ok = true;
                    }
                    var re = uim?.GetMenu(UIMenuBase.MenuType.RoundEnd) as UIMenuRoundEnd;
                    if (!ok && re != null && re.gameObject.activeInHierarchy && uim.GetCurrentMenu() == re)
                    {
                        re.UIResponse_Continue();
                        ok = true;
                    }
                    Server.SendLine(client, JsonConvert.SerializeObject(new { type = "ok", cmd = "continue_round", pressed = ok }));
                    break;
                }

                case "skip_round":
                {
                    // Abandon the current round (no point awarded) and load the next map, like the
                    // game's own debug skip. Used when bots stall a round.
                    var gm2 = Singleton<GameManager>.Instance;
                    bool ok2 = gm2 != null && gm2.gameState == GameManager.GameState.Playing;
                    if (ok2) gm2.StartCoroutine(gm2.SkipToNextLevel());
                    Server.SendLine(client, JsonConvert.SerializeObject(new { type = "ok", cmd = "skip_round", skipped = ok2 }));
                    break;
                }

                case "start_match":
                {
                    int humansReq = Mathf.Clamp(msg.Value<int?>("humans") ?? 0, 0, 4);
                    // with humans joining, 0-1 bots is fine; a bots-only match needs 2+ (lobby has 6 seats)
                    int bots = Mathf.Clamp(msg.Value<int?>("bots") ?? 4, humansReq > 0 ? 0 : 2, 6 - humansReq);
                    string diffStr = msg.Value<string>("difficulty") ?? "medium";
                    string mapName = msg.Value<string>("map");
                    bool powerups = msg.Value<bool?>("powerups") ?? false;
                    bool homing = msg.Value<bool?>("homing") ?? true;
                    int scoreGoal = msg.Value<int?>("score_goal") ?? 99;
                    // seconds before the bounds start shrinking; the game's menu offers 0/30/120/-999 (never)
                    SuddenDeathTime = msg.Value<float?>("sudden_death");
                    // "kills" (game default: a point per kill) or "survival" (a point for last one standing)
                    VictoryIndex = string.Equals(msg.Value<string>("victory"), "survival", StringComparison.OrdinalIgnoreCase) ? 1 : 0;
                    // showcase=true runs the title-screen attract demo (logo overlay, no victory pose,
                    // auto-advancing rounds). false = a real Local Play match; rounds then wait on the
                    // RoundEnd menu until a "continue_round" command (or a button press).
                    ShowcaseMatch = msg.Value<bool?>("showcase") ?? false;
                    bool record = msg.Value<bool?>("record") ?? RecordingEnabled;
                    RecordingEnabled = record;
                    CompetitiveMode = true;

                    int newMatchId = ++_nextMatchId;
                    // optional per-slot characters, by name (e.g. ["avocado","sushi"]); unknown/missing = game's random pick
                    var charsArr = msg["characters"] as JArray;
                    string[] chars = charsArr != null ? charsArr.Select(x => (string)x).ToArray() : null;
                    // humans: controller players who join in the game's own lobby before the bots are added
                    int humans = Mathf.Clamp(humansReq, bots >= 2 ? 0 : 2 - bots, 4);
                    StartCoroutine(StartBotMatchRoutine(newMatchId, bots, diffStr, mapName, powerups, homing, scoreGoal, chars, humans));
                    Server.SendLine(client, JsonConvert.SerializeObject(new {
                        type = "ok",
                        cmd = "start_match",
                        match_id = newMatchId,
                        bots,
                        difficulty = diffStr,
                        map = mapName ?? "playlist",
                        powerups,
                        homing,
                        score_goal = scoreGoal,
                        recording = RecordingEnabled
                    }));
                    break;
                }

                case "jump_level":
                {
                    // Load a given map now. Only maps this copy of the game owns.
                    var gmj = Singleton<GameManager>.Instance;
                    var lmj = Singleton<LevelManager>.Instance;
                    string want = msg.Value<string>("scene");
                    int li = lmj.levelAssets.FindIndex(a => a != null
                        && string.Equals(Path.GetFileNameWithoutExtension(a.path), want, StringComparison.OrdinalIgnoreCase));
                    string err = li < 0 ? "unknown scene"
                        : !gmj.IsDLCUnlocked(lmj.levelAssets[li].requiredDLC) ? "dlc not owned"
                        : gmj.gameState != GameManager.GameState.Playing ? "not playing" : null;
                    if (err == null)
                    {
                        // GameManager.JumpToLevel inserts at matchIndex, which throws once more rounds have
                        // been played than the playlist holds; make this map the whole playlist instead.
                        var playlist = (List<LevelAsset>)AccessTools.Field(typeof(LevelManager), "matchPlaylist").GetValue(lmj);
                        playlist.Clear();
                        playlist.Add(lmj.levelAssets[li]);
                        // a round-end sequence already under way would load the next level too: two copies
                        gmj.StopAllCoroutines();
                        gmj.StartCoroutine(gmj.SkipToNextLevel());
                    }
                    Server.SendLine(client, JsonConvert.SerializeObject(new { type = "ok", cmd = "jump_level", jumped = err == null, error = err }));
                    break;
                }

                case "lab":
                {
                    // Set up a situation in the real game so a rare interaction can be recorded on purpose.
                    var gml = Singleton<GameManager>.Instance;
                    if (msg["seed"] != null) UnityEngine.Random.InitState(msg.Value<int>("seed"));
                    if (msg["slowmo"] != null) LabSlowMo = msg.Value<bool>("slowmo");
                    foreach (var tok in (msg["players"] as JArray) ?? new JArray())
                    {
                        int s = tok.Value<int>("slot");
                        if (s < 0 || s >= gml.players.Count || gml.players[s] == null) continue;
                        var p = gml.players[s];
                        if (tok["pos"] is JArray pa)
                        {
                            p.transform.position = new Vector3(pa[0].Value<float>(), pa[1].Value<float>(), p.transform.position.z);
                            p.velocity = Vector2.zero;
                        }
                        if (tok["face"] is JArray fa)
                        {
                            var d = new Vector2(fa[0].Value<float>(), fa[1].Value<float>()).normalized;
                            p.transform.rotation = Quaternion.LookRotation(Vector3.forward, d);
                        }
                        p.GetComponent<InterpolatedTransform>()?.ForgetPreviousTransforms();
                        if (tok["clear"] != null) p.ClearPowerups();
                        if (tok["power"] != null && Enum.TryParse<PowerupType>(tok.Value<string>("power"), true, out var pw)) p.StartPowerup(pw);
                    }
                    Server.SendLine(client, JsonConvert.SerializeObject(new { type = "ok", cmd = "lab", tick = CurrentTick }));
                    break;
                }

                case "stop_match":
                {
                    LobbyWaitMatchId = -1;  // cancels a lobby still waiting for humans
                    LobbyWaitingForHumans = 0;
                    Recorder.StopRound();
                    var ui = Singleton<UIManager>.Instance;
                    if (ui != null)
                    {
                        Singleton<SettingsManager>.Instance.showcaseMode = false;
                        ui.QuitMatch();
                        StartCoroutine(SweepAfterQuit());
                    }
                    Server.SendLine(client, JsonConvert.SerializeObject(new { type = "ok", cmd = "stop_match" }));
                    break;
                }

                case "take_control":
                {
                    var slotsArr = msg["slots"] as JArray;
                    if (msg["delay_ticks"] != null)
                        DefaultDelayTicks = Mathf.Clamp(msg.Value<int>("delay_ticks"), 0, 30);

                    if (slotsArr != null)
                    {
                        foreach (var tok in slotsArr)
                        {
                            int slot = tok.Value<int>();
                            ControlledSlots.Add(slot);
                            ResetSlotQueues(slot);
                        }
                    }
                    SyncControlledComponents();
                    Server.SendLine(client, JsonConvert.SerializeObject(new {
                        type = "ok",
                        cmd = "take_control",
                        controlled_slots = ControlledSlots.OrderBy(x => x).ToArray(),
                        delay_ticks = DefaultDelayTicks
                    }));
                    break;
                }

                case "release_control":
                {
                    var slotsArr = msg["slots"] as JArray;
                    if (slotsArr == null || slotsArr.Count == 0)
                    {
                        ControlledSlots.Clear();
                    }
                    else
                    {
                        foreach (var tok in slotsArr)
                            ControlledSlots.Remove(tok.Value<int>());
                    }
                    SyncControlledComponents();
                    Server.SendLine(client, JsonConvert.SerializeObject(new {
                        type = "ok",
                        cmd = "release_control",
                        controlled_slots = ControlledSlots.OrderBy(x => x).ToArray()
                    }));
                    break;
                }

                case "action":
                {
                    int slot = msg.Value<int?>("slot") ?? 0;
                    int delay = msg.Value<int?>("delay_ticks") ?? DefaultDelayTicks;
                    int baseTick = msg.Value<int?>("tick") ?? CurrentTick;
                    int applyTick = Math.Max(CurrentTick, baseTick + delay);

                    float mx = 0f, my = 0f;
                    var mv = msg["move"] as JArray;
                    if (mv != null && mv.Count >= 2)
                    {
                        mx = mv[0].Value<float>();
                        my = mv[1].Value<float>();
                    }
                    var v = Vector2.ClampMagnitude(new Vector2(mx, my), 1f);

                    var act = new BotAction
                    {
                        slot = slot,
                        applyTick = applyTick,
                        moveX = v.x,
                        moveY = v.y,
                        dash = msg.Value<bool?>("dash") ?? false,
                        attack = msg.Value<bool?>("attack") ?? false,
                        throwHeld = msg.Value<bool?>("throw_held") ?? false
                    };

                    if (!_actionQueues.TryGetValue(slot, out var q))
                    {
                        q = new Queue<BotAction>();
                        _actionQueues[slot] = q;
                    }
                    q.Enqueue(act);
                    break;
                }

                default:
                    Server.SendLine(client, JsonConvert.SerializeObject(new { type = "error", error = "unknown cmd: " + cmd }));
                    break;
            }
        }

        private void ResetSlotQueues(int slot)
        {
            _actionQueues[slot] = new Queue<BotAction>();
            _lastApplied[slot] = new BotAction { slot = slot };
            _prevThrowHeld[slot] = false;
            _dashConsumed[slot] = false;
            _attackConsumed[slot] = false;
        }

        public void ApplyCompetitiveSettings()
        {
            if (!CompetitiveMode) return;
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = 60;
            var sm = Singleton<SettingsManager>.Instance;
            if (sm != null && sm.GameOptions != null)
            {
                sm.GameOptions.enableSlowMo = LabSlowMo;
                sm.GameOptions.freezeFramesEnabled = LabSlowMo;
                sm.GameOptions.recordReplays = false;
                sm.GameOptions.showButtonHints = false;
            }
        }

        private IEnumerator SweepAfterQuit()
        {
            var lm = Singleton<LevelManager>.Instance;
            float until = Time.realtimeSinceStartup + 3f;
            while (lm != null && !string.IsNullOrEmpty(lm.currentScene) && Time.realtimeSinceStartup < until)
                yield return null;
            var gm = Singleton<GameManager>.Instance;
            if (gm != null && gm.gameState == GameManager.GameState.Menu)
                yield return UnloadStrayLevels(null);
        }

        /// <summary>True when the Level object the game uses lives in the scene LevelManager says is current.</summary>
        public static bool LevelMatchesCurrentScene()
        {
            var lm = Singleton<LevelManager>.Instance;
            if (lm == null || lm.level == null || string.IsNullOrEmpty(lm.currentScene)) return true;
            return lm.level.gameObject.scene.path == lm.currentScene;
        }

        /// <summary>Incremented by every start_match; stamped on ticks, pongs and the start_match ack.</summary>
        public static int MatchId;
        private static int _nextMatchId;

        public bool ShowcaseMatch;
        public float? SuddenDeathTime;
        public int VictoryIndex;

        private IEnumerator StartBotMatchRoutine(int matchId, int bots, string diffStr, string mapName, bool powerups, bool homing, int scoreGoal, string[] characters = null, int humans = 0)
        {
            ApplyCompetitiveSettings();
            var sm = Singleton<SettingsManager>.Instance;
            var gm = Singleton<GameManager>.Instance;
            var ui = Singleton<UIManager>.Instance;
            var lm = Singleton<LevelManager>.Instance;

            if (sm == null || gm == null || ui == null || lm == null)
            {
                Log.LogError("Managers not ready yet.");
                yield break;
            }

            if (gm.gameState != GameManager.GameState.Menu)
            {
                sm.showcaseMode = false;
                ui.QuitMatch();
                yield return new WaitForSecondsRealtime(0.5f);
            }

            // QuitMatch unloads the level in a fire-and-forget coroutine (and cancels any load or unload
            // in flight), so a level can be left loaded with LevelManager no longer tracking it. The next
            // match's FindObjectOfType<Level>() can then pick that orphan: players spawn on the old map and
            // the bridge dumps/streams the wrong geometry. Wait for the unload, then sweep any strays.
            float waitUntil = Time.realtimeSinceStartup + 3f;
            while (!string.IsNullOrEmpty(lm.currentScene) && Time.realtimeSinceStartup < waitUntil)
                yield return null;
            yield return UnloadStrayLevels(null);
            // the old match is gone: ticks from here on belong to the new one
            MatchId = matchId;

            // Lock single map if requested via LevelAsset.soloInPlaylist
            foreach (var la in lm.levelAssets)
            {
                if (la == null) continue;
                la.soloInPlaylist = false;
            }
            if (!string.IsNullOrEmpty(mapName))
            {
                // one scene name, or a comma-separated list: the game's playlist then shuffles just those
                var wanted = new HashSet<string>(mapName.Split(',').Select(x => x.Trim()).Where(x => x.Length > 0),
                                                 StringComparer.OrdinalIgnoreCase);
                foreach (var la in lm.levelAssets)
                {
                    if (la == null) continue;
                    string s = Path.GetFileNameWithoutExtension(la.path);
                    if (wanted.Contains(s))
                    {
                        la.soloInPlaylist = true;
                        Log.LogInfo($"Locked playlist to map: {s}");
                    }
                }
            }

            if (!Enum.TryParse<SettingsManager.BotDifficulty>(diffStr, ignoreCase: true, out var diff))
                diff = SettingsManager.BotDifficulty.medium;

            sm.showcaseMode = ShowcaseMatch;
            sm.teamMatch = false;
            sm.matchType = SettingsManager.MatchType.DeathMatch;
            sm.SelectVictoryCondition(VictoryIndex);
            sm.numBots = bots;
            sm.botDifficulty = diff;
            sm.matchScoreGoal = scoreGoal;
            if (SuddenDeathTime.HasValue) sm.MatchSettings.suddenDeathTime = SuddenDeathTime.Value;
            sm.MatchSettings.includeTutorial = false;
            sm.MatchSettings.availablePowerups = powerups ? Powerup.AllPowerups() : PowerupType.None;
            sm.MatchSettings.homingEnabled = homing;

            var lobby = ui.GetMenu(UIMenuBase.MenuType.Lobby) as UIMenuLobby;
            if (lobby != null)
            {
                lobby.ResetAllPlayers();
                if (humans > 0)
                {
                    // Show the real lobby: each human presses A/Jump on a controller to join, picks a
                    // character and readies up. Bots are added after (the lobby drops bots while nobody is
                    // selecting). Ticks/pong report game_state "Menu" + lobby_humans_ready meanwhile.
                    if (ui.GetCurrentMenu() != lobby) ui.PushMenu(lobby);
                    lobby.ResetAllPlayers();
                    // owned by this match id: an older routine still unwinding can't clear a newer wait
                    LobbyWaitMatchId = matchId;
                    LobbyWaitingForHumans = humans;
                    LobbyHumansReady = 0;
                    float giveUp = Time.realtimeSinceStartup + 300f;
                    while (Time.realtimeSinceStartup < giveUp && MatchId == matchId && LobbyWaitMatchId == matchId)
                    {
                        // A freshly booted game can still be bringing up its main menu when the lobby is
                        // pushed, which buries the lobby: keep putting it back on top until it shows.
                        if (ui.GetCurrentMenu() != lobby) ui.PushMenu(lobby);
                        // Pushing over a menu mid-transition can leave UI navigation switched off, and
                        // UILobbyPlayer ignores every key and button until it's back on.
                        else if (ui.eventSystem != null && !ui.eventSystem.sendNavigationEvents)
                            ui.eventSystem.sendNavigationEvents = true;
                        LobbyHumansReady = lobby.uiPlayers.Count(u => u.playerType == PlayerType.Human && u.readyState == UILobbyPlayer.ReadyState.Ready);
                        if (LobbyHumansReady >= humans) break;
                        yield return new WaitForSecondsRealtime(0.1f);
                    }
                    bool mine = LobbyWaitMatchId == matchId;  // false: stop_match or a newer match took over
                    if (mine)
                    {
                        LobbyWaitMatchId = -1;
                        LobbyWaitingForHumans = 0;
                    }
                    if (!mine || MatchId != matchId || LobbyHumansReady < humans)
                    {
                        Log.LogInfo("Lobby wait ended without the humans (stopped or timed out).");
                        yield break;
                    }
                }
                for (int i = 0; i < bots; i++)
                    lobby.AddBot(FindCharacterCell(lobby, characters != null && i < characters.Length ? characters[i] : null));

                ui.StartCoroutine(ui.WaitForMatchStartThenClose());
                ui.PopAllMenus();
            }
        }

        public static int LobbyWaitingForHumans;
        public static int LobbyWaitMatchId = -1;
        public static int LobbyHumansReady;

        static string NormCharName(string s) => new string((s ?? "").ToLowerInvariant().Where(char.IsLetterOrDigit).ToArray());

        // viewer/sim names that differ from the game's CharacterType names
        static readonly Dictionary<string, string> CharAliases = new Dictionary<string, string> {
            { "icecream", "paddlepop" }, { "popsicle", "paddlepop" }, { "fries", "chips" }, { "frenchfries", "chips" },
            { "bobatea", "bubbletea" }, { "boba", "bubbletea" }, { "jello", "jelly" },
        };

        /// <summary>Lobby grid cell for a character name (CharacterType, case/underscore-insensitive), or null.</summary>
        static UICharacterGridCell FindCharacterCell(UIMenuLobby lobby, string name)
        {
            if (string.IsNullOrEmpty(name) || lobby?.characterGridCells == null) return null;
            string want = NormCharName(name);
            if (CharAliases.TryGetValue(want, out var alias)) want = alias;
            var chars = Singleton<GameManager>.Instance?.characters;
            if (chars == null) return null;
            for (int i = 0; i < lobby.characterGridCells.Length && i < chars.Length; i++)
            {
                var cell = lobby.characterGridCells[i];
                if (chars[i] != null && NormCharName(chars[i].characterType.ToString()) == want
                    && cell.selectionState != UICharacterGridCell.SelectionState.Selected
                    && cell.lockState != UICharacterGridCell.LockState.Locked)
                    return cell;
            }
            Log.LogWarning($"Character '{name}' not available; using a random one.");
            return null;
        }

        /// <summary>Additively loaded level scenes (path "Assets/Scenes/Level*.unity"), in load order.</summary>
        public static List<Scene> LoadedLevelScenes()
        {
            var list = new List<Scene>();
            for (int i = 0; i < SceneManager.sceneCount; i++)
            {
                var sc = SceneManager.GetSceneAt(i);
                if (sc.isLoaded && sc.path != null && sc.path.StartsWith("Assets/Scenes/Level", StringComparison.OrdinalIgnoreCase))
                    list.Add(sc);
            }
            return list;
        }

        /// <summary>Unload every loaded level scene except keepPath (null = all).</summary>
        public static IEnumerator UnloadStrayLevels(string keepPath)
        {
            foreach (var sc in LoadedLevelScenes())
            {
                if (keepPath != null && sc.path == keepPath) continue;
                Log.LogWarning($"Unloading stray level scene left behind by the game: {sc.path}");
                var op = SceneManager.UnloadSceneAsync(sc);
                if (op != null) yield return op;
            }
        }

        public void SyncControlledComponents()
        {
            var gm = Singleton<GameManager>.Instance;
            if (gm == null) return;
            for (int i = 0; i < gm.players.Count; i++)
            {
                var p = gm.players[i];
                if (p == null) continue;
                bool controlled = ControlledSlots.Contains(i);

                var ai = p.GetComponent<PlayerAI>();
                if (ai != null)
                {
                    if (controlled && ai.enabled)
                    {
                        ai.StopAllCoroutines();
                        ai.enabled = false;
                    }
                    else if (!controlled && !ai.enabled)
                    {
                        ai.enabled = true;
                    }
                }
                var fsm = p.GetComponent<StateMachineRunner>();
                if (fsm != null) fsm.enabled = !controlled;

                var rw = p.GetComponent<RewiredController>();
                if (rw != null) rw.enabled = !controlled;
            }
        }

        internal void OnBeforePlayerInputUpdate(PlayerInput pi)
        {
            if (pi == null || pi.player == null) return;
            var gm = Singleton<GameManager>.Instance;
            if (gm == null) return;

            int slot = gm.players.IndexOf(pi.player);
            if (slot >= 0 && ControlledSlots.Contains(slot))
            {
                ApplyControlledInput(slot, pi);
            }

            // Record post-gate effective inputs matching PlayerInput.Update() gating:
            //   - !inputIsEnabled || Dead -> move=(0,0), no actions
            //   - Alive && inputIsEnabled -> full actions
            //   - !Dead && inputIsEnabled -> dash allowed (e.g. Falling save), move preserved
            // Latch/OR edge-triggered presses (dash, attack, throw_rel) across multiple Update()
            // frames until consumed by BridgeTickRunner.FixedUpdate().
            bool playing = gm.gameState == GameManager.GameState.Playing;
            bool enabled = playing && pi.inputIsEnabled;
            bool alive = pi.player.actorState == Actor.ActorState.Alive;
            bool notDead = pi.player.actorState != Actor.ActorState.Dead;

            StateSnapshot.LastConsumedInputs.TryGetValue(pi.player.playerID, out var prev);

            float effMx = (enabled && notDead) ? pi.inputMove.x : 0f;
            float effMy = (enabled && notDead) ? pi.inputMove.y : 0f;
            bool effDash = enabled && notDead && pi.inputDash;
            bool effAttack = enabled && alive && pi.inputAttack;
            bool effThrowRel = enabled && alive && pi.inputThrow && !pi.inputThrowIsBlocked;
            bool effThrowHeld = enabled && alive && pi.inputThrowHeld && !pi.inputThrowIsBlocked;

            StateSnapshot.LastConsumedInputs[pi.player.playerID] = new CapturedInput
            {
                move_x = effMx,
                move_y = effMy,
                dash = prev.dash || effDash,
                attack = prev.attack || effAttack,
                throw_rel = prev.throw_rel || effThrowRel,
                throw_held = effThrowHeld,
                dash_fired = prev.dash_fired,
                attack_fired = prev.attack_fired,
                throw_fired = prev.throw_fired
            };
        }

        private void ApplyControlledInput(int slot, PlayerInput pi)
        {
            if (!_lastApplied.TryGetValue(slot, out var act))
                act = new BotAction { slot = slot };

            bool gotNew = false;
            if (_actionQueues.TryGetValue(slot, out var q))
            {
                while (q.Count > 0 && q.Peek().applyTick <= CurrentTick)
                {
                    act = q.Dequeue();
                    gotNew = true;
                }
            }

            if (gotNew)
            {
                _lastApplied[slot] = act;
                _dashConsumed[slot] = false;
                _attackConsumed[slot] = false;
            }

            bool prevHeld = _prevThrowHeld.TryGetValue(slot, out var ph) && ph;
            bool throwRelease = prevHeld && !act.throwHeld;
            _prevThrowHeld[slot] = act.throwHeld;

            bool dashEdge = act.dash && !(_dashConsumed.TryGetValue(slot, out var dc) && dc);
            bool attackEdge = act.attack && !(_attackConsumed.TryGetValue(slot, out var ac) && ac);
            if (act.dash) _dashConsumed[slot] = true;
            if (act.attack) _attackConsumed[slot] = true;

            pi.inputMove = new Vector2(act.moveX, act.moveY);
            pi.inputDash = dashEdge;
            pi.inputAttack = attackEdge;
            pi.inputThrow = throwRelease;
            pi.inputThrowHeld = act.throwHeld;
            pi.inputWave = false;
        }

        internal void OnPostFixedUpdate()
        {
            ProcessCommands();
            ApplyCompetitiveSettings();

            var gm = Singleton<GameManager>.Instance;
            if (gm == null) return;

            var state = gm.gameState;
            if (state == GameManager.GameState.Playing && _lastGameState != GameManager.GameState.Playing)
            {
                CurrentTick = 0;
                _currentSceneName = GetActiveLevelName();
                if (!LevelMatchesCurrentScene())
                    Log.LogError($"Level mismatch: playing on {Singleton<LevelManager>.Instance.level.gameObject.scene.path} but current scene is {Singleton<LevelManager>.Instance.currentScene}");
                // A round's level can finish loading before the previous copy of the same map is
                // unloaded, leaving two of it in play (duplicate walls, switches and moving walls).
                // Keep only the scene that holds the Level the game is using.
                var lvl = Singleton<LevelManager>.Instance?.level;
                if (lvl != null)
                {
                    var keep = lvl.gameObject.scene;
                    foreach (var sc in LoadedLevelScenes())
                    {
                        if (sc.handle == keep.handle) continue;
                        Log.LogWarning($"Unloading duplicate level scene at round start: {sc.path}");
                        SceneManager.UnloadSceneAsync(sc);
                    }
                }
                SyncControlledComponents();
                foreach (int slot in ControlledSlots) ResetSlotQueues(slot);
                StateSnapshot.ResetTickState(Singleton<LevelManager>.Instance?.level);

                string dumped = MapDumper.DumpCurrentLevel(MapsDir);
                if (dumped != null) Log.LogInfo($"Auto-dumped map: {dumped}");

                if (RecordingEnabled)
                {
                    Recorder.StartRound(RecordingsDir, _currentSceneName, gm.roundNumber);
                    Log.LogInfo($"Recording started: {Recorder.CurrentFile}");
                }
            }
            else if (state != GameManager.GameState.Playing && _lastGameState == GameManager.GameState.Playing)
            {
                if (RecordingEnabled)
                {
                    Log.LogInfo($"Recording ended ({Recorder.TicksInRound} ticks)");
                    Recorder.StopRound();
                }
            }
            _lastGameState = state;

            if (state == GameManager.GameState.Playing)
            {
                string json = StateSnapshot.CaptureTickJson(CurrentTick, _currentSceneName);
                if (json != null)
                {
                    if (RecordingEnabled) Recorder.WriteTick(json);
                    Server.BroadcastTick(json);
                }
                CurrentTick++;
            }
        }

        public static string GetActiveLevelName()
        {
            var lm = Singleton<LevelManager>.Instance;
            if (lm != null)
            {
                // the scene the Level object in use lives in: what players really spawn on and collide with
                if (lm.level != null && !string.IsNullOrEmpty(lm.level.gameObject.scene.name))
                    return lm.level.gameObject.scene.name;
                int idx = lm.GetCurrentLevelIndex();
                if (idx >= 0 && idx < lm.levelAssets.Count && lm.levelAssets[idx] != null)
                    return Path.GetFileNameWithoutExtension(lm.levelAssets[idx].path);
                if (lm.level != null)
                    return lm.level.gameObject.scene.name;
            }
            return SceneManager.GetActiveScene().name;
        }
    }

    [DefaultExecutionOrder(1000)]
    public class BridgeTickRunner : MonoBehaviour
    {
        private void Update()
        {
            StateSnapshot.OnUpdateFrame();
            FullState.OnUpdate();
            Plugin.Instance?.ProcessCommands();
        }

        private void FixedUpdate()
        {
            Plugin.Instance?.OnPostFixedUpdate();
        }
    }

    internal static class Patches
    {
        [HarmonyPatch(typeof(PlayerInput), "Update")]
        [HarmonyPrefix]
        private static void PlayerInput_Update_Prefix(PlayerInput __instance)
        {
            Plugin.Instance?.OnBeforePlayerInputUpdate(__instance);
        }

        [HarmonyPatch(typeof(Player), "Dash")]
        [HarmonyPostfix]
        private static void Player_Dash_Postfix(Player __instance, bool __result)
        {
            if (__result && __instance != null)
                StateSnapshot.LatchActionFired(__instance.playerID, dash: true);
        }

        [HarmonyPatch(typeof(Player), "Attack")]
        [HarmonyPostfix]
        private static void Player_Attack_Postfix(Player __instance, bool __result)
        {
            if (__result && __instance != null)
            {
                StateSnapshot.LatchActionFired(__instance.playerID, attack: true);
                StateSnapshot.RecordAttackFired(__instance);
            }
        }

        [HarmonyPatch(typeof(Player), "ThrowDisc")]
        [HarmonyPrefix]
        private static void Player_ThrowDisc_Prefix(Player __instance)
        {
            StateSnapshot.ActiveThrowDiscCaller = __instance;
        }

        [HarmonyPatch(typeof(Player), "ThrowDisc")]
        [HarmonyPostfix]
        private static void Player_ThrowDisc_Postfix(Player __instance, bool __result)
        {
            StateSnapshot.ActiveThrowDiscCaller = null;
            if (__result && __instance != null)
                StateSnapshot.LatchActionFired(__instance.playerID, throwRel: true);
        }

        [HarmonyPatch(typeof(Disc), "Init", new Type[] { typeof(bool), typeof(bool), typeof(bool) })]
        [HarmonyPostfix]
        private static void Disc_Init_Postfix(Disc __instance, bool isDropped)
        {
            StateSnapshot.RecordDiscInit(__instance, isDropped);
        }

        [HarmonyPatch(typeof(Disc), "FixedUpdate")]
        [HarmonyPrefix]
        private static void Disc_FixedUpdate_Prefix(Disc __instance)
        {
            StateSnapshot.RecordDiscFixedStart(__instance);
        }

        [HarmonyPatch(typeof(Disc), "FixedUpdate")]
        [HarmonyPostfix]
        private static void Disc_FixedUpdate_Postfix(Disc __instance)
        {
            StateSnapshot.InDiscFixedUpdate = false;
            StateSnapshot.RecordDiscFixedStep(__instance);
        }

        [HarmonyPatch(typeof(Player), "Die", new Type[] { typeof(Actor.DeathType) })]
        [HarmonyPrefix]
        private static void Player_Die_Prefix(Player __instance, Actor.DeathType deathType)
        {
            StateSnapshot.RecordPlayerDie(__instance, deathType);
        }

        [HarmonyPatch(typeof(Player), "OnDamageColliderTriggered", new Type[] { typeof(Collider2D) })]
        [HarmonyPrefix]
        private static void Player_OnDamageColliderTriggered_Prefix(Player __instance, Collider2D collider)
        {
            StateSnapshot.RecordPlayerTrigger("dmg", __instance, collider);
        }

        [HarmonyPatch(typeof(Player), "OnMeleeColliderTriggered", new Type[] { typeof(Collider2D) })]
        [HarmonyPrefix]
        private static void Player_OnMeleeColliderTriggered_Prefix(Player __instance, Collider2D collider)
        {
            StateSnapshot.RecordPlayerTrigger("melee", __instance, collider);
        }

        [HarmonyPatch(typeof(Player), "OnDisarmColliderTriggered", new Type[] { typeof(Collider2D) })]
        [HarmonyPrefix]
        private static void Player_OnDisarmColliderTriggered_Prefix(Player __instance, Collider2D collider)
        {
            StateSnapshot.RecordPlayerTrigger("disarm", __instance, collider);
        }

        [HarmonyPatch(typeof(Player), "OnShieldColliderTriggered", new Type[] { typeof(Collider2D) })]
        [HarmonyPrefix]
        private static void Player_OnShieldColliderTriggered_Prefix(Player __instance, Collider2D collider)
        {
            StateSnapshot.RecordPlayerTrigger("shield", __instance, collider);
        }

        [HarmonyPatch(typeof(Player), "OnPickupColliderTriggered", new Type[] { typeof(Collider2D) })]
        [HarmonyPrefix]
        private static void Player_OnPickupColliderTriggered_Prefix(Player __instance, Collider2D collider)
        {
            StateSnapshot.RecordPlayerTrigger("pickup", __instance, collider);
        }

        [HarmonyPatch(typeof(Disc), "OnTriggerEnter2D", new Type[] { typeof(Collider2D) })]
        [HarmonyPrefix]
        private static void Disc_OnTriggerEnter2D_Prefix(Disc __instance, Collider2D collider)
        {
            StateSnapshot.RecordDiscTrigger(__instance, collider);
        }

        [HarmonyPatch(typeof(TimeKeeper), "SlowMoEffect")]
        [HarmonyPrefix]
        private static bool TimeKeeper_SlowMoEffect_Prefix(bool forceSlowMo)
        {
            if (Plugin.Instance != null && Plugin.Instance.CompetitiveMode && !forceSlowMo)
                return false;
            return true;
        }

        [HarmonyPatch(typeof(TimeKeeper), "FreezeFrame")]
        [HarmonyPrefix]
        private static bool TimeKeeper_FreezeFrame_Prefix()
        {
            if (Plugin.Instance != null && Plugin.Instance.CompetitiveMode)
                return false;
            return true;
        }
    }
}
