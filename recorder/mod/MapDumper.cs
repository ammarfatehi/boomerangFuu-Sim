using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace BfuBridge
{
    public static partial class MapDumper
    {
        public static string DumpCurrentLevel(string mapsDir)
        {
            var lm = Singleton<LevelManager>.Instance;
            if (lm == null || lm.level == null)
                return null;

            Level level = lm.level;
            // name the dump after the scene the Level object really lives in (an orphaned level left
            // loaded by a quit used to be dumped under the requested level's name)
            string sceneName = level.gameObject.scene.name;
            if (string.IsNullOrEmpty(sceneName) || sceneName == "GameScene")
            {
                int idx = lm.GetCurrentLevelIndex();
                if (idx >= 0 && idx < lm.levelAssets.Count)
                    sceneName = Path.GetFileNameWithoutExtension(lm.levelAssets[idx].path);
                else
                    sceneName = level.gameObject.scene.name;
            }
            if (string.IsNullOrEmpty(sceneName))
                sceneName = "unknown_level";

            int obstacleLayer = LayerMask.NameToLayer("Obstacle");
            int destructablesLayer = LayerMask.NameToLayer("Destructables");
            int wetFloorLayer = LayerMask.NameToLayer("WetFloor");
            int plantLayer = LayerMask.NameToLayer("Plant");
            int floorMask = lm.floorLayers.value;

            var obstacles = new List<object>();
            var floors = new List<object>();
            var wetFloors = new List<object>();
            var plants = new List<object>();

            Collider2D[] allColliders = level.GetComponentsInChildren<Collider2D>(includeInactive: false);
            foreach (var col in allColliders)
            {
                if (col == null || !col.enabled || !col.gameObject.activeInHierarchy)
                    continue;
                if (col == level.box)
                    continue;

                int layer = col.gameObject.layer;
                bool isObstacle = (layer == obstacleLayer || layer == destructablesLayer);
                bool isFloor = ((floorMask & (1 << layer)) != 0);
                bool isWet = (layer == wetFloorLayer);
                bool isPlant = (layer == plantLayer);

                if (!isObstacle && !isFloor && !isWet && !isPlant)
                    continue;

                var entry = SerializeCollider(col);
                if (entry == null)
                    continue;

                if (isObstacle) obstacles.Add(entry);
                if (isFloor) floors.Add(entry);
                if (isWet) wetFloors.Add(entry);
                if (isPlant) plants.Add(entry);
            }

            var playerSpawns = level.playerSpawnPoints
                .Where(t => t != null)
                .Select(t => new {
                    x = Round4(t.position.x),
                    y = Round4(t.position.y),
                    rot_z = Round4(t.eulerAngles.z)
                }).ToList();

            var discSpawns = level.discSpawnPoints
                .Where(t => t != null)
                .Select(t => new {
                    x = Round4(t.position.x),
                    y = Round4(t.position.y)
                }).ToList();

            object boundsObj = null;
            if (level.box != null)
            {
                var bt = level.box.transform;
                Vector3 wc = bt.TransformPoint(level.box.offset);
                boundsObj = new {
                    cx = Round4(wc.x),
                    cy = Round4(wc.y),
                    w = Round4(Mathf.Abs(level.box.size.x * bt.lossyScale.x)),
                    h = Round4(Mathf.Abs(level.box.size.y * bt.lossyScale.y)),
                    rot_z = Round4(bt.eulerAngles.z)
                };
            }

            // Moving walls, switches and teleportals: geometry + scene-authored data the sim needs
            // to move them (MovingObstacle.positions are localPositions of obstacleTransform).
            var fObsTransform = HarmonyLib.AccessTools.Field(typeof(MovingObstacle), "obstacleTransform");
            var movingObstacles = (level.allMovingObstacles ?? new MovingObstacle[0])
                .Where(m => m != null)
                .Select(m => {
                    var ot = (fObsTransform?.GetValue(m) as Transform) ?? m.transform;
                    var parent = ot.parent;
                    var col = ot.GetComponentInChildren<Collider2D>();
                    return new {
                        name = m.gameObject.name,
                        is_rotating = m.isRotatingObstacle,
                        rotating_clockwise = m.isRotatingClockwise,
                        rotating_dur = Round4(m.rotatingDur),
                        move_dur = Round4(m.moveDur),
                        pre_move_dur = Round4(m.preMoveDur),
                        spring_pause_dur = Round4(m.springPauseDur),
                        spring_wind_back_dur = Round4(m.springWindBackDur),
                        bounce_player = m.bouncePlayer,
                        local_positions = (m.positions ?? new Vector2[0]).Select(v => new[] { Round4(v.x), Round4(v.y) }).ToList(),
                        parent_pos = parent != null ? new[] { Round4(parent.position.x), Round4(parent.position.y) } : null,
                        parent_rot_z = parent != null ? Round4(parent.eulerAngles.z) : 0f,
                        start_pos = new[] { Round4(ot.position.x), Round4(ot.position.y) },
                        start_rot_z = Round4(ot.eulerAngles.z),
                        collider = col != null ? SerializeCollider(col) : null,
                        state = m.movementState.ToString()
                    };
                }).ToList();
            var switches = (level.allSwitches ?? new Switch[0])
                .Where(sw => sw != null)
                .Select(sw => {
                    var col = sw.GetComponentInChildren<Collider2D>();
                    return new {
                        name = sw.gameObject.name,
                        pos = new[] { Round4(sw.transform.position.x), Round4(sw.transform.position.y) },
                        cooldown_dur = Round4(sw.cooldownDur),
                        one_shot = sw.oneShotOnly,
                        targets = (sw.movingObstacles ?? new MovingObstacle[0]).Where(m => m != null).Select(m => m.gameObject.name).ToList(),
                        collider = col != null ? SerializeCollider(col) : null
                    };
                }).ToList();
            var teleportals = (level.allTeleportals ?? new Teleportal[0])
                .Where(tp => tp != null)
                .Select(tp => {
                    var box = tp.GetComponent<BoxCollider2D>();
                    return new {
                        name = tp.gameObject.name,
                        exit = tp.exit != null ? tp.exit.gameObject.name : null,
                        thickness = Round4(tp.thickness),
                        collider = box != null ? SerializeCollider(box) : null
                    };
                }).ToList();

            var mapData = new {
                schema_version = 2,
                scene = sceneName,
                level_index = lm.GetCurrentLevelIndex(),
                fixed_dt = Time.fixedDeltaTime,
                allow_oob = level.allowPlayersOutOfBounds,
                destroy_discs_oob = level.destroyDiscsOOB,
                is_falling_apart = level.isFallingApart,
                is_cloud_level = level.isCloudLevel,
                is_dark_level = level.isDarkLevel,
                player_starting_discs = level.playerStartingDiscs,
                bounds = boundsObj,
                specials = new {
                    moving_obstacles = level.allMovingObstacles?.Length ?? 0,
                    moving_floors = level.allMovingFloors?.Length ?? 0,
                    falling_floors = level.allFallingFloors?.Length ?? 0,
                    teleportals = level.allTeleportals?.Length ?? 0,
                    manholes = level.allManholes?.Length ?? 0,
                    switches = level.allSwitches?.Length ?? 0,
                    interactive_obstacles = level.allInteractiveObstacles?.Count ?? 0,
                    foliage_patches = level.allFoliagePatches?.Length ?? 0
                },
                player_spawns = playerSpawns,
                disc_spawns = discSpawns,
                obstacles = obstacles,
                floors = floors,
                wet_floors = wetFloors,
                plants = plants,
                moving_obstacles = movingObstacles,
                switches = switches,
                teleportals = teleportals
            };

            Directory.CreateDirectory(mapsDir);
            string outPath = Path.Combine(mapsDir, sceneName + ".json");
            File.WriteAllText(outPath, JsonConvert.SerializeObject(mapData, Formatting.Indented));
            File.WriteAllText(Path.Combine(mapsDir, sceneName + ".full.json"), DumpFull(level, sceneName).ToString(Formatting.None));
            return outPath;
        }

        private static object SerializeCollider(Collider2D col)
        {
            Transform t = col.transform;
            string tag = col.tag;
            string layerName = LayerMask.LayerToName(col.gameObject.layer);
            bool isMoving = col.CompareTag("MovingObstacle") || col.CompareTag("MovingFloor");
            bool isInteractive = col.CompareTag("InteractiveObstacle") || col.GetComponent<InteractiveObstacle>() != null;
            bool isOob = col.CompareTag("OOB");
            bool isTrigger = col.isTrigger;

            if (col is BoxCollider2D box)
            {
                // Transform all 4 local corners through full 3D TransformPoint so 3D X/Y rotations,
                // negative scales, and parent scale+rotation compositions are exact in world XY.
                float hw = box.size.x * 0.5f;
                float hh = box.size.y * 0.5f;
                Vector2 off = box.offset;
                Vector3 c0 = t.TransformPoint(new Vector3(off.x - hw, off.y - hh, 0f));
                Vector3 c1 = t.TransformPoint(new Vector3(off.x + hw, off.y - hh, 0f));
                Vector3 c2 = t.TransformPoint(new Vector3(off.x + hw, off.y + hh, 0f));
                Vector3 c3 = t.TransformPoint(new Vector3(off.x - hw, off.y + hh, 0f));

                Vector2 e1 = new Vector2(c1.x - c0.x, c1.y - c0.y);
                Vector2 e2 = new Vector2(c3.x - c0.x, c3.y - c0.y);
                float w = e1.magnitude;
                float h = e2.magnitude;
                float area = Mathf.Abs(e1.x * e2.y - e1.y * e2.x);
                if (area < 1e-6f || w < 1e-4f || h < 1e-4f)
                    return null; // Degenerate/collapsed in XY plane (e.g. 90-deg out-of-plane rotation)

                float orthoErr = Mathf.Abs(Vector2.Dot(e1, e2)) / (w * h);
                var corners = new List<float[]>(4)
                {
                    new[] { Round4(c0.x), Round4(c0.y) },
                    new[] { Round4(c1.x), Round4(c1.y) },
                    new[] { Round4(c2.x), Round4(c2.y) },
                    new[] { Round4(c3.x), Round4(c3.y) }
                };

                if (orthoErr > 1e-3f)
                {
                    // Sheared quad: preserve exact world corners as polygon
                    return new {
                        shape = "polygon",
                        name = col.gameObject.name,
                        layer = layerName,
                        tag = tag,
                        is_trigger = isTrigger,
                        is_moving = isMoving,
                        is_interactive = isInteractive,
                        is_oob = isOob,
                        pos_z = Round4(t.position.z),
                        paths = new List<List<float[]>> { corners }
                    };
                }

                float cx = 0.25f * (c0.x + c1.x + c2.x + c3.x);
                float cy = 0.25f * (c0.y + c1.y + c2.y + c3.y);
                float rotZ = Mathf.Atan2(e1.y, e1.x) * Mathf.Rad2Deg;
                return new {
                    shape = "box",
                    name = col.gameObject.name,
                    layer = layerName,
                    tag = tag,
                    is_trigger = isTrigger,
                    is_moving = isMoving,
                    is_interactive = isInteractive,
                    is_oob = isOob,
                    cx = Round4(cx),
                    cy = Round4(cy),
                    pos_z = Round4(t.position.z),
                    w = Round4(w),
                    h = Round4(h),
                    rot_z = Round4(rotZ),
                    corners = corners
                };
            }
            if (col is CircleCollider2D circle)
            {
                Vector3 center = t.TransformPoint(circle.offset);
                Vector3 ax = t.TransformVector(Vector3.right);
                Vector3 ay = t.TransformVector(Vector3.up);
                float sx = new Vector2(ax.x, ax.y).magnitude;
                float sy = new Vector2(ay.x, ay.y).magnitude;
                float r = circle.radius * Mathf.Max(sx, sy);
                if (r < 1e-4f) return null;
                return new {
                    shape = "circle",
                    name = col.gameObject.name,
                    layer = layerName,
                    tag = tag,
                    is_trigger = isTrigger,
                    is_moving = isMoving,
                    is_interactive = isInteractive,
                    is_oob = isOob,
                    cx = Round4(center.x),
                    cy = Round4(center.y),
                    pos_z = Round4(t.position.z),
                    r = Round4(r)
                };
            }
            if (col is PolygonCollider2D poly)
            {
                var paths = new List<List<float[]>>();
                for (int p = 0; p < poly.pathCount; p++)
                {
                    var pts = poly.GetPath(p);
                    var worldPts = new List<float[]>(pts.Length);
                    foreach (var pt in pts)
                    {
                        Vector3 wp = t.TransformPoint(pt + poly.offset);
                        worldPts.Add(new[] { Round4(wp.x), Round4(wp.y) });
                    }
                    paths.Add(worldPts);
                }
                return new {
                    shape = "polygon",
                    name = col.gameObject.name,
                    layer = layerName,
                    tag = tag,
                    is_trigger = isTrigger,
                    is_moving = isMoving,
                    is_interactive = isInteractive,
                    is_oob = isOob,
                    pos_z = Round4(t.position.z),
                    paths = paths
                };
            }
            return null;
        }

        private static float Round4(float v) => (float)Math.Round(v, 4);
    }
}
