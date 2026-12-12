using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace BfuBridge
{
    public static class MapDumper
    {
        public static string DumpCurrentLevel(string mapsDir)
        {
            var lm = Singleton<LevelManager>.Instance;
            if (lm == null || lm.level == null)
                return null;

            Level level = lm.level;
            string sceneName = SceneManager.GetActiveScene().name;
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
                else if (isFloor) floors.Add(entry);
                else if (isWet) wetFloors.Add(entry);
                else if (isPlant) plants.Add(entry);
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

            var mapData = new {
                schema_version = 1,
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
                plants = plants
            };

            Directory.CreateDirectory(mapsDir);
            string outPath = Path.Combine(mapsDir, sceneName + ".json");
            File.WriteAllText(outPath, JsonConvert.SerializeObject(mapData, Formatting.Indented));
            return outPath;
        }

        private static object SerializeCollider(Collider2D col)
        {
            Transform t = col.transform;
            string tag = col.tag;
            string layerName = LayerMask.LayerToName(col.gameObject.layer);
            bool isMoving = col.CompareTag("MovingObstacle") || col.CompareTag("MovingFloor");
            bool isInteractive = col.CompareTag("InteractiveObstacle");
            bool isTrigger = col.isTrigger;

            if (col is BoxCollider2D box)
            {
                Vector3 center = t.TransformPoint(box.offset);
                float w = Mathf.Abs(box.size.x * t.lossyScale.x);
                float h = Mathf.Abs(box.size.y * t.lossyScale.y);
                return new {
                    shape = "box",
                    name = col.gameObject.name,
                    layer = layerName,
                    tag = tag,
                    is_trigger = isTrigger,
                    is_moving = isMoving,
                    is_interactive = isInteractive,
                    cx = Round4(center.x),
                    cy = Round4(center.y),
                    w = Round4(w),
                    h = Round4(h),
                    rot_z = Round4(t.eulerAngles.z)
                };
            }
            if (col is CircleCollider2D circle)
            {
                Vector3 center = t.TransformPoint(circle.offset);
                float r = circle.radius * Mathf.Max(Mathf.Abs(t.lossyScale.x), Mathf.Abs(t.lossyScale.y));
                return new {
                    shape = "circle",
                    name = col.gameObject.name,
                    layer = layerName,
                    tag = tag,
                    is_trigger = isTrigger,
                    is_moving = isMoving,
                    is_interactive = isInteractive,
                    cx = Round4(center.x),
                    cy = Round4(center.y),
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
                    paths = paths
                };
            }
            return null;
        }

        private static float Round4(float v) => (float)Math.Round(v, 4);
    }
}
