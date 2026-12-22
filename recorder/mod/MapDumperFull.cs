using System;
using System.Linq;
using System.Reflection;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace BfuBridge
{
    /// <summary>
    /// Full-precision level dump (`maps/{Scene}.full.json`, schema 3): every collider and gameplay script
    /// with all its fields, plus the transform tree, keyed by instance id, so moving parts can be rebuilt
    /// exactly. Also the reflection helpers the recorder uses for its header.
    /// </summary>
    public static partial class MapDumper
    {
        private const BindingFlags Declared = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;

        private static JArray V(params float[] v) => new JArray(v.Select(x => Num(x)).ToArray());

        private static JToken Num(float v) => float.IsNaN(v) || float.IsInfinity(v) ? JValue.CreateNull() : new JValue(v);

        public static JObject DumpFull(Level level, string scene)
        {
            var transforms = new JObject();
            void AddT(Transform t)
            {
                string id = t.GetInstanceID().ToString();
                if (transforms[id] != null) return;
                transforms[id] = new JObject
                {
                    ["name"] = t.name, ["parent"] = t.parent != null ? t.parent.GetInstanceID() : 0,
                    ["layer"] = LayerMask.LayerToName(t.gameObject.layer), ["tag"] = t.tag, ["on"] = t.gameObject.activeInHierarchy,
                    ["p"] = V(t.position.x, t.position.y, t.position.z), ["q"] = V(t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w),
                    ["lp"] = V(t.localPosition.x, t.localPosition.y, t.localPosition.z),
                    ["lq"] = V(t.localRotation.x, t.localRotation.y, t.localRotation.z, t.localRotation.w),
                    ["ls"] = V(t.localScale.x, t.localScale.y, t.localScale.z)
                };
                if (t.parent != null) AddT(t.parent);
            }

            var cols = new JArray();
            foreach (var c in level.GetComponentsInChildren<Collider2D>(includeInactive: true))
            {
                if (c == null) continue;
                AddT(c.transform);
                var o = new JObject
                {
                    ["id"] = c.GetInstanceID(), ["tr"] = c.transform.GetInstanceID(), ["type"] = c.GetType().Name,
                    ["enabled"] = c.enabled, ["trigger"] = c.isTrigger, ["offset"] = V(c.offset.x, c.offset.y)
                };
                if (c is BoxCollider2D b) { o["size"] = V(b.size.x, b.size.y); o["edge_radius"] = b.edgeRadius; }
                else if (c is CircleCollider2D ci) o["radius"] = ci.radius;
                else if (c is CapsuleCollider2D cap) { o["size"] = V(cap.size.x, cap.size.y); o["direction"] = cap.direction.ToString(); }
                else if (c is PolygonCollider2D po)
                {
                    var paths = new JArray();
                    for (int i = 0; i < po.pathCount; i++) paths.Add(new JArray(po.GetPath(i).Select(p => V(p.x, p.y)).ToArray()));
                    o["paths"] = paths;
                }
                else if (c is EdgeCollider2D e) o["points"] = new JArray(e.points.Select(p => V(p.x, p.y)).ToArray());
                var shapes = Shapes(c);
                if (shapes != null) o["shapes"] = shapes;
                cols.Add(o);
            }

            var scripts = new JArray();
            foreach (var m in level.GetComponentsInChildren<MonoBehaviour>(includeInactive: true))
            {
                if (m == null || !FullState.IsGameScript(m)) continue;
                AddT(m.transform);
                scripts.Add(new JObject
                {
                    ["id"] = m.GetInstanceID(), ["tr"] = m.transform.GetInstanceID(), ["cls"] = m.GetType().Name,
                    ["enabled"] = m.enabled, ["f"] = Reflect(m, 1)
                });
            }
            return new JObject
            {
                ["schema_version"] = 3, ["scene"] = scene, ["fixed_dt"] = Time.fixedDeltaTime,
                ["level"] = Reflect(level, 1), ["level_manager"] = Reflect(Singleton<LevelManager>.Instance, 0),
                ["transforms"] = transforms, ["colliders"] = cols, ["scripts"] = scripts
            };
        }

        /// <summary>
        /// The convex shapes Box2D really collides with. Unity splits a concave outline itself and drops
        /// slivers, so these differ from the authored path by up to a few thousandths of a unit.
        /// Vertices are in the space of `m` (row-major 2x3, to world).
        /// </summary>
        private static JObject Shapes(Collider2D c)
        {
            var group = new PhysicsShapeGroup2D();
            if (!c.isActiveAndEnabled || c.GetShapes(group) == 0) return null;
            var list = new JArray();
            for (int i = 0; i < group.shapeCount; i++)
            {
                var s = group.GetShape(i);
                var v = new JArray();
                for (int k = 0; k < s.vertexCount; k++)
                {
                    var p = group.GetShapeVertex(i, k);
                    v.Add(V(p.x, p.y));
                }
                list.Add(new JObject { ["type"] = s.shapeType.ToString(), ["radius"] = Num(s.radius), ["v"] = v });
            }
            var m = group.localToWorldMatrix;
            return new JObject { ["m"] = V(m.m00, m.m01, m.m03, m.m10, m.m11, m.m13), ["list"] = list };
        }

        /// <summary>All instance fields as JSON: numbers, enums (by name), vectors, curves, references, arrays.</summary>
        public static JObject Reflect(object o, int depth)
        {
            var j = new JObject();
            if (o == null) return j;
            for (var t = o.GetType(); t != null && t != typeof(MonoBehaviour) && t != typeof(object); t = t.BaseType)
                foreach (var f in t.GetFields(Declared | BindingFlags.Instance))
                {
                    string n = f.Name.EndsWith("k__BackingField") ? f.Name.Substring(1, f.Name.IndexOf('>') - 1) : f.Name;
                    var v = Tok(f.GetValue(o), depth);
                    if (v != null) j[n] = v;
                }
            return j;
        }

        public static JObject ReflectStatics(Type t)
        {
            var j = new JObject();
            for (; t != null && t != typeof(MonoBehaviour) && t != typeof(object); t = t.BaseType)
                foreach (var f in t.GetFields(Declared | BindingFlags.Static))
                {
                    var v = Tok(f.GetValue(null), 0);
                    if (v != null) j[f.Name] = v;
                }
            return j;
        }

        private static JToken Tok(object v, int depth)
        {
            switch (v)
            {
                case null: return null;
                case float f: return Num(f);
                case int _: case uint _: case bool _: case double _: case long _: case byte _: case string _: return new JValue(v);
                case Enum e: return new JValue(e.ToString());
                case Vector2 a: return V(a.x, a.y);
                case Vector3 a: return V(a.x, a.y, a.z);
                case Quaternion a: return V(a.x, a.y, a.z, a.w);
                case Bounds a: return new JObject { ["c"] = V(a.center.x, a.center.y, a.center.z), ["s"] = V(a.size.x, a.size.y, a.size.z) };
                case LayerMask a: return new JValue(a.value);
                case AnimationCurve c:
                    return new JObject
                    {
                        ["curve"] = new JArray(c.keys.Select(k => new JArray(Num(k.time), Num(k.value), Num(k.inTangent), Num(k.outTangent),
                            Num(k.inWeight), Num(k.outWeight), k.weightedMode.ToString())).ToArray()),
                        ["pre"] = c.preWrapMode.ToString(), ["post"] = c.postWrapMode.ToString()
                    };
                case UnityEngine.Object u:
                    if (u == null) return null;
                    var r = new JObject { ["ref"] = u.GetInstanceID(), ["type"] = u.GetType().Name };
                    if (u is Component uc) r["tr"] = uc.transform.GetInstanceID();
                    else if (u is GameObject ug) r["tr"] = ug.transform.GetInstanceID();
                    return r;
            }
            if (depth <= 0) return null;
            if (v is System.Collections.IEnumerable en)
            {
                if (v is System.Collections.IDictionary) return null;
                var a = new JArray();
                foreach (var x in en)
                {
                    if (a.Count >= 512) break;
                    a.Add(Tok(x, depth) ?? JValue.CreateNull());
                }
                return a;
            }
            return v.GetType().Assembly == typeof(Player).Assembly && !(v is Delegate) ? Reflect(v, depth - 1) : null;
        }
    }
}
