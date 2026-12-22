using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Text;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Unity.Collections.LowLevel.Unsafe;
using UnityEngine;

namespace BfuBridge
{
    /// <summary>
    /// Records every plain field (numbers, bools, enums, vectors, references) of every gameplay object,
    /// each tick, as deltas: `round_*.fs.jsonl.gz` next to the normal recording. The normal recording
    /// lists chosen fields; anything it leaves out (timers of a mechanic nobody modelled yet, clocks,
    /// the RNG state) is here, so a sim mismatch is never "not recorded".
    ///
    /// Lines: {"t":"hdr",...} once, then per tick {"t":tick,"rng":[4 ints],"up":[[dt,unscaledDt,time,
    /// unscaledTime,interp,[per-slot raw inputs]],...],"gone":[ids],"d":{id:{field:value}}}.
    /// A field keeps its value until it appears again.
    /// </summary>
    public static unsafe class FullState
    {
        private enum Kind { F32, I32, Bool, U8, I64, F64, V2, V3, V4, Ref }

        private sealed class FieldPlan { public string name; public int offset; public int size; public Kind kind; public FieldInfo info; }

        private sealed class Tracked
        {
            public FieldPlan[] plan;
            public byte[] last;
            public bool fresh = true;
            public Transform tr;
            public Vector3 pos, scale;
            public Quaternion rot;
            public int parent = int.MinValue;
            public int layer = -1;
            public bool active;
            public Collider2D[] cols;
            public ulong colMask;
            public int seen;
        }

        private static readonly Dictionary<Type, FieldPlan[]> Plans = new Dictionary<Type, FieldPlan[]>();
        private static readonly Dictionary<int, Tracked> Objects = new Dictionary<int, Tracked>();
        private static readonly List<Component> LevelObjects = new List<Component>();
        private static StreamWriter _w;
        private static readonly StringBuilder Sb = new StringBuilder(1 << 16);
        private static readonly StringBuilder Upd = new StringBuilder(4096);
        private static int _stamp;
        private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

        // Level scripts that are only visual: not tracked, and left out of the map dump.
        private static readonly HashSet<string> Visual = new HashSet<string> {
            "Decal", "DecalManager", "Billboard", "BillboardUI", "ScrollingUV", "PFXColor", "CameraMagnet",
            "AnimatorAudio", "Debris3D", "TextureTiling", "IgnoreParentRotation", "PolygonLightFlicker",
            "Blink", "Camera3DTarget", "UIRotateContinuous", "RecycleParticle", "DynamicRope"
        };

        public static bool IsGameScript(Component c) =>
            c is MonoBehaviour && c.GetType().Assembly == typeof(Player).Assembly && !Visual.Contains(c.GetType().Name);

        // ------------------------------------------------------------------ field plans
        private static FieldPlan[] PlanFor(Type t)
        {
            if (Plans.TryGetValue(t, out var p)) return p;
            var list = new List<FieldPlan>();
            for (var c = t; c != null && c != typeof(MonoBehaviour) && c != typeof(object); c = c.BaseType)
            {
                foreach (var f in c.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
                {
                    var ft = f.FieldType;
                    if (ft.IsEnum) ft = Enum.GetUnderlyingType(ft);
                    Kind k; int size;
                    if (ft == typeof(float)) { k = Kind.F32; size = 4; }
                    else if (ft == typeof(int) || ft == typeof(uint)) { k = Kind.I32; size = 4; }
                    else if (ft == typeof(bool)) { k = Kind.Bool; size = 1; }
                    else if (ft == typeof(byte)) { k = Kind.U8; size = 1; }
                    else if (ft == typeof(long)) { k = Kind.I64; size = 8; }
                    else if (ft == typeof(double)) { k = Kind.F64; size = 8; }
                    else if (ft == typeof(Vector2)) { k = Kind.V2; size = 8; }
                    else if (ft == typeof(Vector3)) { k = Kind.V3; size = 12; }
                    else if (ft == typeof(Quaternion)) { k = Kind.V4; size = 16; }
                    else if (typeof(Component).IsAssignableFrom(ft) || ft == typeof(GameObject)) { k = Kind.Ref; size = IntPtr.Size; }
                    else continue;
                    string n = f.Name;
                    if (n.EndsWith("k__BackingField")) n = n.Substring(1, n.IndexOf('>') - 1);
                    list.Add(new FieldPlan { name = n, offset = UnsafeUtility.GetFieldOffset(f), size = size, kind = k, info = f });
                }
            }
            p = list.ToArray();
            Plans[t] = p;
            return p;
        }

        /// <summary>The raw reads must agree with reflection; checked for each new object.</summary>
        private static bool VerifyPlan(Component c, FieldPlan[] plan, byte* b)
        {
            foreach (var f in plan)
            {
                if (f.kind == Kind.F32 && !((float)f.info.GetValue(c)).Equals(*(float*)(b + f.offset))) return false;
                if (f.kind == Kind.Bool && ((bool)f.info.GetValue(c)) != (*(b + f.offset) != 0)) return false;
            }
            return true;
        }

        // ------------------------------------------------------------------ number formatting
        private static void Num(float v)
        {
            if (float.IsNaN(v) || float.IsInfinity(v)) Sb.Append("null");
            else if (v == 0f) Sb.Append('0');
            else Sb.Append(v.ToString("R", Inv));
        }

        private static void Vec(float* v, int n)
        {
            Sb.Append('[');
            for (int i = 0; i < n; i++) { if (i > 0) Sb.Append(','); Num(v[i]); }
            Sb.Append(']');
        }

        private static void Key(ref bool first, string k)
        {
            if (!first) Sb.Append(',');
            first = false;
            Sb.Append('"').Append(k).Append("\":");
        }

        // ------------------------------------------------------------------ round lifecycle
        public static void Start(string recordingPath, Level level)
        {
            Stop();
            Objects.Clear();
            LevelObjects.Clear();
            Upd.Clear();
            string path = recordingPath.Substring(0, recordingPath.Length - ".jsonl".Length) + ".fs.jsonl.gz";
            _w = new StreamWriter(new GZipStream(new FileStream(path, FileMode.Create), System.IO.Compression.CompressionLevel.Fastest));
            if (level != null)
                foreach (var c in level.GetComponentsInChildren<MonoBehaviour>(includeInactive: true))
                    if (c != null && IsGameScript(c)) LevelObjects.Add(c);
            var gm = Singleton<GameManager>.Instance;
            var ids = new JArray();
            foreach (var p in gm.players) ids.Add(p != null ? p.GetInstanceID() : 0);
            var hdr = new JObject
            {
                ["t"] = "hdr",
                ["scene"] = level != null ? level.gameObject.scene.name : null,
                ["players"] = ids,
                ["match_settings"] = MapDumper.Reflect(Singleton<SettingsManager>.Instance.MatchSettings, 1),
                ["settings"] = MapDumper.Reflect(Singleton<SettingsManager>.Instance, 0),
                ["level_manager"] = MapDumper.Reflect(Singleton<LevelManager>.Instance, 0),
                ["statics"] = new JObject
                {
                    ["Player"] = MapDumper.ReflectStatics(typeof(Player)),
                    ["Disc"] = MapDumper.ReflectStatics(typeof(Disc))
                }
            };
            _w.WriteLine(hdr.ToString(Formatting.None));
        }

        public static void Stop()
        {
            if (_w == null) return;
            _w.Flush();
            _w.Dispose();
            _w = null;
        }

        /// <summary>One entry per rendered frame: both clocks and the inputs each player holds.</summary>
        public static void OnUpdate()
        {
            if (_w == null || Upd.Length > 60000) return;
            if (Upd.Length > 0) Upd.Append(',');
            Upd.Append('[').Append(Time.deltaTime.ToString("R", Inv)).Append(',').Append(Time.unscaledDeltaTime.ToString("R", Inv))
               .Append(',').Append(Time.time.ToString("R", Inv)).Append(',').Append(Time.unscaledTime.ToString("R", Inv))
               .Append(',').Append(InterpolationController.InterpolationFactor.ToString("R", Inv)).Append(",[");
            var gm = Singleton<GameManager>.Instance;
            for (int i = 0; gm != null && i < gm.players.Count; i++)
            {
                if (i > 0) Upd.Append(',');
                var pi = gm.players[i] != null ? gm.players[i].playerInput : null;
                if (pi == null) { Upd.Append("null"); continue; }
                Upd.Append('[').Append(pi.inputMove.x.ToString("R", Inv)).Append(',').Append(pi.inputMove.y.ToString("R", Inv)).Append(',')
                   .Append((pi.inputDash ? 1 : 0) | (pi.inputAttack ? 2 : 0) | (pi.inputThrow ? 4 : 0) | (pi.inputThrowHeld ? 8 : 0) | (pi.inputIsEnabled ? 16 : 0)).Append(']');
            }
            Upd.Append("]]");
        }

        // ------------------------------------------------------------------ per tick
        public static void Capture(int tick)
        {
            if (_w == null) return;
            var gm = Singleton<GameManager>.Instance;
            _stamp++;
            Sb.Clear();
            var rng = UnityEngine.Random.state;
            int* r = (int*)&rng;
            Sb.Append("{\"t\":").Append(tick).Append(",\"rng\":[").Append(r[0]).Append(',').Append(r[1]).Append(',').Append(r[2]).Append(',').Append(r[3])
              .Append("],\"up\":[").Append(Upd).Append("],\"d\":{");
            Upd.Clear();
            bool first = true;
            One(gm, ref first);
            One(Singleton<LevelManager>.Instance, ref first);
            One(Singleton<TimeKeeper>.Instance, ref first);
            foreach (var p in gm.players)
            {
                if (p == null) continue;
                One(p, ref first);
                One(p.playerInput, ref first);
                One(p.interpolatedTransform, ref first);
            }
            foreach (var d in gm.activeDiscs) One(d, ref first);
            foreach (var d in gm.activeDecoys) One(d, ref first);
            foreach (var g in gm.spawnedPowerups) Scripts(g, ref first);
            foreach (var g in gm.activeExplosives) Scripts(g, ref first);
            foreach (var g in gm.activeFires) Scripts(g, ref first);
            foreach (var g in gm.activeSlimes) Scripts(g, ref first);
            for (int i = 0; i < LevelObjects.Count; i++) One(LevelObjects[i], ref first);
            Sb.Append('}');
            List<int> gone = null;
            foreach (var kv in Objects)
                if (kv.Value.seen != _stamp) (gone ?? (gone = new List<int>())).Add(kv.Key);
            if (gone != null)
            {
                Sb.Append(",\"gone\":[");
                for (int i = 0; i < gone.Count; i++) { if (i > 0) Sb.Append(','); Sb.Append(gone[i]); Objects.Remove(gone[i]); }
                Sb.Append(']');
            }
            Sb.Append('}');
            _w.WriteLine(Sb.ToString());
        }

        private static void Scripts(GameObject g, ref bool first)
        {
            if (g == null) return;
            foreach (var c in g.GetComponents<MonoBehaviour>()) if (c != null && IsGameScript(c)) One(c, ref first);
        }

        private static void One(Component c, ref bool firstObj)
        {
            if (c == null) return;
            int id = c.GetInstanceID();
            if (!Objects.TryGetValue(id, out var t))
            {
                t = new Tracked { tr = c.transform, plan = PlanFor(c.GetType()) };
                int n = 0;
                foreach (var f in t.plan) n += f.size;
                t.last = new byte[n + 1];
                t.cols = c.GetComponentsInChildren<Collider2D>(includeInactive: true);
                Objects[id] = t;
            }
            if (t.seen == _stamp) return;
            t.seen = _stamp;
            int mark = Sb.Length;
            if (!firstObj) Sb.Append(',');
            Sb.Append('"').Append(id).Append("\":{");
            bool first = true;
            if (t.fresh)
            {
                Key(ref first, "_cls"); Sb.Append(JsonConvert.ToString(c.GetType().Name));
                Key(ref first, "_name"); Sb.Append(JsonConvert.ToString(c.gameObject.name));
                Key(ref first, "_tr"); Sb.Append(t.tr.GetInstanceID());
                Key(ref first, "_cols"); Sb.Append('[');
                for (int i = 0; i < t.cols.Length; i++) { if (i > 0) Sb.Append(','); Sb.Append(t.cols[i].GetInstanceID()); }
                Sb.Append(']');
            }
            Vector3 pos = t.tr.position, sc = t.tr.lossyScale;
            Quaternion rot = t.tr.rotation;
            int par = t.tr.parent != null ? t.tr.parent.GetInstanceID() : 0;
            // Equals, not ==: Unity's == on vectors is approximate
            if (t.fresh || !pos.Equals(t.pos)) { Key(ref first, "_p"); Vec((float*)&pos, 3); t.pos = pos; }
            if (t.fresh || !rot.Equals(t.rot)) { Key(ref first, "_q"); Vec((float*)&rot, 4); t.rot = rot; }
            if (t.fresh || !sc.Equals(t.scale)) { Key(ref first, "_s"); Vec((float*)&sc, 3); t.scale = sc; }
            if (par != t.parent) { Key(ref first, "_par"); Sb.Append(par); t.parent = par; }
            int layer = c.gameObject.layer;
            if (layer != t.layer) { Key(ref first, "_layer"); Sb.Append(layer); t.layer = layer; }
            bool act = c.gameObject.activeInHierarchy;
            if (t.fresh || act != t.active) { Key(ref first, "_on"); Sb.Append(act ? 1 : 0); t.active = act; }
            ulong mask = 0;
            for (int i = 0; i < t.cols.Length && i < 64; i++)
                if (t.cols[i] != null && t.cols[i].enabled && t.cols[i].gameObject.activeInHierarchy) mask |= 1UL << i;
            if (t.fresh || mask != t.colMask) { Key(ref first, "_colOn"); Sb.Append(mask); t.colMask = mask; }

            byte* b = (byte*)UnsafeUtility.PinGCObjectAndGetAddress(c, out ulong h);
            try
            {
                if (t.fresh && !VerifyPlan(c, t.plan, b))
                {
                    Plugin.Log.LogError($"FullState: raw field offsets are wrong for {c.GetType().Name}; its fields are not recorded");
                    t.plan = new FieldPlan[0];
                }
                fixed (byte* last = t.last)
                {
                    byte* l = last;
                    foreach (var f in t.plan)
                    {
                        byte* v = b + f.offset;
                        if (t.fresh || UnsafeUtility.MemCmp(v, l, f.size) != 0)
                        {
                            Key(ref first, f.name);
                            switch (f.kind)
                            {
                                case Kind.F32: Num(*(float*)v); break;
                                case Kind.I32: Sb.Append(*(int*)v); break;
                                case Kind.Bool: Sb.Append(*v != 0 ? 1 : 0); break;
                                case Kind.U8: Sb.Append(*v); break;
                                case Kind.I64: Sb.Append(*(long*)v); break;
                                case Kind.F64: Sb.Append((*(double*)v).ToString("R", Inv)); break;
                                case Kind.V2: Vec((float*)v, 2); break;
                                case Kind.V3: Vec((float*)v, 3); break;
                                case Kind.V4: Vec((float*)v, 4); break;
                                case Kind.Ref:
                                    var o = f.info.GetValue(c) as UnityEngine.Object;
                                    Sb.Append(o != null ? o.GetInstanceID() : 0);
                                    break;
                            }
                            UnsafeUtility.MemCpy(l, v, f.size);
                        }
                        l += f.size;
                    }
                }
            }
            finally { UnsafeUtility.ReleaseGCObject(h); }
            t.fresh = false;
            if (first) { Sb.Length = mark; return; }  // nothing changed
            Sb.Append('}');
            firstObj = false;
        }
    }
}
