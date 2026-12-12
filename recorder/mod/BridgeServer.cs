using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace BfuBridge
{
    public struct BotAction
    {
        public int slot;
        public int applyTick;
        public float moveX;
        public float moveY;
        public bool dash;
        public bool attack;
        public bool throwHeld;
    }

    public class BridgeServer : IDisposable
    {
        public class ClientConn
        {
            public TcpClient Tcp;
            public StreamWriter Writer;
            public bool Subscribed;
            public readonly object WriteLock = new object();
        }

        public struct IncomingCmd
        {
            public ClientConn Client;
            public JObject Json;
        }

        private TcpListener _listener;
        private Thread _acceptThread;
        private volatile bool _running;
        private readonly List<ClientConn> _clients = new List<ClientConn>();
        private readonly object _clientsLock = new object();

        public readonly ConcurrentQueue<IncomingCmd> CommandQueue = new ConcurrentQueue<IncomingCmd>();
        public int Port { get; private set; }

        public void Start(int port = 17777)
        {
            Port = port;
            _running = true;
            _listener = new TcpListener(IPAddress.Loopback, port);
            _listener.Start();
            _acceptThread = new Thread(AcceptLoop) { IsBackground = true, Name = "BfuBridgeAccept" };
            _acceptThread.Start();
        }

        private void AcceptLoop()
        {
            while (_running)
            {
                try
                {
                    TcpClient tcp = _listener.AcceptTcpClient();
                    tcp.NoDelay = true;
                    var stream = tcp.GetStream();
                    var conn = new ClientConn
                    {
                        Tcp = tcp,
                        Writer = new StreamWriter(stream, new UTF8Encoding(false)) { AutoFlush = true }
                    };
                    lock (_clientsLock) _clients.Add(conn);

                    var readerThread = new Thread(() => ReadLoop(conn, stream))
                    {
                        IsBackground = true,
                        Name = "BfuBridgeClient"
                    };
                    readerThread.Start();
                }
                catch
                {
                    if (!_running) break;
                    Thread.Sleep(50);
                }
            }
        }

        private void ReadLoop(ClientConn conn, NetworkStream stream)
        {
            try
            {
                using (var reader = new StreamReader(stream, Encoding.UTF8))
                {
                    string line;
                    while (_running && (line = reader.ReadLine()) != null)
                    {
                        line = line.Trim();
                        if (line.Length == 0) continue;
                        try
                        {
                            var obj = JObject.Parse(line);
                            CommandQueue.Enqueue(new IncomingCmd { Client = conn, Json = obj });
                        }
                        catch (Exception ex)
                        {
                            SendLine(conn, JsonConvert.SerializeObject(new { type = "error", error = ex.Message }));
                        }
                    }
                }
            }
            catch { }
            finally
            {
                lock (_clientsLock) _clients.Remove(conn);
                try { conn.Tcp.Close(); } catch { }
            }
        }

        public void SendLine(ClientConn conn, string line)
        {
            if (conn == null || conn.Writer == null) return;
            try
            {
                lock (conn.WriteLock)
                {
                    conn.Writer.WriteLine(line);
                }
            }
            catch
            {
                lock (_clientsLock) _clients.Remove(conn);
            }
        }

        public void BroadcastTick(string jsonLine)
        {
            List<ClientConn> subs = null;
            lock (_clientsLock)
            {
                for (int i = 0; i < _clients.Count; i++)
                {
                    if (_clients[i].Subscribed)
                    {
                        if (subs == null) subs = new List<ClientConn>();
                        subs.Add(_clients[i]);
                    }
                }
            }
            if (subs == null) return;
            for (int i = 0; i < subs.Count; i++)
            {
                SendLine(subs[i], jsonLine);
            }
        }

        public void Dispose()
        {
            _running = false;
            try { _listener?.Stop(); } catch { }
            lock (_clientsLock)
            {
                foreach (var c in _clients)
                {
                    try { c.Tcp.Close(); } catch { }
                }
                _clients.Clear();
            }
        }
    }
}
