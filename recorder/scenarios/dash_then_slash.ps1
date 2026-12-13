# Scripted real-game test: dash right, then slash with the stick held left after a gap.
# Runs on the game PC against the BfuBridge TCP server (127.0.0.1:17777); writes a normal recording.
# Result (2026-12-12): slash follows the dash direction until the 0.55 s dash cooldown ends (canWalk=false), then the stick.
$log = "C:\Users\Public\claude_ds.log"; "" | Out-File $log
$c = New-Object Net.Sockets.TcpClient('127.0.0.1', 17777)
$s = $c.GetStream(); $w = New-Object IO.StreamWriter($s); $w.AutoFlush = $true; $r = New-Object IO.StreamReader($s); $s.ReadTimeout = 5000
function Send($j) { $w.WriteLine($j) }
function Recv() { try { $r.ReadLine() } catch { "timeout" } }
function Ping() { Send('{"cmd":"ping"}'); for ($k=0; $k -lt 20; $k++) { $l = Recv; if ($l -like '*pong*') { return ($l | ConvertFrom-Json) } } }
Send('{"cmd":"start_match","bots":2,"difficulty":"easy","map":"LevelRooms","record":true}'); Recv | Out-File -Append $log
for ($i=0; $i -lt 60; $i++) { Start-Sleep -m 500; $p = Ping; if ($p.game_state -eq 'Playing' -and $p.tick -gt 150) { break } }
"playing tick=$($p.tick) scene=$($p.scene)" | Out-File -Append $log
Send('{"cmd":"take_control","slots":[0,1],"delay_ticks":0}'); Recv | Out-File -Append $log
foreach ($gap in 12,20,30,36,40,60) {
  $p = Ping; $T = $p.tick + 15
  Send("{`"cmd`":`"action`",`"slot`":0,`"tick`":$T,`"delay_ticks`":0,`"move`":[1,0]}")
  Send("{`"cmd`":`"action`",`"slot`":0,`"tick`":$($T+20),`"delay_ticks`":0,`"move`":[1,0],`"dash`":true}")
  Send("{`"cmd`":`"action`",`"slot`":0,`"tick`":$($T+20+$gap-6),`"delay_ticks`":0,`"move`":[-1,0]}")
  Send("{`"cmd`":`"action`",`"slot`":0,`"tick`":$($T+20+$gap),`"delay_ticks`":0,`"move`":[-1,0],`"attack`":true}")
  Send("{`"cmd`":`"action`",`"slot`":0,`"tick`":$($T+20+$gap+40),`"delay_ticks`":0,`"move`":[-1,0]}")
  Send("{`"cmd`":`"action`",`"slot`":0,`"tick`":$($T+20+$gap+75),`"delay_ticks`":0,`"move`":[0,0]}")
  "trial gap=$gap round=$($p.round) dash_tick=$($T+20) slash_tick=$($T+20+$gap)" | Out-File -Append $log
  while ((Ping).tick -lt $T + 20 + $gap + 110) { Start-Sleep -m 200; $q = Ping; if ($q.round -ne $p.round) { "round changed" | Out-File -Append $log; break } }
}
$T = (Ping).tick
while ((Ping).tick -lt $T + 30) { Start-Sleep -m 500 }
Send('{"cmd":"release_control"}'); Recv | Out-File -Append $log
Send('{"cmd":"stop_match"}'); Recv | Out-File -Append $log
"done" | Out-File -Append $log
$c.Close()
