"use strict";

// Circle method. A null pairing is a bye, never a scored result.
function schedule(k) {
  const ids = Array.from({length: k}, (_, i) => i + 1);
  if (k % 2) ids.push(null);
  const days = [];
  for (let d = 0; d < ids.length - 1; d++) {
    const day = {matches: [], bye: null};
    for (let i = 0; i < ids.length / 2; i++) {
      const a = ids[i], b = ids[ids.length - 1 - i];
      if (!a || !b) day.bye = a || b;
      else day.matches.push({a: Math.min(a,b), b: Math.max(a,b), x: "", y: ""});
    }
    days.push(day);
    ids.splice(1, 0, ids.pop());
  }
  return days;
}

function result({x,y}) {
  if (x === "" && y === "") return null;
  if (![x,y].every(n => /^([0-9]|1[0-2])$/.test(n)) || +x + +y > 12) return {error:true};
  const diff = +x - +y;
  return {draws:12 - x - y, diff, pa:diff > 0 ? 3 : diff ? 0 : 1, pb:diff < 0 ? 3 : diff ? 0 : 1};
}

function standings(k, days) {
  const rows = Array.from({length:k}, (_,i) => ({
    id:i+1, pts:0, played:0, wins:0, draws:0, losses:0, diff:0, gameWins:0, mini:0
  }));
  const played = [];
  function record(row, score, delta, wins) {
    row.pts += score;
    row.played++;
    row[score === 3 ? "wins" : score === 1 ? "draws" : "losses"]++;
    row.diff += delta;
    row.gameWins += wins;
  }
  for (const day of days) for (const match of day.matches) {
    const r = result(match);
    if (!r || r.error) continue;
    const a = rows[match.a-1], b = rows[match.b-1];
    record(a,r.pa,r.diff,+match.x);
    record(b,r.pb,-r.diff,+match.y);
    played.push({a,b,r});
  }
  if (played.length === k*(k-1)/2) {
    for (const {a,b,r} of played) if (a.pts === b.pts) {
      a.mini += r.pa;
      b.mini += r.pb;
    }
  }
  const compare = (a,b) => b.pts-a.pts || b.mini-a.mini || b.diff-a.diff || b.gameWins-a.gameWins;
  rows.sort((a,b) => compare(a,b) || a.id-b.id);
  rows.forEach((r,i) => r.rank = i && !compare(rows[i-1],r) ? rows[i-1].rank : i+1);
  return {rows,count:played.length};
}

function fixtures(days,base) {
  const output = [["matchday","entry_a","entry_b","game","arena","seed","seat_0","seat_1"]];
  days.forEach((day,i) => {
    for (const {a,b} of day.matches) for (let g=0; g<12; g++) {
      const arena = ["rooms","enclosed","maze"][Math.floor(g/4)];
      output.push([i+1,a,b,g+1,arena,(base+Math.floor(g/2))>>>0,g%2 ? b : a,g%2 ? a : b]);
    }
  });
  return output;
}

function wiki() {
  const $ = id => document.getElementById(id);
  const sections = [...document.querySelectorAll("main > section")];
  const links = [...document.querySelectorAll("nav a")];
  function show() {
    const id = location.hash.slice(1);
    const current = sections.find(el => el.id === id) || sections[0];
    for (const page of sections) page.hidden = page !== current;
    for (const a of links) {
      if (a.hash === "#" + current.id) a.setAttribute("aria-current","page");
      else a.removeAttribute("aria-current");
    }
    const nav = document.querySelector("nav");
    const active = nav.querySelector("[aria-current]");
    if (nav.scrollWidth > nav.clientWidth)
      nav.scrollLeft += active.getBoundingClientRect().left - nav.getBoundingClientRect().left - 16;
    document.title = current.dataset.title + " · Week 1 Competition · Boomerang Fu";
    window.scrollTo(0,0);
    if (id) $("content").focus({preventScroll:true});
  }
  window.addEventListener("hashchange",show);
  // Route links without allowing native fragment scrolling to cover the heading.
  document.querySelectorAll('a[href^="#"]:not(.skip)').forEach(link => {
    link.addEventListener("click", e => {
      if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || e.button !== 0) return;
      e.preventDefault();
      if (link.dataset.open) document.querySelector('[data-map="' + link.dataset.open + '"]').click();
      if (location.hash !== link.hash) history.pushState(null, "", link.hash);
      show();
    });
  });
  document.querySelector(".skip").onclick = e => { e.preventDefault(); $("content").focus(); };
  show();
  const legends = {
    rooms:"Rooms · 62 solid walls · 2 water hazards",
    enclosed:"Enclosed · 32 solid walls · 2 breakable props",
    maze:"Maze · 62 solid walls including 3 moving walls · 4 switches · 2 portals"
  };
  document.querySelectorAll("[data-map]").forEach(btn => btn.onclick = () => {
    for (const x of document.querySelectorAll("[data-map]")) x.setAttribute("aria-pressed",x===btn);
    const map = btn.dataset.map;
    $("planMap").src = $("planMap").dataset[map] || "week1/" + map + ".svg";
    $("planMap").alt = btn.textContent + " arena geometry";
    $("legend").textContent = legends[map];
  });

  let k,base,days;
  function update() {
    const {rows,count} = standings(k,days);
    const total = k*(k-1)/2;
    const invalid = days.some(d => d.matches.some(m => result(m)?.error));
    $("progress").textContent = invalid ? "Enter both win counts. Their sum must be at most 12." :
      count+" of "+total+" series recorded · "+(count===total ? "Final ranking" : "Provisional ranking");
    $("scores").disabled = invalid;
    $("board").innerHTML = rows.map(r => '<tr><td>'+r.rank+'</td><td>#'+r.id+'</td><td>'+r.played+
      '</td><td>'+[r.wins,r.draws,r.losses].join("–")+'</td><td>'+r.diff+'</td><td><strong>'+r.pts+'</strong></td></tr>').join("");
  }
  function renderDay(i) {
    const day = days[i];
    $("day").value = String(i);
    $("previous").disabled = i === 0;
    $("following").disabled = i === days.length-1;
    $("bye").textContent = day.bye ? "Bye for #"+day.bye : "";
    $("pairs").replaceChildren();
    for (const match of day.matches) {
      const tr = $("pairs").insertRow();
      tr.insertCell().textContent = "#"+match.a+" vs #"+match.b;
      const fields = ["x","y"].map((key,j) => {
        const input = document.createElement("input");
        input.type = "text";
        input.inputMode = "numeric";
        input.maxLength = 2;
        input.placeholder = "–";
        input.autocomplete = "off";
        input.setAttribute("aria-label","Game wins for entrant "+(j ? match.b : match.a));
        input.value = match[key];
        input.oninput = () => {match[key]=input.value; renderScore(); update();};
        tr.insertCell().append(input);
        return input;
      });
      const draws = tr.insertCell(), pts = tr.insertCell();
      function renderScore() {
        const r = result(match);
        for (const field of fields) field.setAttribute("aria-invalid",String(!!r?.error));
        draws.textContent = r?.draws ?? "–";
        pts.textContent = r?.error ? "Check" : r ? r.pa+" / "+r.pb : "–";
      }
      renderScore();
    }
    update();
  }
  function build() {
    const n = $("count").valueAsNumber, s = $("seed").valueAsNumber;
    if (n === k && base === s) return;
    if (days?.some(d=>d.matches.some(m=>m.x || m.y)) && !confirm("Clear the results and build a new schedule?")) {
      $("count").value=k; $("seed").value=base; return;
    }
    k=n; base=s; days=schedule(k);
    $("totals").innerHTML = [[days.length,"Matchdays"],[k*(k-1)/2,"Series"],[6*k*(k-1),"Games"],[12*(k-1),"Games per entry"]]
      .map(([n,label])=>'<div><strong>'+n.toLocaleString("en-US")+'</strong>'+label+'</div>').join("");
    $("day").replaceChildren(...days.map((_,i)=>new Option((i+1)+" of "+days.length,String(i))));
    renderDay(0);
  }
  $("plan").onsubmit=e=>{e.preventDefault();build();};
  $("day").onchange=()=>renderDay(+$("day").value);
  $("previous").onclick=()=>renderDay(+$("day").value-1);
  $("following").onclick=()=>renderDay(+$("day").value+1);
  function csv(file,rows) {
    const blob = new Blob([rows.map(row=>row.join(",")).join("\r\n")+"\r\n"],{type:"text/csv"});
    const a=document.createElement("a");
    a.href=URL.createObjectURL(blob);
    a.download="week1-"+file+"-"+k+"-"+base+".csv";
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  }
  $("csv").onclick=()=>csv("games",fixtures(days,base));
  $("scores").onclick=()=>csv("results",[["matchday","entry_a","entry_b","wins_a","wins_b","draws","pts_a","pts_b"],
    ...days.flatMap((d,i)=>d.matches.map(m=>{
      const r=result(m);
      return [i+1,m.a,m.b,m.x,m.y,r?.draws??"",r?.pa??"",r?.pb??""];
    }))]);
  build();
}
if (typeof document !== "undefined") wiki();
if (typeof module !== "undefined") module.exports={schedule,fixtures,standings,result};
