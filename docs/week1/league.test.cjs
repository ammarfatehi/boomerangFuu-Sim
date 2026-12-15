const assert = require('node:assert/strict');
const {schedule,fixtures,standings,result} = require('./league.js');

for(let k=2;k<=64;k++){
  const days=schedule(k);
  assert.equal(days.length,k-1+k%2);
  const seen=new Set(), byes=[];
  for(const day of days){
    const entries=[];
    for(const {a,b} of day.matches){
      assert(a<b);
      seen.add(a+'-'+b);
      entries.push(a,b);
    }
    if(day.bye){entries.push(day.bye);byes.push(day.bye);}
    assert.equal(new Set(entries).size,k);
    assert.equal(entries.length,k);
  }
  assert.equal(seen.size,k*(k-1)/2);
  assert.equal(new Set(byes).size,k%2 ? k : 0);
  const games=fixtures(days,4294967295).slice(1);
  assert.equal(games.length,6*k*(k-1));
  for(let i=0;i<games.length;i+=2){
    const [d,a,b,g,map,seed,left,right]=games[i];
    assert.deepEqual(games[i+1],[d,a,b,g+1,map,seed,right,left]);
    assert.equal(seed,(Math.floor((g-1)/2)-1)>>>0);
    assert.equal(map,['rooms','enclosed','maze'][Math.floor((g-1)/4)]);
  }
}
assert.equal(result({x:'',y:''}),null);
for (const [x,y] of [['','2'],['9','4'],['-1','0'],['0','1.5']]) assert(result({x,y}).error);
for(let a=0;a<=12;a++)for(let b=0;b<=12-a;b++){
  const r=result({x:String(a),y:String(b)});
  assert.equal(r.draws,12-a-b);
  assert.equal(r.pa,a>b?3:a===b?1:0);
  assert.equal(r.pb,b>a?3:a===b?1:0);
}
function scored(k,values){
  const days=schedule(k);
  for(const d of days)for(const m of d.matches){
    const [x,y]=values[''+m.a+m.b];
    Object.assign(m,{x:String(x),y:String(y)});
  }
  return standings(k,days).rows;
}
const shared=scored(3,{12:[0,0],13:[5,1],23:[5,1]});
assert.deepEqual(shared.map(r=>r.rank),[1,1,3]);
const cycle=scored(3,{12:[8,4],13:[5,7],23:[7,5]});
assert.deepEqual(cycle.map(r=>r.id),[1,3,2]);
const head=scored(4,{12:[7,5],13:[7,5],14:[0,12],23:[12,0],24:[12,0],34:[6,6]});
assert.equal(head[0].id,1);
assert(head[0].diff < head[1].diff);
const wins=scored(3,{12:[6,6],13:[4,2],23:[7,5]});
assert.equal(wins[0].id,2);
console.log("All roster sizes 2–64, seat swaps, seeds, scoring and tiebreaks passed.");
