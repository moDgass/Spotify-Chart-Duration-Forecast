const test = require('node:test')
const assert = require('node:assert/strict')
const {ChartIndex, columns} = require('../src/spotify_forecast/assets/chart-reach.js')
const compare = (charts,id,when) => new ChartIndex(charts).compare(id,when)

test('export percentages and country comparisons agree with the display', () => {
  const index = new ChartIndex({us:chart('us',10,40), global:chart('global',10,90)})
  const row = index.csv('song',date,'us')
  assert.equal(row.length,columns.length)
  assert.deepEqual(row,[20,10,2,'us',1])
  assert.deepEqual(index.csv('song',date,'global'),[10,10,null,'us',1])
  assert.deepEqual(index.csv('song','2026-12-24','us'),[null,null,null,null,0])
})

const date = '2026-12-25'
function chart(market, streams, rest, day = date) {
  const track = Object.freeze({id:'song', streams})
  return Object.freeze({market, origin:day, rows:Object.freeze([track, {id:'other', streams:rest}])})
}

test('a smaller chart with fewer streams can have the highest share', () => {
  const data = Object.freeze({global:chart('global',100,900), us:chart('us',30,270), gb:chart('gb',20,80)})
  assert.deepEqual(compare(data,'song',date), {
    globalShare:0.1, otherDates:0,
    countries:[{market:'gb',share:0.2,multiple:2},{market:'us',share:0.1,multiple:1}]
  })
})

test('different chart dates never produce a global multiplier', () => {
  const result=compare({global:chart('global',10,20,'2026-12-24'),br:chart('br',20,30),
    au:chart('au',25,75,'2026-12-23')}, 'song',date)
  assert.deepEqual(result,{globalShare:null,otherDates:2,countries:[{market:'br',share:0.4,multiple:null}]})
})

test('IDs missing on one chart are unknown and the Global chart is never a country', () => {
  const global = chart('global',10,90)
  assert.deepEqual(compare({global},'song',date).countries, [])
  assert.deepEqual(compare({global},'missing',date),{globalShare:null,countries:[],otherDates:0})
  const local = {market:'ca',origin:date,rows:[{id:'unique',streams:100}]}
  assert.deepEqual(compare({global,ca:local},'unique',date).countries,[{market:'ca',share:1,multiple:null}])
})

test('deterministic ordering on ties and no partial denominators for corrupt rows', () => {
  const bad = {market:'gb',origin:date,rows:[{id:'song',streams:5},{id:'song',streams:5}]}
  const results = compare({us:chart('us',5,5),gb:bad,br:chart('br',12,12),fr:chart('fr',5,NaN),
    de:chart('de',30,-20),ca:chart('xx',100,2)},'song',date)
  assert.deepEqual(results.countries.map(r=>r.market),['br','us'])
})

test('the same ID on a new release has a fresh denominator', () => {
  const chartData=chart('mx',5,95)
  const rows = chartData.rows.map(r=>({...r}))
  rows[1].streams=45
  assert.equal(compare({mx:chartData},'song',date).countries[0].share,0.05)
  assert.equal(compare({mx:{...chartData,rows}},'song',date).countries[0].share,0.1)
})

const {summarize} = require('../src/spotify_forecast/assets/chart-reach.js')
test('apples-to-apples checks weight songs and separate release timing', () => {
  const early = {timing:'ahead',model:'full',n:3,exits:1,brier:.25,mae:10,baseline:30,coverage:1}
  const during = {...early,timing:'during',model:'live',n:1,mae:50,coverage:0,brier:1}
  const pooled = summarize([early,during])
  assert.equal(pooled.mae,20)
  assert.equal(pooled.coverage,.75)
  assert.equal(pooled.brier,.5)
  assert.equal(summarize([early,during],'ahead').streams,3)
  assert.equal(summarize([early,during],'all','live').mae,50)
  assert.equal(summarize([early,during],'late').brier,null)
})
test('exits still inform calibration and a missing stream target is never zero', () => {
  const d={n:0,exits:2,brier:.04,calibration:[[2,0,.4]]}
  const summary=summarize([d,d])
  assert.equal(summary.mae,null)
  assert.equal(summary.saving,null)
  assert.deepEqual(summary.bins[0],{n:4,stayed:0,expected:.8})
})

test('changing the horizon preserves the feed and rejects invalid ranges',()=>{
    const {horizon} = require('../src/spotify_forecast/assets/chart-reach.js')
    const original={prediction:10,low:8,high:11,retention:.9,week_prediction:12,week_low:6,week_high:14,week_presence:.6}
    const week=horizon([original],7)[0]
    assert.deepEqual([week.prediction,week.low,week.high,week.retention],[12,6,14,.6])
    assert.equal(horizon([original],1)[0].prediction,10)
    for(const week_low of [undefined,NaN,-5,13]) assert.throws(()=>horizon([{...original,week_low}],7))
})
