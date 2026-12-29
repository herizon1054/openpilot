import math
LAT0, LON0 = 25.05, 121.50
KX = 111320*math.cos(math.radians(LAT0)); KY = 110540
def ll(x,y): return LAT0 + y/KY, LON0 + x/KX
nodes={}; ways=[]; nid=[0]
def node(x,y,tags=None):
  key=(round(x,1),round(y,1))
  if key in nodes:
    if tags: nodes[key][1].update(tags)
    return nodes[key][0]
  nid[0]+=1; nodes[key]=(nid[0], dict(tags or {})); return nid[0]
def way(pts,tags):
  ways.append(([node(x,y) for x,y in pts],tags))
# main road (two-way secondary) with signals at 400 and 800, junction at 200
main=[(x,0) for x in range(0,1001,50)]
way(main[:9],{'highway':'secondary','name':'中山路'})       # 0..400
way(main[8:],{'highway':'secondary','name':'中山路'})       # 400..1000 (split at the signal)
node(400,0,{'highway':'traffic_signals'}); node(800,0,{'highway':'traffic_signals'})
way([(400,-300),(400,-100),(400,0),(400,100),(400,300)],{'highway':'secondary','name':'民生路'})
way([(800,-300),(800,0),(800,300)],{'highway':'tertiary','name':'南京路'})
way([(200,-200),(200,0),(200,200)],{'highway':'residential','name':'巷'})
# frontage road y=+25 with its own signal at 600
way([(x,25) for x in range(0,1001,50)],{'highway':'residential','name':'中山路側車道'})
node(600,25,{'highway':'traffic_signals'})
# elevated oneway eastbound at y=+6, bridge, no signals
way([(x,6) for x in range(0,1001,100)],{'highway':'trunk','name':'市民高架道路','oneway':'yes','bridge':'yes','layer':'1','maxspeed':'70'})
# divided roads crossing at (1500, 0): 敦化路 x=1500±8 (oneway each), 仁愛路 y=±8
way([(x,-8) for x in range(1100,1901,50)]+[(1508,-8)] and sorted([(x,-8) for x in list(range(1100,1901,50))+[1470,1492,1508,1530]]),{'highway':'primary','name':'仁愛路','oneway':'yes'})
way(sorted([(x,8) for x in list(range(1100,1901,50))+[1470,1492,1508,1530]],reverse=True),{'highway':'primary','name':'仁愛路','oneway':'yes'})
way(sorted([(1508,y) for y in list(range(-400,401,50))+[-8,8]]),{'highway':'primary','name':'敦化路','oneway':'yes'})
way(sorted([(1492,y) for y in list(range(-400,401,50))+[-8,8]],reverse=True),{'highway':'primary','name':'敦化路','oneway':'yes'})
node(1470,-8,{'highway':'traffic_signals','traffic_signals:direction':'forward'})
node(1530,8,{'highway':'traffic_signals','traffic_signals:direction':'forward'})
way([(2500,y) for y in range(-400,401,100)],{'highway':'tertiary','name':'平交道路'})
node(2500,0,{'railway':'level_crossing'})
out=['<?xml version="1.0" encoding="UTF-8"?>','<osm version="0.6" generator="t">']
for (x,y),(i,t) in nodes.items():
  la,lo=ll(x,y)
  if t:
    out.append(f'<node id="{i}" lat="{la:.7f}" lon="{lo:.7f}" version="1">'+''.join(f'<tag k="{k}" v="{v}"/>' for k,v in t.items())+'</node>')
  else: out.append(f'<node id="{i}" lat="{la:.7f}" lon="{lo:.7f}" version="1"/>')
for k,(ns,t) in enumerate(ways):
  out.append(f'<way id="{k+1}" version="1">'+''.join(f'<nd ref="{n}"/>' for n in ns)+''.join(f'<tag k="{a}" v="{b}"/>' for a,b in t.items())+'</way>')
out.append('</osm>')
open('t.osm','w').write('\n'.join(out))
print(len(nodes),len(ways))
