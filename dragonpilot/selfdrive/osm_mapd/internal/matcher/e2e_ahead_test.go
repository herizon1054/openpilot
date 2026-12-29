// dp1.0_crazy 新增
package matcher

import (
	"testing"

	"github.com/Candy0707/osm_mapd/internal/tile"
	"github.com/Candy0707/osm_mapd/internal/types"
)

// 往北的直路：每 0.001 度（約 111 m）一個節點
func e2eWay(id int64, layer int8, ids []int64, lon float64) types.Way {
	w := types.Way{ID: id, Name: "測試路", Highway: "primary", Layer: layer}
	for i, n := range ids {
		w.Nodes = append(w.Nodes, types.Node{ID: n, Lat: 23.0 + float64(i)*0.001, Lon: lon})
	}
	return w
}

func e2eEval(brg float32, lat float64, ways []types.Way, feats []types.NodeFeature) types.LiveMapDataSP {
	rt := &tile.RoadTile{Ways: ways, Features: feats}
	rt.BuildIndexes()
	return NewEngine(fakeE2ESource{t: rt}).Evaluate(types.GPSLocationIns{HasFix: true, Fused: true, Latitude: lat, Longitude: 120.0,
		Speed: 15, BearingDeg: brg, PositionError: -1}, nil)
}

type fakeE2ESource struct {
	t    *tile.RoadTile
	cams []types.SpeedCamera
}

func (f fakeE2ESource) GetSurroundingTiles(_, _ float64) []*tile.RoadTile {
	return []*tile.RoadTile{f.t}
}
func (f fakeE2ESource) GetSurroundingCameras(_, _ float64) []types.SpeedCamera { return f.cams }

func TestE2ETargetsOrderKindAndID(t *testing.T) {
	w := e2eWay(1, 0, []int64{1, 2, 3, 4, 5}, 120.0)
	out := e2eEval(0, 23.0, []types.Way{w}, []types.NodeFeature{
		{NodeID: 3, Kind: types.FeatureLevelCrossing, Lat: 23.002, Lon: 120},
		{NodeID: 2, Kind: types.FeatureTrafficSignal, Lat: 23.001, Lon: 120},
		{NodeID: 5, Kind: types.FeatureTrafficSignal, Lat: 23.004, Lon: 120}, // 445 m，太遠
	})
	g := out.E2E.Targets
	if !out.E2E.Matched || out.E2E.Highway != "primary" || len(g) != 2 {
		t.Fatalf("%+v", out.E2E)
	}
	if g[0].ID != 2 || g[0].Kind != "signal" || g[0].Distance < 108 || g[0].Distance > 114 || g[1].ID != 3 || g[1].Kind != "rail" {
		t.Fatalf("%+v", g)
	}
}

func TestE2EDirection(t *testing.T) {
	w := e2eWay(1, 0, []int64{1, 2, 3}, 120.0)
	f := []types.NodeFeature{{NodeID: 2, Kind: types.FeatureTrafficSignal, Lat: 23.001, Lon: 120, Direction: "backward", WayIDs: []int64{1}}}
	if g := e2eEval(0, 23.0, []types.Way{w}, f).E2E.Targets; len(g) != 0 {
		t.Fatalf("往北不該看到 backward 號誌：%+v", g)
	}
	if g := e2eEval(180, 23.002, []types.Way{w}, f).E2E.Targets; len(g) != 1 {
		t.Fatalf("往南要看到 backward 號誌：%+v", g)
	}
}

func TestE2EAmbiguousSearchesEveryLayer(t *testing.T) {
	up := e2eWay(1, 1, []int64{1, 2, 3}, 120.0)
	down := e2eWay(2, 0, []int64{11, 12, 13}, 120.0001)
	out := e2eEval(0, 23.0, []types.Way{up, down}, []types.NodeFeature{{NodeID: 12, Kind: types.FeatureTrafficSignal, Lat: 23.001, Lon: 120.0001}})
	if !out.MapMatchAmbiguous || len(out.E2E.Targets) != 1 || out.E2E.Targets[0].ID != 12 {
		t.Fatalf("ambiguous=%v %+v", out.MapMatchAmbiguous, out.E2E)
	}
}

func TestE2EJunction(t *testing.T) {
	for hw, want := range map[string]int{"primary": 1, "motorway": 0, "motorway_link": 0} {
		w := e2eWay(1, 0, []int64{1, 2, 3}, 120.0)
		w.Highway = hw
		rt := &tile.RoadTile{Ways: []types.Way{w}, Junctions: map[int64]struct{}{2: {}}}
		rt.BuildIndexes()
		out := NewEngine(fakeE2ESource{t: rt}).Evaluate(types.GPSLocationIns{HasFix: true, Latitude: 23.0, Longitude: 120.0, Speed: 15, PositionError: -1}, nil)
		if len(out.E2E.Targets) != want || (want == 1 && out.E2E.Targets[0].Kind != "junction") {
			t.Fatalf("%s %+v", hw, out.E2E)
		}
	}
}

func TestE2ECamera(t *testing.T) {
	w := e2eWay(1, 0, []int64{1, 2, 3, 4, 5}, 120.0)
	w.MaxSpeedMPS = 50 / 3.6
	for _, c := range []struct {
		cam       types.SpeedCamera
		estimated bool
		limit     float32
		section   float32
	}{
		{types.SpeedCamera{ID: "a", SpeedLimitMPS: 60 / 3.6, BearingDeg: 0, Type: 1}, false, 60, 0},
		{types.SpeedCamera{ID: "b", BearingDeg: -1, Type: 1}, false, 50, 0}, // 沒標速限 → 道路速限
		{types.SpeedCamera{ID: "c", BearingDeg: -1, Type: 1}, true, 0, 0},   // 道路速限是推估的 → 不採用
		{types.SpeedCamera{ID: "d", SpeedLimitMPS: 60 / 3.6, BearingDeg: 0, Type: 2, SectionLenM: 3000}, false, 60, 3000},
	} {
		c.cam.Lat, c.cam.Lon = 23.002, 120.0
		w.MaxSpeedEstimated = c.estimated
		rt := &tile.RoadTile{Ways: []types.Way{w}}
		rt.BuildIndexes()
		g := NewEngine(fakeE2ESource{t: rt, cams: []types.SpeedCamera{c.cam}}).Evaluate(types.GPSLocationIns{HasFix: true, Latitude: 23.0,
			Longitude: 120.0, Speed: 15, PositionError: -1}, nil).E2E.Camera
		if g == nil || g.ID != c.cam.ID || g.Distance < 218 || g.Distance > 226 || g.LimitKph < c.limit-0.1 || g.LimitKph > c.limit+0.1 || g.SectionM != c.section || g.Fast {
			t.Fatalf("%s %+v", c.cam.ID, g)
		}
	}
}

// 分隔道路：測速點靠近北上側。沒標方向 → 兩側都要看到；有標方向 → 只有那一側；旁邊的側車道不算。
func TestE2ECameraDividedRoad(t *testing.T) {
	north, south, side := e2eWay(1, 0, []int64{1, 2, 3, 4, 5}, 120.0), e2eWay(2, 0, []int64{11, 12, 13, 14, 15}, 119.99985), e2eWay(3, 0, []int64{21, 22, 23, 24, 25}, 119.9997)
	north.Name, south.Name, side.Name = "台61線", "台61線", "側車道"
	north.Oneway, south.Oneway, side.Oneway = 1, -1, -1
	for _, c := range []struct {
		camBrg, brg float32
		lat, lon    float64
		want        bool
	}{
		{-1, 0, 23.0, 120.0, true}, {-1, 180, 23.004, 119.99985, true}, {-1, 180, 23.004, 119.9997, false},
		{0, 0, 23.0, 120.0, true}, {0, 180, 23.004, 119.99985, false},
	} {
		rt := &tile.RoadTile{Ways: []types.Way{north, south, side}}
		rt.BuildIndexes()
		cam := types.SpeedCamera{ID: "a", Lat: 23.002, Lon: 120.00003, SpeedLimitMPS: 20, BearingDeg: c.camBrg, Type: 1}
		g := NewEngine(fakeE2ESource{t: rt, cams: []types.SpeedCamera{cam}}).Evaluate(types.GPSLocationIns{HasFix: true, Latitude: c.lat,
			Longitude: c.lon, Speed: 15, BearingDeg: c.brg, PositionError: -1}, nil).E2E.Camera
		if (g != nil) != c.want {
			t.Fatalf("%+v → %+v", c, g)
		}
	}
}
