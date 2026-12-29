// dp1.0_crazy 新增：動態 E2E（OSM）「彎道」用的急彎點。
//
// 移植 opview-tw osm_curve.dart（OsmCurve.resampled、CurveDecider.sharpPoints / _isJog），門檻相同：
//
//	每 1 m 取點、前後各一個弦長三點算曲率；弦長 70 km/h 以下 10 m，90 km/h 以上 50 m，中間線性。
//	同方向、半徑 400 m 內連成一段，整段轉 6° 以上才算彎；彎裡半徑 200 m 以內的點是急彎點。
//	高速公路 / 快速道路主線、弦長加長時，前後延伸兩倍弦長淨轉角不到 6° = OSM 畫線折點，不算。
//
// 這裡只找彎；要不要切（側向 g、距離）在 lon_osm_e2e.py CurveDecider。
// 和 opview 不同：每 5 m 只送最急的一點（訊息小一點）；路徑用 osm_mapd 自己的接路規則。
package matcher

import (
	"math"

	"github.com/Candy0707/osm_mapd/internal/geo"
	"github.com/Candy0707/osm_mapd/internal/types"
)

const (
	curveProfileM  = 700
	curveChordM    = 10.0
	curveChordMaxM = 50.0
	curveCalcM     = curveProfileM + 60 // 最長弦長 + 10 m
	curveSigK      = 0.0025             // 半徑 400 m
	curveSharpK    = 1.0 / 200.0
	curveMinTurn   = 6.0 * math.Pi / 180
	curveJogMax    = 25.0 * math.Pi / 180
	curveBinM      = 5
)

func curveChord(speed float64) int {
	kph := speed * 3.6
	switch {
	case !(kph > 70): // 含 NaN
		return int(curveChordM)
	case kph >= 90:
		return int(curveChordMaxM)
	}
	return int(math.Round(curveChordM + (curveChordMaxM-curveChordM)*(kph-70)/20))
}

// resampledCurvatures 回傳前方每 1 m 的有號曲率（正 = 左彎）；量不到的頭尾是 0。
func resampledCurvatures(samples []pathSample, chord int) []float64 {
	path := samples[:0:0]
	for _, s := range samples {
		if len(path) == 0 || s.distM > path[len(path)-1].distM+0.2 {
			path = append(path, s)
		}
	}
	if len(path) < 2 {
		return nil
	}
	n := int(math.Min(path[len(path)-1].distM, curveCalcM)) + 1
	if n < 2*chord+1 {
		return nil
	}
	lat, lon := make([]float64, n), make([]float64, n)
	j := 0
	for i := range lat {
		d := float64(i)
		for j < len(path)-2 && path[j+1].distM < d {
			j++
		}
		a, b := path[j], path[j+1]
		t := math.Max(0, math.Min(1, (d-a.distM)/(b.distM-a.distM)))
		lat[i] = a.lat + (b.lat-a.lat)*t
		lon[i] = a.lon + (b.lon-a.lon)*t
	}
	k := make([]float64, n)
	for i := chord; i < n-chord; i++ {
		k[i] = float64(geo.SignedMengerCurvature(lat[i-chord], lon[i-chord], lat[i], lon[i], lat[i+chord], lon[i+chord]))
	}
	return k
}

func sharpCurves(k []float64, chord int, fastRoad bool) []types.E2ECurve {
	var out []types.E2ECurve
	for i := 0; i < len(k) && i <= curveProfileM; {
		if math.Abs(k[i]) < curveSigK {
			i++
			continue
		}
		j, turn := i, math.Abs(k[i])
		for j+1 < len(k) && math.Abs(k[j+1]) >= curveSigK && (k[j+1] > 0) == (k[i] > 0) {
			j++
			turn += math.Abs(k[j])
		}
		if turn >= curveMinTurn-1e-9 && !isDrawingJog(k, i, j, turn, chord, fastRoad) {
			bin := -1
			for p := i; p <= j && p <= curveProfileM; p++ {
				a := math.Abs(k[p])
				if a < curveSharpK {
					continue
				}
				if p/curveBinM != bin {
					bin = p / curveBinM
					out = append(out, types.E2ECurve{Distance: float32(p), Curvature: float32(k[p])})
				} else if last := &out[len(out)-1]; a > math.Abs(float64(last.Curvature)) {
					last.Distance, last.Curvature = float32(p), float32(k[p])
				}
			}
		}
		i = j + 1
	}
	return out
}

func isDrawingJog(k []float64, i, j int, turn float64, chord int, fastRoad bool) bool {
	if !fastRoad || chord <= int(curveChordM) || turn >= curveJogMax {
		return false
	}
	net := 0.0
	for p := max(0, i-2*chord); p <= min(len(k)-1, j+2*chord); p++ {
		net += k[p]
	}
	if k[i] < 0 {
		net = -net
	}
	return net < curveMinTurn
}

// fillE2ECurves 上下重疊分不出哪一層時不找（和 opview 相同，comma 端也不採用）。
func fillE2ECurves(match MatchResult, samples []pathSample, speed float64, out *types.LiveMapDataSP) {
	if match.Ambiguous {
		return
	}
	chord := curveChord(speed)
	fast := match.Way.Highway == "motorway" || match.Way.Highway == "trunk"
	out.E2E.Curves = sharpCurves(resampledCurvatures(samples, chord), chord, fast)
}
