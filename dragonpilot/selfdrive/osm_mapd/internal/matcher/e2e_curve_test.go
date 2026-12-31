package matcher

import (
	"math"
	"testing"
)

// 照航向表（度，每 1 m）畫路徑；和 opview osm_mapd_port_test.dart 相同的案例
func hdgPath(h func(d float64) float64, length int) []pathSample {
	out := []pathSample{{lat: 24, lon: 121.5}}
	n, e := 0.0, 0.0
	for d := 1; d <= length; d++ {
		b := h(float64(d)-0.5) * math.Pi / 180
		n += math.Cos(b)
		e += math.Sin(b)
		out = append(out, pathSample{lat: 24 + n/111195, lon: 121.5 + e/(111195*math.Cos(24*math.Pi/180)), distM: float64(d)})
	}
	return out
}

func arc(start, radius, turn float64) func(float64) float64 { // 右彎
	return func(d float64) float64 {
		return math.Max(0, math.Min(turn, (d-start)/radius*180/math.Pi))
	}
}

func TestCurveChord(t *testing.T) {
	for kph, want := range map[float64]int{0: 10, 60: 10, 70: 10, 80: 30, 90: 50, 120: 50, math.NaN(): 10} {
		if g := curveChord(kph / 3.6); g != want {
			t.Fatalf("%v: %d", kph, g)
		}
	}
}

func TestSharpCurves(t *testing.T) {
	s := func(d float64) float64 { // S 彎，各 30°、半徑 120 m
		a := 30 * math.Pi / 180 * 120
		return math.Max(0, math.Min(30, (d-250)/120*180/math.Pi)) - math.Max(0, math.Min(30, (d-250-a)/120*180/math.Pi))
	}
	jog := func(d float64) float64 {
		if d >= 300 && d < 360 {
			return 55
		}
		return 37
	}
	for _, c := range []struct {
		name  string
		h     func(float64) float64
		chord int
		fast  bool
		want  bool
	}{
		{"直路", func(float64) float64 { return 0 }, 10, false, false},
		{"3° 折角", func(d float64) float64 { return map[bool]float64{true: 3}[d > 300] }, 10, false, false},
		{"半徑 100 m 轉 90°", arc(300, 100, 90), 10, false, true},
		{"半徑 300 m 不夠急", arc(300, 300, 60), 10, false, false},
		{"主線畫線折點", jog, 50, true, false},
		{"同一個折點，一般道路照算", jog, 50, false, true},
		{"70 km/h 以下不套折點過濾", jog, 10, true, true},
		{"主線真的彎", arc(300, 150, 20), 50, true, true},
		{"一般道路 S 彎", s, 50, false, true},
	} {
		if g := sharpCurves(resampledCurvatures(hdgPath(c.h, 800), c.chord), c.chord, c.fast); (len(g) > 0) != c.want {
			t.Errorf("%s: %+v", c.name, g)
		}
	}
	for _, chord := range []int{10, 30, 50} { // 圓弧量到的半徑不隨弦長變；右彎是負的
		g := sharpCurves(resampledCurvatures(hdgPath(arc(300, 100, 120), 800), chord), chord, false)
		mid := g[len(g)/2]
		if math.Abs(float64(mid.Curvature)+0.01) > 0.0005 || g[0].Distance < 240 || g[len(g)-1].Distance > 560 {
			t.Errorf("chord %d: %+v", chord, g)
		}
	}
}
