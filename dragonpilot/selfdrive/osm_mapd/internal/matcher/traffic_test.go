// Package matcher 單元測試：驗證即時路況事件、CMS 與 VD 的道路等級／編號過濾、橫向距離與前方距離上限，
// 確保平面道路不誤報國道事件／看板／車流，且合法同路同向事件與設備不漏報。
// Author: Candy
package matcher

import (
	"math"
	"testing"

	"github.com/Candy0707/osm_mapd/internal/types"
)

const (
	testBaseLat   = 22.7300
	testBaseLon   = 120.3000
	metersPerLat  = 111320.0
	metersPerLonK = 102680.0 // cos(22.73°) * 111320 ≈ 102680 m/deg
)

// offsetLatLon 從基準點往北 northM 公尺、往東 eastM 公尺換算經緯度。
func offsetLatLon(northM, eastM float64) (float64, float64) {
	return testBaseLat + northM/metersPerLat, testBaseLon + eastM/metersPerLonK
}

// buildStraightSamples 建立往正北延伸 0..maxDistM 公尺（每 50m 一點）的測試路徑。
func buildStraightSamples(maxDistM float64) []pathSample {
	var samples []pathSample
	for d := 0.0; d <= maxDistM; d += 50.0 {
		lat, lon := offsetLatLon(d, 0)
		samples = append(samples, pathSample{
			lat:     lat,
			lon:     lon,
			distM:   d,
			bearing: 0,
			wayID:   1,
		})
	}
	return samples
}

func TestTrafficIncidentNoFalsePositiveOnSurfaceRoad(t *testing.T) {
	e := &Engine{}
	samples := buildStraightSamples(1500)
	surfaceWay := &types.Way{ID: 1, Name: "民族一路", Highway: "primary"}

	incLat, incLon := offsetLatLon(300, 20) // 平行國道僅距 20m

	cases := []struct {
		name string
		inc  types.TrafficIncident
	}{
		{
			name: "1968_LiveEvents_國道事件不應誤報於平面",
			inc: types.TrafficIncident{
				Source:      "tw_freeway_1968",
				Category:    "交通障礙",
				RoadName:    "國道1號 北向",
				Description: "掉落物",
				Lat:         incLat,
				Lon:         incLon,
			},
		},
		{
			name: "1968_1min_國道事件不應誤報於平面",
			inc: types.TrafficIncident{
				Source:      "tw_freeway_1968_1min",
				Category:    "事故",
				RoadName:    "國道1號 北向",
				Description: "占用外線",
				FreewayID:   "1",
				DirectionID: 4,
				Lat:         incLat,
				Lon:         incLon,
			},
		},
		{
			name: "PBS_標註國道之事件不應誤報於平面",
			inc: types.TrafficIncident{
				Source:      "tw_pbs",
				Category:    "阻塞",
				RoadName:    "國道1號 北向",
				Description: "車多",
				Lat:         incLat,
				Lon:         incLon,
			},
		},
		{
			name: "PBS_標註快速公路之事件不應誤報於平面",
			inc: types.TrafficIncident{
				Source:      "tw_pbs",
				Category:    "施工",
				RoadName:    "台88線 快速公路 東向",
				Description: "路面施工",
				Lat:         incLat,
				Lon:         incLon,
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var out types.LiveMapDataSP
			e.findUpcomingTrafficIncident(samples, []types.TrafficIncident{tc.inc}, surfaceWay, 0, &out)
			if out.TrafficIncidentAheadValid {
				t.Fatalf("平面道路不應觸發國道/快速公路事件，但實際觸發：%.1fm %s (%s)",
					out.TrafficIncidentAheadDistance, out.TrafficIncidentAheadType, out.TrafficIncidentAheadDescription)
			}
		})
	}
}

func TestTrafficIncidentNoFalsePositiveCrossFreewayCorridorRangeAndDirection(t *testing.T) {
	e := &Engine{}
	samples := buildStraightSamples(1500)
	fwy1 := &types.Way{ID: 1, Name: "國道1號", Ref: "1", Highway: "motorway"}
	fwy3 := &types.Way{ID: 2, Name: "國道3號", Ref: "3", Highway: "motorway"}

	t.Run("國1事件不應誤報於國3", func(t *testing.T) {
		lat, lon := offsetLatLon(300, 25)
		inc := types.TrafficIncident{
			Source:      "tw_freeway_1968_1min",
			Category:    "交通障礙",
			RoadName:    "國道1號 北向",
			FreewayID:   "1",
			DirectionID: 4,
			Lat:         lat,
			Lon:         lon,
		}
		var out types.LiveMapDataSP
		e.findUpcomingTrafficIncident(samples, []types.TrafficIncident{inc}, fwy3, 0, &out)
		if out.TrafficIncidentAheadValid {
			t.Fatalf("國道3號不應觸發國道1號事件")
		}
	})

	t.Run("橫向超過45m不應觸發", func(t *testing.T) {
		lat, lon := offsetLatLon(300, 60)
		inc := types.TrafficIncident{
			Source:      "tw_freeway_1968",
			Category:    "交通障礙",
			RoadName:    "國道1號 北向",
			Description: "側車道事件",
			Lat:         lat,
			Lon:         lon,
		}
		var out types.LiveMapDataSP
		e.findUpcomingTrafficIncident(samples, []types.TrafficIncident{inc}, fwy1, 0, &out)
		if out.TrafficIncidentAheadValid {
			t.Fatalf("橫向 60m (>45m) 不應觸發事件")
		}
	})

	t.Run("前方超過1200m不應觸發", func(t *testing.T) {
		lat, lon := offsetLatLon(1300, 10)
		inc := types.TrafficIncident{
			Source:      "tw_freeway_1968",
			Category:    "事故",
			RoadName:    "國道1號 北向",
			Description: "遠方事故",
			Lat:         lat,
			Lon:         lon,
		}
		var out types.LiveMapDataSP
		e.findUpcomingTrafficIncident(samples, []types.TrafficIncident{inc}, fwy1, 0, &out)
		if out.TrafficIncidentAheadValid {
			t.Fatalf("前方 1300m (>1200m) 不應觸發事件")
		}
	})

	t.Run("對向事件不應觸發", func(t *testing.T) {
		lat, lon := offsetLatLon(300, 10)
		inc := types.TrafficIncident{
			Source:      "tw_freeway_1968_1min",
			Category:    "事故",
			RoadName:    "國道1號 南向",
			FreewayID:   "1",
			DirectionID: 3, // 南向（與行進北向 0° 相反）
			Lat:         lat,
			Lon:         lon,
		}
		var out types.LiveMapDataSP
		e.findUpcomingTrafficIncident(samples, []types.TrafficIncident{inc}, fwy1, 0, &out)
		if out.TrafficIncidentAheadValid {
			t.Fatalf("對向（南向）事件不應於北向行駛時觸發")
		}
	})

	t.Run("無座標且尚未內插出里程樁座標之事件不應整路亮燈", func(t *testing.T) {
		inc := types.TrafficIncident{
			Source:       "tw_freeway_1968_1min",
			Category:     "機動開放路肩事件",
			RoadName:     "國道1號 南向",
			FreewayID:    "1",
			DirectionID:  3,
			FromMilepost: 91590,
		}
		var out types.LiveMapDataSP
		e.findUpcomingTrafficIncident(samples, []types.TrafficIncident{inc}, fwy1, 180, &out)
		if out.TrafficIncidentAheadValid {
			t.Fatalf("無座標事件不應沿整條國道持續觸發")
		}
	})
}

func TestTrafficIncidentNoFalseNegative(t *testing.T) {
	e := &Engine{}
	samples := buildStraightSamples(1500)
	fwy1 := &types.Way{ID: 1, Name: "國道1號", Ref: "1", Highway: "motorway"}
	ramp := &types.Way{ID: 2, Name: "", Highway: "motorway_link"}
	exp61 := &types.Way{ID: 3, Name: "台61線", Ref: "61", Highway: "trunk"}
	surface := &types.Way{ID: 4, Name: "中正路", Highway: "primary"}

	cases := []struct {
		name     string
		way      *types.Way
		inc      types.TrafficIncident
		wantDist float32
		tolM     float64
	}{
		{
			name: "國1主線命中_LiveEvents",
			way:  fwy1,
			inc: func() types.TrafficIncident {
				lat, lon := offsetLatLon(300, 10)
				return types.TrafficIncident{
					Source:      "tw_freeway_1968",
					Category:    "交通障礙",
					RoadName:    "國道1號 北向",
					Description: "散落物",
					Lat:         lat,
					Lon:         lon,
				}
			}(),
			wantDist: 300,
			tolM:     3.0,
		},
		{
			name: "國1主線命中_1min帶座標與方向",
			way:  fwy1,
			inc: func() types.TrafficIncident {
				lat, lon := offsetLatLon(400, 20)
				return types.TrafficIncident{
					Source:      "tw_freeway_1968_1min",
					Category:    "事故",
					RoadName:    "國道1號 北向",
					Description: "兩車擦撞",
					FreewayID:   "1",
					DirectionID: 4,
					Lat:         lat,
					Lon:         lon,
				}
			}(),
			wantDist: 400,
			tolM:     3.0,
		},
		{
			name: "國1邊界內命中_1150m_40m",
			way:  fwy1,
			inc: func() types.TrafficIncident {
				lat, lon := offsetLatLon(1150, 40)
				return types.TrafficIncident{
					Source:      "tw_freeway_1968",
					Category:    "施工",
					RoadName:    "國道1號 北向",
					Description: "邊界內施工",
					Lat:         lat,
					Lon:         lon,
				}
			}(),
			wantDist: 1150,
			tolM:     3.0,
		},
		{
			name: "國道匝道命中_motorway_link",
			way:  ramp,
			inc: func() types.TrafficIncident {
				lat, lon := offsetLatLon(200, 15)
				return types.TrafficIncident{
					Source:      "tw_freeway_1968_1min",
					Category:    "壅塞",
					RoadName:    "國道1號 北向",
					FreewayID:   "1",
					DirectionID: 4,
					Lat:         lat,
					Lon:         lon,
				}
			}(),
			wantDist: 200,
			tolM:     3.0,
		},
		{
			name: "快速道路命中_台61線",
			way:  exp61,
			inc: func() types.TrafficIncident {
				lat, lon := offsetLatLon(350, 12)
				return types.TrafficIncident{
					Source:       "tw_freeway_1968_1min",
					Category:     "交通障礙",
					RoadName:     "台61線 北向",
					ExpresswayID: "61",
					DirectionID:  4,
					Lat:          lat,
					Lon:          lon,
				}
			}(),
			wantDist: 350,
			tolM:     3.0,
		},
		{
			name: "平面道路命中_警廣一般道路事件",
			way:  surface,
			inc: func() types.TrafficIncident {
				lat, lon := offsetLatLon(250, 15)
				return types.TrafficIncident{
					Source:      "tw_pbs",
					Category:    "施工",
					RoadName:    "中正路",
					Description: "管線施工",
					Lat:         lat,
					Lon:         lon,
				}
			}(),
			wantDist: 250,
			tolM:     3.0,
		},

	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var out types.LiveMapDataSP
			e.findUpcomingTrafficIncident(samples, []types.TrafficIncident{tc.inc}, tc.way, 0, &out)
			if !out.TrafficIncidentAheadValid {
				t.Fatalf("預期應命中事件 %s，但未觸發", tc.name)
			}
			if math.Abs(float64(out.TrafficIncidentAheadDistance-tc.wantDist)) > tc.tolM {
				t.Fatalf("預期距離約 %.1fm，實際 %.1fm", tc.wantDist, out.TrafficIncidentAheadDistance)
			}
		})
	}
}

func TestCMSAndVDRoadClassFiltering(t *testing.T) {
	e := &Engine{}
	samples := buildStraightSamples(1600)
	surface := &types.Way{ID: 1, Name: "博愛一路", Highway: "primary"}
	fwy1 := &types.Way{ID: 2, Name: "國道1號", Ref: "1", Highway: "motorway"}

	cmsLat, cmsLon := offsetLatLon(500, 15)
	cmsList := []types.CMSMessage{
		{
			Lat:           cmsLat,
			Lon:           cmsLon,
			RoadName:      "國道1號",
			RoadDirection: "N",
			RoadClass:     0,
			TypeLabel:     "事故",
			Text:          "前方施工請減速",
		},
	}

	vdLat, vdLon := offsetLatLon(600, 15)
	vdList := []types.VDReading{
		{
			Lat:           vdLat,
			Lon:           vdLon,
			Bearing:       "N",
			DetectionType: 1,
			RoadName:      "國道1號",
			RoadClass:     0,
			SpeedMPS:      25.0,
		},
	}

	// 平面道路不應誤報國道 CMS / VD
	var outSurface types.LiveMapDataSP
	e.findUpcomingCMS(samples, cmsList, surface, &outSurface)
	e.findUpcomingVD(samples, vdList, surface, &outSurface)
	if outSurface.CMSValid {
		t.Fatalf("平面道路不應觸發國道 CMS")
	}
	if outSurface.VDValid {
		t.Fatalf("平面道路不應觸發國道 VD")
	}

	// 國道主線應正常命中 CMS / VD
	var outFwy types.LiveMapDataSP
	e.findUpcomingCMS(samples, cmsList, fwy1, &outFwy)
	e.findUpcomingVD(samples, vdList, fwy1, &outFwy)
	if !outFwy.CMSValid || math.Abs(float64(outFwy.CMSDistance-500)) > 3.0 {
		t.Fatalf("國道主線應命中 500m 處 CMS，實際 valid=%v dist=%.1f", outFwy.CMSValid, outFwy.CMSDistance)
	}
	if !outFwy.VDValid || math.Abs(float64(outFwy.VDDistance-600)) > 3.0 {
		t.Fatalf("國道主線應命中 600m 處 VD，實際 valid=%v dist=%.1f", outFwy.VDValid, outFwy.VDDistance)
	}
}
