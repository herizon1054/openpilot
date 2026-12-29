// Package traffic — 交通部高速公路局 TISV VD 車輛偵測器（獨立 VDReading）與 CMS 資訊可變標誌（獨立 CMSMessage）。
// 動態檔案（VDLive.xml / CMSLive.xml）不含座標，啟動時會自動下載並快取每日更新的靜態檔（VD.xml / CMS.xml）進行座標與方向配對。
// 完整對應交通部 MOTC 2.0 XML 規格（含 VD DetectionLinks/Bearing/Occupancy/Speed=-1 封閉、CMS Priority/Type/RoadDirection）。
// Author: Candy
package traffic

import (
	"context"
	"encoding/xml"
	"fmt"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/Candy0707/osm_mapd/internal/types"
)

const (
	// DefaultTISVVDMetaURL 高公局 VD 偵測器靜態位置資訊（每日更新）。
	DefaultTISVVDMetaURL = "https://tisvcloud.freeway.gov.tw/history/motc20/VD.xml"
	// DefaultTISVVDLiveURL 高公局 VD 偵測器即時車速（約 5 MB；預設每 300 秒拉取一次，符合高公局 >40s 抓取限制）。
	DefaultTISVVDLiveURL = "https://tisvcloud.freeway.gov.tw/history/motc20/VDLive.xml"

	// DefaultTISVCMSMetaURL 高公局 CMS 資訊看板靜態位置資訊（每日更新）。
	DefaultTISVCMSMetaURL = "https://tisvcloud.freeway.gov.tw/history/motc20/CMS.xml"
	// DefaultTISVCMSLiveURL 高公局 CMS 資訊看板即時顯示內容（每分鐘更新）。
	DefaultTISVCMSLiveURL = "https://tisvcloud.freeway.gov.tw/history/motc20/CMSLive.xml"
)

type vdStaticMeta struct {
	Lat           float64
	Lon           float64
	Bearing       string
	RoadDirection string
	BiDirectional bool
	DetectionType int
	RoadName      string
	RoadClass     int
	LocationMile  string
}

// TISVFreewayVDProvider 實作高公局 VD.xml + VDLive.xml 獨立車流偵測來源（300 秒週期拉取）。
type TISVFreewayVDProvider struct {
	MetaEndpoint string
	LiveEndpoint string
	MinInterval  time.Duration

	vdMeta      map[string]vdStaticMeta
	metaFetched time.Time
	lastLiveAt  time.Time
	cached      []types.VDReading
}

// NewTISVFreewayVDProvider 建立預設高公局 VD 車流來源（300s 拉取一次）。
func NewTISVFreewayVDProvider() *TISVFreewayVDProvider {
	return &TISVFreewayVDProvider{
		MetaEndpoint: DefaultTISVVDMetaURL,
		LiveEndpoint: DefaultTISVVDLiveURL,
		MinInterval:  300 * time.Second,
	}
}

func (p *TISVFreewayVDProvider) Name() string {
	return "tw_freeway_vd"
}

type tisvVDMetaDoc struct {
	UpdateTime     string `xml:"UpdateTime"`
	UpdateInterval int    `xml:"UpdateInterval"`
	AuthorityCode  string `xml:"AuthorityCode"`
	LinkVersion    string `xml:"LinkVersion"`
	VDs            []struct {
		VDID             string `xml:"VDID"`
		SubAuthorityCode string `xml:"SubAuthorityCode"`
		BiDirectional    int    `xml:"BiDirectional"` // 0: 單向, 1: 雙向
		DetectionLinks   []struct {
			LinkID        string `xml:"LinkID"`
			Bearing       string `xml:"Bearing"`       // N/NE/E/SE/S/SW/W/NW
			RoadDirection string `xml:"RoadDirection"` // N/S/E/W...
			LaneNum       int    `xml:"LaneNum"`
			ActualLaneNum int    `xml:"ActualLaneNum"`
		} `xml:"DetectionLinks>DetectionLink"`
		VDType        int     `xml:"VDType"`        // 1:線圈, 2:微波, 3:影像, 4:紅外線, 5:超音波, 6:其它
		LocationType  int     `xml:"LocationType"`  // 1:路側, 2:中央分隔島, ...
		DetectionType int     `xml:"DetectionType"` // 1:主線, 2:匝道, 3:一般路段, 4:路口
		PositionLon   float64 `xml:"PositionLon"`
		PositionLat   float64 `xml:"PositionLat"`
		RoadID        string  `xml:"RoadID"`
		RoadName      string  `xml:"RoadName"`
		RoadClass     int     `xml:"RoadClass"`
		RoadSection   struct {
			Start string `xml:"Start"`
			End   string `xml:"End"`
		} `xml:"RoadSection"`
		LocationMile string `xml:"LocationMile"`
	} `xml:"VDs>VD"`
}

type tisvVDLiveDoc struct {
	UpdateTime     string `xml:"UpdateTime"`
	UpdateInterval int    `xml:"UpdateInterval"`
	AuthorityCode  string `xml:"AuthorityCode"`
	LinkVersion    string `xml:"LinkVersion"`
	VDLives        []struct {
		VDID            string `xml:"VDID"`
		Status          int    `xml:"Status"` // 0:正常, 1:通訊異常, 2:停用或施工, 3:故障
		DataCollectTime string `xml:"DataCollectTime"`
		LinkFlows       []struct {
			LinkID string `xml:"LinkID"`
			Lanes  []struct {
				LaneID    int     `xml:"LaneID"`
				LaneType  int     `xml:"LaneType"`
				Speed     float64 `xml:"Speed"`     // km/h; -99=異常, -1=道路封閉
				Occupancy float64 `xml:"Occupancy"` // %; -99=異常
				Vehicles  []struct {
					VehicleType string  `xml:"VehicleType"`
					Volume      int     `xml:"Volume"` // -99=異常
					Speed       float64 `xml:"Speed"`  // -99=異常
				} `xml:"Vehicles>Vehicle"`
			} `xml:"Lanes>Lane"`
		} `xml:"LinkFlows>LinkFlow"`
	} `xml:"VDLives>VDLive"`
}

func (p *TISVFreewayVDProvider) ensureMeta(ctx context.Context, client *http.Client) (map[string]vdStaticMeta, error) {
	if len(p.vdMeta) > 0 && time.Since(p.metaFetched) < 24*time.Hour {
		return p.vdMeta, nil
	}

	rc, err := openXMLReader(ctx, client, p.MetaEndpoint)
	if err != nil {
		return nil, err
	}
	defer rc.Close()

	var doc tisvVDMetaDoc
	if err := xml.NewDecoder(rc).Decode(&doc); err != nil {
		return nil, err
	}

	metaMap := make(map[string]vdStaticMeta, len(doc.VDs))
	for _, vd := range doc.VDs {
		id := strings.TrimSpace(vd.VDID)
		if id == "" || !isValidTaiwanCoord(vd.PositionLat, vd.PositionLon) {
			continue
		}
		var bearing, roadDir string
		for _, dl := range vd.DetectionLinks {
			if bearing == "" {
				bearing = strings.ToUpper(strings.TrimSpace(dl.Bearing))
			}
			if roadDir == "" {
				roadDir = strings.ToUpper(strings.TrimSpace(dl.RoadDirection))
			}
		}
		metaMap[id] = vdStaticMeta{
			Lat:           vd.PositionLat,
			Lon:           vd.PositionLon,
			Bearing:       bearing,
			RoadDirection: roadDir,
			BiDirectional: vd.BiDirectional == 1,
			DetectionType: vd.DetectionType,
			RoadName:      strings.TrimSpace(vd.RoadName),
			RoadClass:     vd.RoadClass,
			LocationMile:  strings.TrimSpace(vd.LocationMile),
		}
	}

	p.vdMeta = metaMap
	p.metaFetched = time.Now()
	return metaMap, nil
}

// FetchVD 每 300 秒下載一次 VDLive.xml（期間回傳記憶體快取），輸出獨立 VDReading 清單。
func (p *TISVFreewayVDProvider) FetchVD(ctx context.Context, client *http.Client) ([]types.VDReading, error) {
	if len(p.cached) > 0 && time.Since(p.lastLiveAt) < p.MinInterval {
		return p.cached, nil
	}

	metaMap, err := p.ensureMeta(ctx, client)
	if err != nil {
		return nil, fmt.Errorf("VD.xml: %w", err)
	}

	rc, err := openXMLReader(ctx, client, p.LiveEndpoint)
	if err != nil {
		return nil, err
	}
	defer rc.Close()

	var doc tisvVDLiveDoc
	if err := xml.NewDecoder(rc).Decode(&doc); err != nil {
		return nil, err
	}

	now := time.Now()
	expires := now.Add(10 * time.Minute)
	out := make([]types.VDReading, 0, len(doc.VDLives))

	for _, item := range doc.VDLives {
		if item.Status != 0 {
			continue
		}
		id := strings.TrimSpace(item.VDID)
		meta, ok := metaMap[id]
		if !ok {
			continue
		}

		// 計算所有正常車道的平均速率與佔有率；Speed == -1 代表道路封閉，Speed == -99 代表資料異常
		var sumKph float64
		var validSpeedLanes int
		var sumOcc float64
		var validOccLanes int
		roadClosed := false

		for _, lf := range item.LinkFlows {
			for _, lane := range lf.Lanes {
				if lane.Speed == -1 {
					roadClosed = true
					continue
				}
				if lane.Speed > 0 {
					sumKph += lane.Speed
					validSpeedLanes++
				} else if lane.Speed != -99 {
					// 若車道層 Speed 未填（0），嘗試從車種明細備援計算流量加權速率
					var vSum float64
					var vVol int
					for _, veh := range lane.Vehicles {
						if veh.Speed > 0 && veh.Volume > 0 {
							vSum += veh.Speed * float64(veh.Volume)
							vVol += veh.Volume
						}
					}
					if vVol > 0 {
						sumKph += vSum / float64(vVol)
						validSpeedLanes++
					}
				}
				if lane.Occupancy >= 0 {
					sumOcc += lane.Occupancy
					validOccLanes++
				}
			}
		}

		if validSpeedLanes == 0 && !roadClosed {
			continue
		}

		var speedMPS float32
		if validSpeedLanes > 0 {
			speedMPS = float32((sumKph / float64(validSpeedLanes)) / 3.6)
		}
		var avgOcc float32
		if validOccLanes > 0 {
			avgOcc = float32(sumOcc / float64(validOccLanes))
		}

		out = append(out, types.VDReading{
			ID:            "vd-" + id,
			VDID:          id,
			Lat:           meta.Lat,
			Lon:           meta.Lon,
			Bearing:       meta.Bearing,
			RoadDirection: meta.RoadDirection,
			BiDirectional: meta.BiDirectional,
			DetectionType: meta.DetectionType,
			RoadName:      meta.RoadName,
			RoadClass:     meta.RoadClass,
			LocationMile:  meta.LocationMile,
			SpeedMPS:      speedMPS,
			Occupancy:     avgOcc,
			RoadClosed:    roadClosed,
			UpdatedAt:     now,
			ExpiresAt:     expires,
		})
	}

	p.cached = out
	p.lastLiveAt = now
	return out, nil
}

type cmsStaticMeta struct {
	Lat           float64
	Lon           float64
	LinkID        string
	LocationType  int
	RoadName      string
	RoadClass     int
	RoadDirection string
	LocationMile  string
}

// TISVFreewayCMSProvider 實作高公局 CMS.xml + CMSLive.xml 獨立資訊看板路況來源。
type TISVFreewayCMSProvider struct {
	MetaEndpoint string
	LiveEndpoint string

	cmsMeta     map[string]cmsStaticMeta
	metaFetched time.Time
}

// NewTISVFreewayCMSProvider 建立預設高公局 CMS 資訊看板來源。
func NewTISVFreewayCMSProvider() *TISVFreewayCMSProvider {
	return &TISVFreewayCMSProvider{
		MetaEndpoint: DefaultTISVCMSMetaURL,
		LiveEndpoint: DefaultTISVCMSLiveURL,
	}
}

func (p *TISVFreewayCMSProvider) Name() string {
	return "tw_freeway_cms"
}

type tisvCMSMetaDoc struct {
	UpdateTime     string `xml:"UpdateTime"`
	UpdateInterval int    `xml:"UpdateInterval"`
	AuthorityCode  string `xml:"AuthorityCode"`
	LinkVersion    string `xml:"LinkVersion"`
	CMSs           []struct {
		CMSID            string  `xml:"CMSID"`
		SubAuthorityCode string  `xml:"SubAuthorityCode"`
		LinkID           string  `xml:"LinkID"`
		LocationType     int     `xml:"LocationType"`
		PositionLon      float64 `xml:"PositionLon"`
		PositionLat      float64 `xml:"PositionLat"`
		RoadID           string  `xml:"RoadID"`
		RoadName         string  `xml:"RoadName"`
		RoadClass        int     `xml:"RoadClass"`
		RoadDirection    string  `xml:"RoadDirection"`
		RoadSection      struct {
			Start string `xml:"Start"`
			End   string `xml:"End"`
		} `xml:"RoadSection"`
		LocationMile string `xml:"LocationMile"`
	} `xml:"CMSs>CMS"`
}

type tisvCMSLiveDoc struct {
	UpdateTime     string `xml:"UpdateTime"`
	UpdateInterval int    `xml:"UpdateInterval"`
	AuthorityCode  string `xml:"AuthorityCode"`
	CMSLives       []struct {
		CMSID           string `xml:"CMSID"`
		MessageStatus   int    `xml:"MessageStatus"` // 0:無資料顯示, 1:循環顯示
		Status          int    `xml:"Status"`        // 0:正常, 1:通訊異常, 2:停用或施工, 3:故障
		DataCollectTime string `xml:"DataCollectTime"`
		Text            string `xml:"Text"` // 公路局/部分機關頂層文字備援
		Messages        []struct {
			Text     string `xml:"Text"`
			Type     int    `xml:"Type"`     // 1:旅行時間, 2:壅塞, 3:事故, 4:施工, 5:停車, 6:政令宣導, 7:其他
			Priority int    `xml:"Priority"` // 1~N，數字越小優先度越高
		} `xml:"Messages>Message"`
	} `xml:"CMSLives>CMSLive"`
}

// cmsTypeLabel 將 MOTC 2.0 CMS 訊息種類代碼轉為中文標籤。
func cmsTypeLabel(typeCode int) string {
	switch typeCode {
	case 1:
		return "旅行時間"
	case 2:
		return "壅塞"
	case 3:
		return "事故"
	case 4:
		return "施工"
	case 5:
		return "停車"
	case 6:
		return "政令宣導"
	default:
		return "其他"
	}
}

func (p *TISVFreewayCMSProvider) ensureMeta(ctx context.Context, client *http.Client) (map[string]cmsStaticMeta, error) {
	if len(p.cmsMeta) > 0 && time.Since(p.metaFetched) < 24*time.Hour {
		return p.cmsMeta, nil
	}

	rc, err := openXMLReader(ctx, client, p.MetaEndpoint)
	if err != nil {
		return nil, err
	}
	defer rc.Close()

	var doc tisvCMSMetaDoc
	if err := xml.NewDecoder(rc).Decode(&doc); err != nil {
		return nil, err
	}

	metaMap := make(map[string]cmsStaticMeta, len(doc.CMSs))
	for _, cms := range doc.CMSs {
		id := strings.TrimSpace(cms.CMSID)
		if id == "" || !isValidTaiwanCoord(cms.PositionLat, cms.PositionLon) {
			continue
		}
		metaMap[id] = cmsStaticMeta{
			Lat:           cms.PositionLat,
			Lon:           cms.PositionLon,
			LinkID:        strings.TrimSpace(cms.LinkID),
			LocationType:  cms.LocationType,
			RoadName:      strings.TrimSpace(cms.RoadName),
			RoadClass:     cms.RoadClass,
			RoadDirection: strings.ToUpper(strings.TrimSpace(cms.RoadDirection)),
			LocationMile:  strings.TrimSpace(cms.LocationMile),
		}
	}

	p.cmsMeta = metaMap
	p.metaFetched = time.Now()
	return metaMap, nil
}

// FetchCMS 下載 CMSLive.xml 並與 CMS.xml 配對，過濾純政令宣導（Type=6）並依 Priority 排序，輸出獨立 CMSMessage 清單。
func (p *TISVFreewayCMSProvider) FetchCMS(ctx context.Context, client *http.Client) ([]types.CMSMessage, error) {
	metaMap, err := p.ensureMeta(ctx, client)
	if err != nil {
		return nil, fmt.Errorf("CMS.xml: %w", err)
	}

	rc, err := openXMLReader(ctx, client, p.LiveEndpoint)
	if err != nil {
		return nil, err
	}
	defer rc.Close()

	var doc tisvCMSLiveDoc
	if err := xml.NewDecoder(rc).Decode(&doc); err != nil {
		return nil, err
	}

	now := time.Now()
	expires := now.Add(15 * time.Minute)
	out := make([]types.CMSMessage, 0)

	type rankedMsg struct {
		text     string
		typeCode int
		priority int
	}

	for _, item := range doc.CMSLives {
		if item.Status != 0 || item.MessageStatus != 1 {
			continue
		}
		id := strings.TrimSpace(item.CMSID)
		meta, ok := metaMap[id]
		if !ok {
			continue
		}

		var validMsgs []rankedMsg
		for _, msg := range item.Messages {
			// 過濾純政令宣導（Type=6）
			if msg.Type == 6 {
				continue
			}
			txt := strings.Join(strings.Fields(msg.Text), " ")
			if txt == "" {
				continue
			}
			prio := msg.Priority
			if prio <= 0 {
				prio = 999
			}
			validMsgs = append(validMsgs, rankedMsg{
				text:     txt,
				typeCode: msg.Type,
				priority: prio,
			})
		}
		// 若無 Messages 陣列但有頂層 Text，做為備援
		if len(validMsgs) == 0 {
			if topTxt := strings.Join(strings.Fields(item.Text), " "); topTxt != "" {
				validMsgs = append(validMsgs, rankedMsg{text: topTxt, typeCode: 7, priority: 999})
			}
		}
		if len(validMsgs) == 0 {
			continue
		}

		sort.SliceStable(validMsgs, func(i, j int) bool {
			return validMsgs[i].priority < validMsgs[j].priority
		})

		texts := make([]string, 0, len(validMsgs))
		for _, m := range validMsgs {
			texts = append(texts, m.text)
		}

		primary := validMsgs[0]
		out = append(out, types.CMSMessage{
			ID:            "cms-" + id,
			CMSID:         id,
			Lat:           meta.Lat,
			Lon:           meta.Lon,
			RoadName:      meta.RoadName,
			RoadDirection: meta.RoadDirection,
			RoadClass:     meta.RoadClass,
			LocationMile:  meta.LocationMile,
			TypeCode:      primary.typeCode,
			TypeLabel:     cmsTypeLabel(primary.typeCode),
			Text:          strings.Join(texts, " | "),
			Priority:      primary.priority,
			UpdatedAt:     now,
			ExpiresAt:     expires,
		})
	}
	return out, nil
}
