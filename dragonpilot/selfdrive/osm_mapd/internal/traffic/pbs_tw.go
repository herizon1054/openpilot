// Package traffic — 台灣內政部警政署警察廣播電臺（PBS）免金鑰公開即時路況來源。
// 同時向警廣即時路況 WebService（rtr.pbs.gov.tw）與政府資料開放平臺資料集 15221 拉取並自動去重，
// 並略過無經緯度之純文字公告。
// Author: Candy
package traffic

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/Candy0707/osm_mapd/internal/types"
)

// DefaultPBSDirectURL 警廣即時路況直連 OpenData JSON 端點（免認證）。
const DefaultPBSDirectURL = "https://rtr.pbs.gov.tw/NMP103_PbsWS/resources/roadData/opendata"

// DefaultPBSURL 政府資料開放平臺「警廣即時路況」資料集 15221 中繼 API（免認證，自動取得最新 opdadm.moi.gov.tw JSON 下載網址）。
const DefaultPBSURL = "https://data.gov.tw/api/v2/rest/dataset/15221"

// PBSTaiwanProvider 實作台灣警廣公開即時路況雙來源拉取、去重與解析。
type PBSTaiwanProvider struct {
	DirectEndpoint  string
	DatasetEndpoint string

	resolvedURL string
}

// NewPBSTaiwanProvider 建立預設的警廣即時路況來源（同時拉取 rtr.pbs.gov.tw 與 data.gov.tw 15221）。
func NewPBSTaiwanProvider() *PBSTaiwanProvider {
	return &PBSTaiwanProvider{
		DirectEndpoint:  DefaultPBSDirectURL,
		DatasetEndpoint: DefaultPBSURL,
	}
}

func (p *PBSTaiwanProvider) Name() string {
	return "tw_pbs"
}

// dataGovTWDatasetMeta 對應 data.gov.tw API v2 資料集詮釋資料回傳結構。
type dataGovTWDatasetMeta struct {
	Result struct {
		Distribution []struct {
			ResourceFormat      string `json:"resourceFormat"`
			ResourceDownloadURL string `json:"resourceDownloadUrl"`
		} `json:"distribution"`
	} `json:"result"`
}

// pbsRawRecord 對應警廣開放資料 JSON 欄位。
type pbsRawRecord struct {
	UID       string `json:"UID"`
	RoadType  string `json:"roadtype"`
	AreaNm    string `json:"areaNm"`
	Road      string `json:"road"`
	Direction string `json:"direction"`
	Comment   string `json:"comment"`
	X1        string `json:"x1"` // 經度 (Longitude)
	Y1        string `json:"y1"` // 緯度 (Latitude)
	ModDttm   string `json:"modDttm"`
}

// resolveDatasetURL 查詢 data.gov.tw API v2 資料集並快取實際 JSON 下載網址。
func (p *PBSTaiwanProvider) resolveDatasetURL(ctx context.Context, client *http.Client) (string, error) {
	if !strings.Contains(p.DatasetEndpoint, "data.gov.tw/api/v2/rest/dataset/") {
		return p.DatasetEndpoint, nil
	}

	cached := p.resolvedURL
	if cached != "" {
		return cached, nil
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, p.DatasetEndpoint, nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("User-Agent", "CandyPilot-osm_mapd/1.0")

	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("dataset meta HTTP %d", resp.StatusCode)
	}

	var meta dataGovTWDatasetMeta
	if err := json.NewDecoder(resp.Body).Decode(&meta); err != nil {
		return "", err
	}

	var jsonURL string
	for _, dist := range meta.Result.Distribution {
		fmtName := strings.ToUpper(strings.TrimSpace(dist.ResourceFormat))
		dlURL := strings.TrimSpace(dist.ResourceDownloadURL)
		if fmtName == "JSON" && dlURL != "" {
			jsonURL = dlURL
			break
		}
	}
	if jsonURL == "" {
		return "", fmt.Errorf("data.gov.tw dataset 15221 找不到 JSON 下載網址")
	}

	p.resolvedURL = jsonURL
	return jsonURL, nil
}

// clearResolvedURL 清除快取的下載網址，使下次輪詢重新向 data.gov.tw 取得最新端點。
func (p *PBSTaiwanProvider) clearResolvedURL() {
	p.resolvedURL = ""
}

// decodePBSRows 相容直接回傳 JSON 陣列 `[...]` 或包裝於 `result`/`records`/`data` 物件內的格式。
func decodePBSRows(raw []byte) ([]pbsRawRecord, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return nil, nil
	}
	if trimmed[0] == '[' {
		var rows []pbsRawRecord
		if err := json.Unmarshal(trimmed, &rows); err != nil {
			return nil, err
		}
		return rows, nil
	}

	var wrapped struct {
		Result  []pbsRawRecord `json:"result"`
		Records []pbsRawRecord `json:"records"`
		Data    []pbsRawRecord `json:"data"`
	}
	if err := json.Unmarshal(trimmed, &wrapped); err != nil {
		return nil, err
	}
	if len(wrapped.Result) > 0 {
		return wrapped.Result, nil
	}
	if len(wrapped.Records) > 0 {
		return wrapped.Records, nil
	}
	return wrapped.Data, nil
}

func fetchPBSJSON(ctx context.Context, client *http.Client, targetURL string) ([]pbsRawRecord, int, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, targetURL, nil)
	if err != nil {
		return nil, 0, err
	}
	req.Header.Set("User-Agent", "CandyPilot-osm_mapd/1.0")

	resp, err := client.Do(req)
	if err != nil {
		return nil, 0, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, resp.StatusCode, fmt.Errorf("HTTP %d", resp.StatusCode)
	}

	rawBody, err := io.ReadAll(io.LimitReader(resp.Body, 16*1024*1024))
	if err != nil {
		return nil, resp.StatusCode, err
	}
	rows, err := decodePBSRows(rawBody)
	return rows, resp.StatusCode, err
}

// Fetch 同時向 rtr.pbs.gov.tw 與 data.gov.tw 15221 拉取全台警廣即時路況，去重後轉換為標準 TrafficIncident。
func (p *PBSTaiwanProvider) Fetch(ctx context.Context, client *http.Client) ([]types.TrafficIncident, error) {
	var allRows []pbsRawRecord
	var errs []string
	successAny := false

	// 1. 拉取警廣直連端點
	if strings.TrimSpace(p.DirectEndpoint) != "" {
		rows, _, err := fetchPBSJSON(ctx, client, p.DirectEndpoint)
		if err != nil {
			errs = append(errs, fmt.Sprintf("rtr.pbs: %v", err))
		} else {
			successAny = true
			allRows = append(allRows, rows...)
		}
	}

	// 2. 拉取 data.gov.tw 資料集 15221
	if strings.TrimSpace(p.DatasetEndpoint) != "" {
		targetURL, err := p.resolveDatasetURL(ctx, client)
		if err != nil {
			errs = append(errs, fmt.Sprintf("dataset15221: %v", err))
		} else {
			rows, _, err := fetchPBSJSON(ctx, client, targetURL)
			if err != nil {
				p.clearResolvedURL()
				errs = append(errs, fmt.Sprintf("opdadm: %v", err))
			} else {
				successAny = true
				allRows = append(allRows, rows...)
			}
		}
	}

	if !successAny {
		return nil, fmt.Errorf("%s", strings.Join(errs, "; "))
	}

	now := time.Now()
	expires := now.Add(15 * time.Minute)
	seen := make(map[string]struct{}, len(allRows))
	out := make([]types.TrafficIncident, 0, len(allRows))

	for i, r := range allRows {
		// 略過無經緯度的純文字公告
		lon, errLon := strconv.ParseFloat(strings.TrimSpace(r.X1), 64)
		lat, errLat := strconv.ParseFloat(strings.TrimSpace(r.Y1), 64)
		if errLon != nil || errLat != nil {
			continue
		}
		// 過濾異常座標（僅保留台灣合理範圍）
		if lat < 21.5 || lat > 26.5 || lon < 118.0 || lon > 123.0 {
			continue
		}

		uid := strings.TrimSpace(r.UID)
		dedupKey := uid
		if dedupKey == "" {
			dedupKey = fmt.Sprintf("%.5f,%.5f:%s", lat, lon, strings.TrimSpace(r.Comment))
		}
		if _, exists := seen[dedupKey]; exists {
			continue
		}
		seen[dedupKey] = struct{}{}

		id := uid
		if id == "" {
			id = fmt.Sprintf("pbs-%d", i)
		}
		category := strings.TrimSpace(r.RoadType)
		if category == "" {
			category = "即時路況"
		}
		roadName := strings.TrimSpace(r.Road)
		if roadName == "" {
			roadName = strings.TrimSpace(r.AreaNm)
		}
		if dir := strings.TrimSpace(r.Direction); dir != "" && roadName != "" && !strings.Contains(roadName, dir) {
			roadName = roadName + " " + dir
		}

		out = append(out, types.TrafficIncident{
			ID:          id,
			Source:      "tw_pbs",
			Category:    category,
			RoadName:    roadName,
			Description: strings.TrimSpace(r.Comment),
			Lat:         lat,
			Lon:         lon,
			UpdatedAt:   now,
			ExpiresAt:   expires,
		})
	}
	return out, nil
}
