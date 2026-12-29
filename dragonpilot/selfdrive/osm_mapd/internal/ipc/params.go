// Package ipc 提供 openpilot Params（/data/params/d 或 /dev/shm/params/d）輕量讀寫器，
// 以及 gpsLocationIns 訂閱與 liveMapDataSP 發佈的介面抽象。
// Author: Candy
package ipc

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// Params 提供零依賴的 openpilot Params 檔案系統讀寫（原子寫入防損毀）。
type Params struct {
	BaseDir string
}

// NewParams 自動偵測 Comma 裝置的 Params 目錄（優先 /data/params/d，開發機退回 /tmp/osm_mapd_params）。
func NewParams(customDir string) *Params {
	if customDir != "" {
		_ = os.MkdirAll(customDir, 0o755)
		return &Params{BaseDir: customDir}
	}
	for _, dir := range []string{"/data/params/d", "/dev/shm/params/d"} {
		if info, err := os.Stat(dir); err == nil && info.IsDir() {
			return &Params{BaseDir: dir}
		}
	}
	fallback := filepath.Join(os.TempDir(), "osm_mapd_params")
	_ = os.MkdirAll(fallback, 0o755)
	return &Params{BaseDir: fallback}
}

// Get 讀取指定 Param 鍵值；若不存在則回傳 defaultVal。
func (p *Params) Get(key, defaultVal string) string {
	data, err := os.ReadFile(filepath.Join(p.BaseDir, key))
	if err != nil {
		return defaultVal
	}
	return strings.TrimSpace(string(data))
}

// GetBool 讀取布林型 Param（"1" 或 "true" 為真）。
func (p *Params) GetBool(key string, defaultVal bool) bool {
	val := strings.ToLower(p.Get(key, ""))
	if val == "" {
		return defaultVal
	}
	return val == "1" || val == "true"
}

// GetFloat 讀取浮點數 Param。
func (p *Params) GetFloat(key string, defaultVal float64) float64 {
	raw := p.Get(key, "")
	if raw == "" {
		return defaultVal
	}
	f, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		return defaultVal
	}
	return f
}

// Put 以 tmp + rename 原子方式寫入 Param，避免 openpilot 讀到半截檔案。
func (p *Params) Put(key, value string) error {
	if err := os.MkdirAll(p.BaseDir, 0o755); err != nil {
		return err
	}
	target := filepath.Join(p.BaseDir, key)
	tmp := target + ".tmp"
	if err := os.WriteFile(tmp, []byte(value), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, target)
}

// Remove 刪除指定 Param 鍵值（若檔案不存在則視為成功）。
func (p *Params) Remove(key string) error {
	err := os.Remove(filepath.Join(p.BaseDir, key))
	if os.IsNotExist(err) {
		return nil
	}
	return err
}
