// Package updater 負責從 GitHub Releases 下載 manifest.json、比對版本與 SHA256，
// 並以原子目錄切換方式安全更新 OSM 區域圖資（roads）、地面高程（ground）與測速照相資料庫（cameras）。
// Author: Candy
package updater

import (
	"archive/tar"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// ArtifactEntry 對應 manifest.json 中的單一區域圖資、高程或測速包描述。
type ArtifactEntry struct {
	RegionID    string `json:"region_id"`
	Name        string `json:"name,omitempty"`
	Filename    string `json:"filename"`
	DownloadURL string `json:"download_url"`
	SHA256      string `json:"sha256"`
	SizeBytes   int64  `json:"size_bytes"`
	Version     string `json:"version"`
	Commit      string `json:"commit,omitempty"`
	UpdatedAt   string `json:"updated_at,omitempty"`
}

// Manifest 對應 GitHub Releases 上的 manifest.json / ground-manifest.json / cameras-manifest.json。
type Manifest struct {
	SchemaVersion int             `json:"schema_version"`
	GeneratedAt   string          `json:"generated_at"`
	ReleaseTag    string          `json:"release_tag"`
	Commit        string          `json:"commit,omitempty"`
	Artifacts     []ArtifactEntry `json:"artifacts"`
}

// Updater 管理車機端背景自動更新。
type Updater struct {
	GithubRepo  string
	DataRootDir string // 預設 /data/osm_mapd
	OnUpdated   func() // 更新成功後觸發重載
	client      *http.Client
}

// NewUpdater 建立 GitHub Releases 自動更新器。
func NewUpdater(githubRepo, dataRootDir string, onUpdated func()) *Updater {
	if githubRepo == "" {
		githubRepo = "Candy0707/osm_mapd"
	}
	if dataRootDir == "" {
		dataRootDir = "/data/osm_mapd"
	}
	return &Updater{
		GithubRepo:  githubRepo,
		DataRootDir: dataRootDir,
		OnUpdated:   onUpdated,
		client:      &http.Client{Timeout: 10 * time.Minute},
	}
}

func (u *Updater) manifestURLForKind(kind string) string {
	switch kind {
	case "roads":
		return fmt.Sprintf("https://github.com/%s/releases/download/maps-latest/manifest.json", u.GithubRepo)
	case "ground":
		return fmt.Sprintf("https://github.com/%s/releases/download/maps-latest/ground-manifest.json", u.GithubRepo)
	case "cameras":
		return fmt.Sprintf("https://github.com/%s/releases/download/cameras-latest/cameras-manifest.json", u.GithubRepo)
	default:
		return ""
	}
}

// SyncRegion 同時檢查並更新指定區域的 OSM 地圖、地面高程與測速照相包。
func (u *Updater) SyncRegion(ctx context.Context, regionID string) error {
	return u.SyncRegionWithProgress(ctx, regionID, nil)
}

// SyncRegionWithProgress 與 SyncRegion 相同，並於每個套件完成檢查/下載後呼叫 onProgress(done, total)。
func (u *Updater) SyncRegionWithProgress(ctx context.Context, regionID string, onProgress func(done, total int)) error {
	var updated bool
	var roadsErr, camErr error
	const totalSteps = 3

	if onProgress != nil {
		onProgress(0, totalSteps)
	}

	// 1. 檢查 OSM 地圖（roads）
	if changed, err := u.syncArtifact(ctx, u.manifestURLForKind("roads"), regionID, "roads"); err != nil {
		roadsErr = err
		log.Printf("[updater] OSM 地圖檢查略過: %v", err)
	} else if changed {
		updated = true
	}
	if onProgress != nil {
		onProgress(1, totalSteps)
	}

	// 2. 檢查地面高程（ground，非台灣區域可能無 DTM 高程檔，查無時靜默略過）
	if changed, err := u.syncArtifact(ctx, u.manifestURLForKind("ground"), regionID, "ground"); err != nil {
		log.Printf("[updater] 地面高程檢查略過: %v", err)
	} else if changed {
		updated = true
	}
	if onProgress != nil {
		onProgress(2, totalSteps)
	}

	// 3. 檢查測速照相（cameras）
	if changed, err := u.syncArtifact(ctx, u.manifestURLForKind("cameras"), regionID, "cameras"); err != nil {
		camErr = err
		log.Printf("[updater] 測速照相檢查略過: %v", err)
	} else if changed {
		updated = true
	}
	if onProgress != nil {
		onProgress(3, totalSteps)
	}

	if updated && u.OnUpdated != nil {
		u.OnUpdated()
	}
	if roadsErr != nil && camErr != nil {
		return fmt.Errorf("roads: %v; cameras: %v", roadsErr, camErr)
	}
	return nil
}

// SyncKind 單獨檢查並更新指定類別（"roads" / "ground" / "cameras"）。
func (u *Updater) SyncKind(ctx context.Context, regionID, kind string, onProgress func(done, total int)) error {
	manifestURL := u.manifestURLForKind(kind)
	if manifestURL == "" {
		return fmt.Errorf("未知更新類別: %s", kind)
	}
	if onProgress != nil {
		onProgress(0, 1)
	}
	changed, err := u.syncArtifact(ctx, manifestURL, regionID, kind)
	if err != nil {
		log.Printf("[updater] 單項檢查 %s (%s) 失敗: %v", kind, regionID, err)
	}
	if onProgress != nil {
		onProgress(1, 1)
	}
	if changed && u.OnUpdated != nil {
		u.OnUpdated()
	}
	return err
}

func hasNonHiddenFiles(dir string) bool {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return false
	}
	for _, entry := range entries {
		if !strings.HasPrefix(entry.Name(), ".") {
			return true
		}
	}
	return false
}

// matchRegionID 同時相容新版原版 OSM 代碼（TW/JP/KR/US-CA/DE/AU）與舊版階層代碼（asia/taiwan 等）。
func matchRegionID(manifestID, wantID string) bool {
	if strings.EqualFold(manifestID, wantID) {
		return true
	}
	alias := map[string]string{
		"asia/taiwan":                "TW",
		"asia/japan":                 "JP",
		"asia/south-korea":           "KR",
		"north-america/us-california": "US-CA",
		"europe/germany":             "DE",
		"australia-oceania/australia": "AU",
	}
	mNorm := strings.ToUpper(strings.TrimSpace(manifestID))
	if a, ok := alias[strings.ToLower(strings.TrimSpace(manifestID))]; ok {
		mNorm = a
	}
	wNorm := strings.ToUpper(strings.TrimSpace(wantID))
	if a, ok := alias[strings.ToLower(strings.TrimSpace(wantID))]; ok {
		wNorm = a
	}
	return mNorm == wNorm
}

func (u *Updater) syncArtifact(ctx context.Context, manifestURL, regionID, kind string) (bool, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, manifestURL, nil)
	if err != nil {
		return false, err
	}
	resp, err := u.client.Do(req)
	if err != nil {
		return false, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		if kind == "ground" && resp.StatusCode == http.StatusNotFound && matchRegionID(regionID, "TW") {
			return u.syncLegacyTWGround(ctx)
		}
		return false, fmt.Errorf("manifest HTTP %d", resp.StatusCode)
	}

	var manifest Manifest
	if err := json.NewDecoder(resp.Body).Decode(&manifest); err != nil {
		return false, err
	}

	var target *ArtifactEntry
	for i := range manifest.Artifacts {
		if matchRegionID(manifest.Artifacts[i].RegionID, regionID) {
			target = &manifest.Artifacts[i]
			break
		}
	}
	if target == nil {
		if kind == "ground" && matchRegionID(regionID, "TW") {
			return u.syncLegacyTWGround(ctx)
		}
		return false, fmt.Errorf("manifest 中找不到區域 %s", regionID)
	}

	// 補齊預設 commit 與 updated_at（相容舊版 manifest）
	if target.Commit == "" {
		target.Commit = manifest.Commit
	}
	if target.UpdatedAt == "" {
		target.UpdatedAt = manifest.GeneratedAt
	}

	// 比對本地已安裝版本之 SHA256（且確認目錄內仍有實際資料檔，避免單檔被刪除後誤判已最新）
	activeDir := filepath.Join(u.DataRootDir, kind)
	shaMarker := filepath.Join(activeDir, ".sha256")
	if localSHA, err := os.ReadFile(shaMarker); err == nil {
		if strings.TrimSpace(string(localSHA)) == strings.TrimSpace(target.SHA256) && hasNonHiddenFiles(activeDir) {
			// 同步更新 .meta.json（讓 commit / updated_at / filename 保持最新）
			metaPath := filepath.Join(activeDir, ".meta.json")
			if metaBytes, mErr := json.MarshalIndent(target, "", "  "); mErr == nil {
				_ = os.WriteFile(metaPath, metaBytes, 0o644)
			}
			return false, nil // 已是最新版本
		}
	}

	log.Printf("[updater] 發現新版 %s (%s, version=%s)，開始下載...", kind, regionID, target.Version)
	stagingRoot := filepath.Join(u.DataRootDir, "staging")
	if err := os.MkdirAll(stagingRoot, 0o755); err != nil {
		return false, err
	}
	tmpTar := filepath.Join(stagingRoot, target.Filename)
	if err := u.downloadAndVerify(ctx, target.DownloadURL, tmpTar, target.SHA256); err != nil {
		return false, err
	}

	// 解壓縮至全新暫存目錄，再以原子 rename 切換，防止斷電損壞舊資料
	extractDir := filepath.Join(stagingRoot, fmt.Sprintf("%s_%d", kind, time.Now().Unix()))
	if err := extractTarGz(tmpTar, extractDir); err != nil {
		_ = os.RemoveAll(extractDir)
		return false, err
	}
	_ = os.WriteFile(filepath.Join(extractDir, ".sha256"), []byte(target.SHA256), 0o644)
	if metaBytes, mErr := json.MarshalIndent(target, "", "  "); mErr == nil {
		_ = os.WriteFile(filepath.Join(extractDir, ".meta.json"), metaBytes, 0o644)
	}

	backupDir := activeDir + ".old"
	_ = os.RemoveAll(backupDir)
	if _, err := os.Stat(activeDir); err == nil {
		if err := os.Rename(activeDir, backupDir); err != nil {
			return false, err
		}
	}
	if err := os.Rename(extractDir, activeDir); err != nil {
		// 若切換失敗，立即還原舊版
		_ = os.Rename(backupDir, activeDir)
		return false, err
	}
	_ = os.RemoveAll(backupDir)
	_ = os.Remove(tmpTar)

	log.Printf("[updater] %s (%s) 更新完成！", kind, regionID)
	return true, nil
}

func (u *Updater) downloadAndVerify(ctx context.Context, url, destPath, expectedSHA string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	resp, err := u.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("download HTTP %d", resp.StatusCode)
	}

	f, err := os.Create(destPath)
	if err != nil {
		return err
	}
	defer f.Close()

	hasher := sha256.New()
	if _, err := io.Copy(io.MultiWriter(f, hasher), resp.Body); err != nil {
		return err
	}

	actualSHA := hex.EncodeToString(hasher.Sum(nil))
	if expectedSHA != "" && !strings.EqualFold(actualSHA, strings.TrimSpace(expectedSHA)) {
		return fmt.Errorf("SHA256 校驗失敗: got=%s want=%s", actualSHA, expectedSHA)
	}
	return nil
}

func extractTarGz(tarGzPath, destDir string) error {
	if err := os.MkdirAll(destDir, 0o755); err != nil {
		return err
	}
	f, err := os.Open(tarGzPath)
	if err != nil {
		return err
	}
	defer f.Close()

	gzr, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	defer gzr.Close()

	tr := tar.NewReader(gzr)
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
		// 防止 Zip Slip 路徑穿越攻擊
		cleanName := filepath.Clean(hdr.Name)
		if strings.HasPrefix(cleanName, "..") || filepath.IsAbs(cleanName) {
			continue
		}
		outPath := filepath.Join(destDir, cleanName)
		if hdr.Typeflag == tar.TypeDir {
			if err := os.MkdirAll(outPath, 0o755); err != nil {
				return err
			}
			continue
		}
		if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
			return err
		}
		outFile, err := os.Create(outPath)
		if err != nil {
			return err
		}
		if _, err := io.Copy(outFile, tr); err != nil {
			_ = outFile.Close()
			return err
		}
		_ = outFile.Close()
	}
	return nil
}

// syncLegacyTWGround 相容尚未發佈 ground-manifest.json 的 maps-latest：直接下載 tw_roads_ground.bin.gz 至 ground/。
func (u *Updater) syncLegacyTWGround(ctx context.Context) (bool, error) {
	url := fmt.Sprintf("https://github.com/%s/releases/download/maps-latest/tw_roads_ground.bin.gz", u.GithubRepo)
	stagingRoot := filepath.Join(u.DataRootDir, "staging")
	if err := os.MkdirAll(stagingRoot, 0o755); err != nil {
		return false, err
	}
	tmpPath := filepath.Join(stagingRoot, "tw_roads_ground.bin.gz.tmp")
	if err := u.downloadAndVerify(ctx, url, tmpPath, ""); err != nil {
		_ = os.Remove(tmpPath)
		return false, err
	}
	f, err := os.Open(tmpPath)
	if err != nil {
		_ = os.Remove(tmpPath)
		return false, err
	}
	h := sha256.New()
	sizeBytes, copyErr := io.Copy(h, f)
	_ = f.Close()
	if copyErr != nil {
		_ = os.Remove(tmpPath)
		return false, copyErr
	}
	sha := hex.EncodeToString(h.Sum(nil))

	activeDir := filepath.Join(u.DataRootDir, "ground")
	if err := os.MkdirAll(activeDir, 0o755); err != nil {
		_ = os.Remove(tmpPath)
		return false, err
	}
	dstPath := filepath.Join(activeDir, "tw_roads_ground.bin.gz")
	if err := os.Rename(tmpPath, dstPath); err != nil {
		_ = os.Remove(tmpPath)
		return false, err
	}
	_ = os.WriteFile(filepath.Join(activeDir, ".sha256"), []byte(sha), 0o644)
	meta := ArtifactEntry{
		RegionID:    "TW",
		Name:        "Taiwan",
		Filename:    "tw_roads_ground.bin.gz",
		DownloadURL: url,
		SHA256:      sha,
		SizeBytes:   sizeBytes,
		Version:     time.Now().UTC().Format("20060102"),
		UpdatedAt:   time.Now().UTC().Format(time.RFC3339),
	}
	if metaBytes, mErr := json.MarshalIndent(meta, "", "  "); mErr == nil {
		_ = os.WriteFile(filepath.Join(activeDir, ".meta.json"), metaBytes, 0o644)
	}
	log.Printf("[updater] ground (TW) 已透過 maps-latest/tw_roads_ground.bin.gz 更新完成！")
	return true, nil
}
