// Package ipc — gpsLocationIns 訂閱與 liveMapDataSP 發佈橋接層。
// 為維持純 Go 靜態編譯零 CGO 依賴，預設透過高速本機 Unix Domain Socket / 共享記憶體
// 與 sunnypilot_bridge/osm_mapd_launcher.py（直接走原生 cereal SubMaster/PubMaster）橋接；
// 本模組採單執行緒無鎖設計，透過短逾時（500 ms）讓主迴圈無需額外執行緒即可響應終止訊號。
// Author: Candy
package ipc

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"time"

	"github.com/Candy0707/osm_mapd/internal/types"
)

// DefaultBridgeSocketPath 車機端與 CandyPilot cereal 橋接器通訊之本機 Unix Socket（位於 /dev/shm 零磁碟 I/O）。
const DefaultBridgeSocketPath = "/dev/shm/osm_mapd_cereal.sock"

// ErrTimeout 表示單次等待連線或讀取 GPS 逾時，主迴圈可據此檢查終止訊號後繼續等待。
var ErrTimeout = errors.New("ipc read timeout")

const ipcPollTimeout = 500 * time.Millisecond

// Bus 定義與 CandyPilot 通訊的抽象介面（gpsLocationIns 進、liveMapDataSP 出）。
type Bus interface {
	ReadGPS() (types.GPSLocationIns, error)
	PublishLiveMapDataSP(data types.LiveMapDataSP) error
	Close() error
}

// UnixSocketBus 透過 /dev/shm 本機 Unix Socket 與 CandyPilot cereal 橋接程序低延遲交換 JSON-lines。
// 單筆來回延遲 < 0.2 ms，完全單執行緒無鎖運作。
type UnixSocketBus struct {
	socketPath string
	listener   *net.UnixListener
	conn       net.Conn
	reader     *bufio.Reader
	encoder    *json.Encoder
}

// NewUnixSocketBus 建立並監聽 Unix Domain Socket 橋接伺服器。
func NewUnixSocketBus(socketPath string) (*UnixSocketBus, error) {
	if socketPath == "" {
		socketPath = DefaultBridgeSocketPath
	}
	_ = os.Remove(socketPath)
	ln, err := net.Listen("unix", socketPath)
	if err != nil {
		return nil, fmt.Errorf("無法建立 Unix Socket %s: %w", socketPath, err)
	}
	uln, ok := ln.(*net.UnixListener)
	if !ok {
		_ = ln.Close()
		return nil, fmt.Errorf("非預期之監聽器型別: %T", ln)
	}
	return &UnixSocketBus{
		socketPath: socketPath,
		listener:   uln,
	}, nil
}

func (b *UnixSocketBus) ensureConn() error {
	if b.conn != nil {
		return nil
	}
	_ = b.listener.SetDeadline(time.Now().Add(ipcPollTimeout))
	c, err := b.listener.Accept()
	if err != nil {
		if ne, ok := err.(net.Error); ok && ne.Timeout() {
			return ErrTimeout
		}
		return err
	}
	b.conn = c
	b.reader = bufio.NewReader(c)
	b.encoder = json.NewEncoder(c)
	return nil
}

// ReadGPS 讀取下一幀來自 CandyPilot `gpsLocationIns` 的定位資料（逾時回傳 ErrTimeout 以便主迴圈檢查訊號）。
func (b *UnixSocketBus) ReadGPS() (types.GPSLocationIns, error) {
	var gps types.GPSLocationIns
	if err := b.ensureConn(); err != nil {
		return gps, err
	}
	_ = b.conn.SetReadDeadline(time.Now().Add(ipcPollTimeout))
	line, err := b.reader.ReadBytes('\n')
	if err != nil {
		if ne, ok := err.(net.Error); ok && ne.Timeout() {
			return gps, ErrTimeout
		}
		b.resetConn()
		return gps, err
	}
	if err := json.Unmarshal(bytes.TrimSpace(line), &gps); err != nil {
		return gps, err
	}
	return gps, nil
}

// PublishLiveMapDataSP 將運算完成的 LiveMapDataSP 寫回橋接器，由橋接器以 Cap'n Proto 發佈至 msgq。
func (b *UnixSocketBus) PublishLiveMapDataSP(data types.LiveMapDataSP) error {
	if b.encoder == nil {
		return fmt.Errorf("bridge not connected")
	}
	if err := b.encoder.Encode(data); err != nil {
		b.resetConn()
		return err
	}
	return nil
}

func (b *UnixSocketBus) resetConn() {
	if b.conn != nil {
		_ = b.conn.Close()
		b.conn = nil
		b.encoder = nil
		b.reader = nil
	}
}

// Close 關閉 Socket 並清理暫存檔。
func (b *UnixSocketBus) Close() error {
	b.resetConn()
	if b.listener != nil {
		_ = b.listener.Close()
	}
	_ = os.Remove(b.socketPath)
	return nil
}
