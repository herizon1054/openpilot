# osm_mapd Makefile — CandyPilot 專用建置與測試腳本
# Author: Candy

APP_NAME      := osm_mapd
TRACKTEST     := tracktest
BIN_DIR       := bin
VERSION       ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo "dev")
LDFLAGS       := -s -w -X main.Version=$(VERSION)

.PHONY: all build build-arm64 build-amd64 build-tracktest test vet track-smoke clean

all: vet test build-arm64 build-tracktest

# 本地架構建置
build:
	@mkdir -p $(BIN_DIR)
	CGO_ENABLED=0 go build -ldflags="$(LDFLAGS)" -o $(BIN_DIR)/$(APP_NAME) ./cmd/osm_mapd

# Comma 3 / 3X 專用 Linux ARM64 靜態執行檔（零外部動態庫依賴）
build-arm64:
	@mkdir -p $(BIN_DIR)
	CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -ldflags="$(LDFLAGS)" -o $(BIN_DIR)/$(APP_NAME)-linux-arm64 ./cmd/osm_mapd

# 開發機 / CI 用 Linux AMD64 靜態執行檔
build-amd64:
	@mkdir -p $(BIN_DIR)
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -ldflags="$(LDFLAGS)" -o $(BIN_DIR)/$(APP_NAME)-linux-amd64 ./cmd/osm_mapd

# 標準離線 GPS 軌跡測試工具
build-tracktest:
	@mkdir -p $(BIN_DIR)
	CGO_ENABLED=0 go build -ldflags="$(LDFLAGS)" -o $(BIN_DIR)/$(TRACKTEST) ./cmd/tracktest

# 執行 Go 靜態檢查
vet:
	go vet ./...

# 執行所有單元測試
test:
	go test -v -race ./...

# 執行高雄範例軌跡離線回歸測試
track-smoke: build-tracktest
	./$(BIN_DIR)/$(TRACKTEST) \
		--tiles ./testdata \
		--track ./testdata/sample_track_kaohsiung.csv \
		--expect ./testdata/expected_kaohsiung.json

clean:
	rm -rf $(BIN_DIR)
