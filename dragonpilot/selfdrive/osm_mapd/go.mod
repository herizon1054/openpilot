module github.com/Candy0707/osm_mapd

go 1.22

// 核心引擎刻意維持零外部重型依賴（純 Go 標準函式庫），
// 以確保在 Comma 3/3X (Linux ARM64) 上編譯出最小體積且零 CGO 問題的靜態執行檔。
// 若需啟用原生 Cap'n Proto C/Go 綁定，可在 build tag `-tags capnp_native` 下引入：
// require capnproto.org/go/capnp/v3 v3.0.1-alpha.2
