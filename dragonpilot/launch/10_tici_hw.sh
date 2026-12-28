# dp - TICI hardware detection (c3-0.11.1).
#
# Runs first (10_) because it exports TICI_HW / TICI_DOS / TICI_TRES that later
# hooks and process_config depend on. set_aux_panda is a helper called from
# set_tici_hw, not a registered hook.

# Determine the panda MCU type (F4=DOS, H7=TRES) and set the TICI_* env vars.
# The MCU type is a permanent hardware fact, so it is detected once and cached in
# /persist (survives fork switch / reset / reflash); every later boot reads the
# cache and skips the panda query entirely.
set_tici_hw() {
  grep -q "tici" /sys/firmware/devicetree/base/model 2>/dev/null || return 0
  export TICI_HW=1

  # first: nothing behind the hub (panda, modem) is on USB until this is done
  release_usb_hub

  install_panda_udev_rule
  install_panda_uevent_helper

  local cache="/persist/dp_dev_panda_mcu_type"
  local attempts=15 confirm=3         # give up after N reads; trust after M in a row
  local mcu="" count=0 last="" cur cached

  # dp - chmod the panda node even on the cached fast path: skipping detection
  # must not skip the permission fix, or pandad is the only thing left to do it
  fix_panda_usb_perms

  # --- fast path: trust a valid (F4/H7) cached value, no panda query or sleep ---
  cached=$(cat "$cache" 2>/dev/null)
  case "$cached" in
    F4|H7) mcu="$cached"; echo "panda MCU $mcu [cached]" ;;
  esac

  # --- slow path: detect, requiring M consecutive identical reads to reject a
  #     transient misread while the panda enumerates, then persist for next boot ---
  if [ -z "$mcu" ]; then
    echo "Querying panda MCU type..."
    for attempt in $(seq 1 "$attempts"); do
      # wait long while the panda is still coming up, short between confirmations
      if [ -n "$last" ]; then sleep 1; else sleep 3; fi

      # dp - AGNOS 20.8 has no udev panda rule; open the panda's node to comma first
      fix_panda_usb_perms

      # Only the internal panda exists here: the aux USB-C port isn't switched to
      # host mode until after this runs (see set_aux_panda), so a plain connect is
      # unambiguous - there is exactly one panda to read.
      cur="$(read_panda_mcu)"

      if [ -n "$cur" ] && [ "$cur" = "$last" ]; then
        count=$((count + 1))
      else
        count=1
        last="$cur"
      fi

      if [ -n "$cur" ] && [ "$count" -ge "$confirm" ]; then
        mcu="$cur"
        break
      fi
      echo "panda MCU read='${cur:-UNKNOWN}' (confirmed $count/$confirm, attempt $attempt/$attempts)"
    done

    if [ -z "$mcu" ]; then
      # dp - keep booting, the UI, settings, updates and SSH all work without a panda. pandad must not
      # start though (see process_config.py): the H7 one puts an F4 panda into DFU and can't get it out.
      # Nothing is cached, the next boot detects again.
      echo "TICI (UNKNOWN) detected after $attempts attempts, continuing without pandad"
      export TICI_PANDA_UNKNOWN=1
      return 0
    fi

    # Persist it so future boots skip detection. /persist is comma's protected,
    # read-only partition, so flip it rw just for this one write (happens once per
    # device) and back to ro. The fast-path cat above reads fine on a ro mount, so
    # only the write needs this. Any failure here is non-fatal: re-detect next boot.
    if sudo mount -o remount,rw /persist 2>/dev/null; then
      echo "$mcu" | sudo tee "$cache" >/dev/null 2>&1
      sudo mount -o remount,ro /persist 2>/dev/null
    fi
  fi

  # --- apply (外掛 NVMe 掛載已於 2026-12-20 刻意移除，見檔尾說明) ---
  if [ "$mcu" = "F4" ]; then
    echo "TICI (DOS) detected"
    export TICI_DOS=1
    set_aux_panda              # DOS uses pandad_tici, which supports a 2nd (aux) USB panda
  else
    echo "TICI (TRES) detected"
    export TICI_TRES=1
  fi
}

# Print F4 or H7, or nothing when no panda answers. A panda left in the ST bootloader (DFU) doesn't
# show up as a panda, but the bootloader reports its flash layout, which tells the two apart. pandad
# recovers it from there.
read_panda_mcu() {
  case "$(timeout -k 1s 10s python -c '
from panda_tici import Panda, PandaDFU
try:
  p = Panda(cli=False)
  print(p.get_mcu_type())
  p.close()
except Exception:
  if PandaDFU.usb_list():
    with PandaDFU(PandaDFU.usb_list()[0]) as dfu:
      print(dfu.get_mcu_type())
' 2>/dev/null)" in
    *McuType.F4*) echo "F4" ;;
    *McuType.H7*) echo "H7" ;;
  esac
}

# dp - take the comma three's internal USB hub out of reset (HUB_RST_N, GPIO 30, active low).
# AGNOS did this at every boot (gpio.sh: "gpio $HUB_RST_N 1") up to 20.3. 20.4 moved the GPIO
# setup into boot.sh and dropped pin 30 (agnos-builder a4206e4, #719; no reason is given there).
# On a C3 that relies on it the hub stays in reset, so the F4 panda
# never shows up on USB (UI: NO PANDA) while AGNOS <= 20.3 works. Same pin and level as the old
# gpio.sh, which ran on every device. "high" sets output + value in one step, without a low glitch.
release_usb_hub() {
  local gpio="/sys/class/gpio" pin=30 before
  [ -d "$gpio/gpio$pin" ] || echo "$pin" | sudo tee "$gpio/export" >/dev/null 2>&1
  if [ ! -d "$gpio/gpio$pin" ]; then
    echo "release_usb_hub: could not export GPIO $pin"
    return 0
  fi

  before="$(sudo cat "$gpio/gpio$pin/direction" 2>/dev/null)/$(sudo cat "$gpio/gpio$pin/value" 2>/dev/null)"
  if ! echo high | sudo tee "$gpio/gpio$pin/direction" >/dev/null 2>&1; then
    echo "release_usb_hub: could not drive GPIO $pin (was $before)"
    return 0
  fi
  echo "release_usb_hub: HUB_RST_N was $before, now $(sudo cat "$gpio/gpio$pin/direction" 2>/dev/null)/$(sudo cat "$gpio/gpio$pin/value" 2>/dev/null)"
  return 0
}

# dp - install a udev rule for the panda's USB IDs on older AGNOS builds that still
# ship udev. AGNOS 20.4+ (including 20.8) removed udev completely, so this is a no-op
# there and install_panda_uevent_helper handles it instead. Timeout-guarded so a
# blocked udev coldplug can never stall boot.
install_panda_udev_rule() {
  command -v udevadm >/dev/null 2>&1 || return 0
  if ! sudo timeout -k 1s 5s sh -ec '
    mkdir -p /run/udev/rules.d
    cat > /run/udev/rules.d/99-dragonpilot-panda.rules <<EOF
SUBSYSTEM=="usb", ATTRS{idVendor}=="bbaa", ATTRS{idProduct}=="ddcc", MODE="0666"
SUBSYSTEM=="usb", ATTRS{idVendor}=="bbaa", ATTRS{idProduct}=="ddee", MODE="0666"
SUBSYSTEM=="usb", ATTRS{idVendor}=="3801", ATTRS{idProduct}=="ddcc", MODE="0666"
SUBSYSTEM=="usb", ATTRS{idVendor}=="3801", ATTRS{idProduct}=="ddee", MODE="0666"
SUBSYSTEM=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="df11", MODE="0666"
EOF
    # Batch AGNOS GPIO permissions so coldplug does not block Panda USB events
    # (same trick as StarPilot: one chmod for all GPIOs instead of one per device).
    if [ -f /etc/udev/rules.d/99-gpio.rules ] && ! mountpoint -q /etc/udev/rules.d/99-gpio.rules; then
      sed "s/{} \\\\;/{} +/g" /etc/udev/rules.d/99-gpio.rules > /run/udev/rules.d/99-gpio.rules
      mount --bind /run/udev/rules.d/99-gpio.rules /etc/udev/rules.d/99-gpio.rules
    fi
    udevadm control --reload-rules
    for vid in bbaa 3801; do
      for pid in ddcc ddee; do
        udevadm trigger --subsystem-match=usb --attr-match=idVendor="$vid" --attr-match=idProduct="$pid"
      done
    done
    udevadm trigger --subsystem-match=usb --attr-match=idVendor=0483 --attr-match=idProduct=df11
  '; then
    echo "install_panda_udev_rule failed; continuing with chmod fallbacks"
  fi
  return 0
}
# dp - AGNOS 20.4+ (including 20.8) removed udev completely and replaced it with
# /usr/comma/uevent_helper.sh + uevent-helper.service (After=multi-user.target), which
# chmods USB device nodes to 664 root:root. comma is in the root group on AGNOS
# (agnos-builder userspace/base_setup.sh usermod -aG root,...), so 664 is already R+W for
# comma; the real gap is that comma.service starts before uevent-helper.service, and until
# then new USB nodes are 0600 root-only. Wrap uevent_helper.sh in /run (runtime-only,
# nothing persistent written) so every Panda/DFU USB add event gets 0666 no matter when it
# happens, and hook uevent-helper.service with a runtime ExecStartPost drop-in so it keeps
# our wrapper when it rewrites /sys/kernel/uevent_helper.
install_panda_uevent_helper() {
  [ -x /usr/comma/uevent_helper.sh ] && [ -e /sys/kernel/uevent_helper ] || return 0
  if ! sudo timeout -k 1s 5s sh -ec '
    cat > /run/dp_uevent_helper.sh <<"EOF"
#!/bin/sh
/usr/comma/uevent_helper.sh "$@"
if [ "$ACTION" = add ] && [ "$SUBSYSTEM" = usb ] && [ "$DEVTYPE" = usb_device ] && [ -r "/sys$DEVPATH/idVendor" ]; then
  read -r vid < "/sys$DEVPATH/idVendor" 2>/dev/null || exit 0
  read -r pid < "/sys$DEVPATH/idProduct" 2>/dev/null || exit 0
  case "$vid:$pid" in
    bbaa:ddcc|bbaa:ddee|3801:ddcc|3801:ddee|0483:df11)
      chmod 666 "/dev/$DEVNAME"
      ;;
  esac
fi
EOF
    chmod 755 /run/dp_uevent_helper.sh

    cat > /run/dp_panda_usb_init.sh <<"EOF"
#!/bin/sh
echo /run/dp_uevent_helper.sh > /sys/kernel/uevent_helper
for d in /sys/bus/usb/devices/*; do
  [ -r "$d/idVendor" ] || continue
  read -r vid < "$d/idVendor" 2>/dev/null || continue
  read -r pid < "$d/idProduct" 2>/dev/null || continue
  case "$vid:$pid" in
    bbaa:ddcc|bbaa:ddee|3801:ddcc|3801:ddee|0483:df11) ;;
    *) continue ;;
  esac
  read -r bus < "$d/busnum" 2>/dev/null || continue
  read -r dev < "$d/devnum" 2>/dev/null || continue
  node=$(printf "/dev/bus/usb/%03d/%03d" "$bus" "$dev") || continue
  [ -e "$node" ] && chmod 666 "$node"
done
exit 0
EOF
    chmod 755 /run/dp_panda_usb_init.sh

    mkdir -p /run/systemd/system/uevent-helper.service.d
    cat > /run/systemd/system/uevent-helper.service.d/99-dp-panda.conf <<"EOF"
[Service]
ExecStartPost=/run/dp_panda_usb_init.sh
EOF
    /run/dp_panda_usb_init.sh
    systemctl daemon-reload 2>/dev/null || true
  '; then
    echo "install_panda_uevent_helper failed; continuing with chmod fallbacks"
  fi
  return 0
}
# dp - AGNOS 20.4+ removed udev and its 98-panda.rules (MODE 0666 for the panda's USB IDs).
# New USB nodes are 0600 root-only until uevent-helper.service runs (it then sets 664
# root:root, which comma can use through the root group). Until then the comma user can't
# open the DOS (F4) panda over USB, so the MCU query read UNKNOWN in set_tici_hw. Give back
# 0666 on the panda's own IDs.
fix_panda_usb_perms() {
  local d vid pid node
  for d in /sys/bus/usb/devices/*; do
    [ -r "$d/idVendor" ] || continue
    vid=$(cat "$d/idVendor" 2>/dev/null); pid=$(cat "$d/idProduct" 2>/dev/null)
    case "$vid:$pid" in
      bbaa:ddcc|bbaa:ddee|3801:ddcc|3801:ddee|0483:df11) ;;
      *) continue ;;
    esac
    node=$(printf '/dev/bus/usb/%03d/%03d' "$(cat "$d/busnum")" "$(cat "$d/devnum")") || continue
    if [ -e "$node" ] && { [ ! -r "$node" ] || [ ! -w "$node" ]; }; then
      sudo chmod 666 "$node" || echo "fix_panda_usb_perms: chmod $node failed"
    fi
  done
  return 0
}

# The aux USB-C port (a600000.ssusb) boots in OTG idle ("none"); a 2nd panda
# plugged there only enumerates once the port is switched to USB host mode. Only
# DOS (pandad_tici) supports a 2nd USB panda, so this runs for F4 only, and only
# after set_tici_hw has fingerprinted the internal panda alone. Keep host mode
# only if a 2nd panda actually shows up; otherwise revert to "none" so the port
# stays usable as a USB device (PC connect) on units with no aux panda. Aux
# presence is dynamic (plug/unplug), so it is probed every boot, not cached.
set_aux_panda() {
  local mode="/sys/devices/platform/soc/a600000.ssusb/mode"
  [ -e "$mode" ] || return 0

  echo "Checking for aux panda (switching USB-C port to host mode)..."
  echo host | sudo tee "$mode" >/dev/null 2>&1
  for _ in $(seq 1 6); do          # ~3s budget; aux enumerated in ~1-2s in testing
    sleep 0.5
    fix_panda_usb_perms
    if [ "$(lsusb 2>/dev/null | grep -c 'comma.ai panda')" -ge 2 ]; then
      echo "aux panda detected (USB host mode kept)"
      return 0
    fi
  done

  echo "no aux panda found; reverting USB-C port to device mode"
  echo none | sudo tee "$mode" >/dev/null 2>&1
}
# ============================================================================
# [刻意移除] 外掛 NVMe 支援 — 2026-12-20，依 Merlin 要求移除
# 原本行為：C3 DOS（panda F4）開機時呼叫 mount_nvme()，最多等 10 秒找
#   /dev/nvme0n1p1，找到就掛載到 /data/media/0/realdata（loggerd log_root），
#   並把擁有者/權限設成 comma:comma 755。
# 移除後：realdata 一律是 /data 上的一般目錄，loggerd 自動建立、deleter 依
#   /data 剩餘空間刪舊 segment；沒插 NVMe 的 DOS 開機不再空等 10 秒。
# 注意：已裝 NVMe 的機器重開後不再掛載，NVMe 上的舊紀錄仍留在 NVMe 上，
#   不會出現在 realdata。請勿在未確認需求前加回。
# ============================================================================
DP_LAUNCH_HOOKS="$DP_LAUNCH_HOOKS set_tici_hw"
