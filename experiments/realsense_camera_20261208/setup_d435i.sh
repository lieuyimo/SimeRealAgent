#!/usr/bin/env bash
# D435i 前视相机一键就位：by-id 绑定 + AE/AWB 锁定 + 档位与帧率核验。
#
# 用法：  bash setup_d435i.sh [640x480|1280x720] [曝光微秒] [fps]
#         bash setup_d435i.sh status      # 只读，不改
#
# 不硬编码 /dev/videoN：D435i 一次注册 6 个节点，插拔后编号必跳。
# RGB 在 by-id 的 -video-index0；深度节点没有 by-id 链接，走 SDK（probe_camera.py）。
set -euo pipefail

SIZE="${1:-640x480}"
EXPOSURE="${2:-300}"
FPS="${3:-30}"

BY_ID_DIR=/dev/v4l/by-id
RGB_LINK=$(ls "$BY_ID_DIR" | grep -i "RealSense_TM__Depth_Camera_435i" | grep -- "-video-index0$" | head -1 || true)
if [[ -z "$RGB_LINK" ]]; then
    echo "找不到 D435i 的 RGB 节点。已插好？v4l2-ctl --list-devices 看看。" >&2
    exit 1
fi
DEV="$BY_ID_DIR/$RGB_LINK"

echo "设备 : $DEV"
echo "解析 : $(readlink -f "$DEV")"

if [[ "$SIZE" == "status" ]]; then
    v4l2-ctl -d "$DEV" --get-ctrl=auto_exposure,exposure_time_absolute,white_balance_automatic,white_balance_temperature,gain,power_line_frequency
    exit 0
fi

W=${SIZE%x*}; H=${SIZE#*x}

# 档位必须先确认：D435i 没有 1280x960，写错的尺寸会静默协商成别的，内参就错位了
if ! v4l2-ctl -d "$DEV" --list-formats-ext 2>/dev/null | grep -q "Size: Discrete $SIZE"; then
    echo "D435i 不支持 $SIZE。可用：" >&2
    v4l2-ctl -d "$DEV" --list-formats-ext 2>/dev/null | grep -o "Size: Discrete [0-9x]*" | sed 's/Size: Discrete /  /' | sort -u >&2
    exit 1
fi

echo -n "锁定 AE/AWB ... "
# 顺序有讲究：先把 AE 切手动，exposure_time_absolute 才可写（否则 inactive）。
v4l2-ctl -d "$DEV" -c auto_exposure=1 >/dev/null
v4l2-ctl -d "$DEV" -c exposure_time_absolute="$EXPOSURE" >/dev/null
v4l2-ctl -d "$DEV" -c white_balance_automatic=0 >/dev/null
v4l2-ctl -d "$DEV" -c white_balance_temperature=4600 >/dev/null
v4l2-ctl -d "$DEV" -c power_line_frequency=1 >/dev/null   # 50 Hz
# gain 在 AE 刚切手动时写会 EPERM，重试一次
v4l2-ctl -d "$DEV" -c gain=32 >/dev/null 2>&1 || v4l2-ctl -d "$DEV" -c gain=32 >/dev/null
echo "ok"

echo "读回 :"
v4l2-ctl -d "$DEV" --get-ctrl=auto_exposure,exposure_time_absolute,white_balance_automatic,white_balance_temperature,gain | sed 's/^/  /'

echo -n "取流核验 ${W}x${H}@${FPS} ... "
# 640x480 在 D435i 上默认是 60 fps（36.8 MB/s YUYV），双机位并发会把 USB 带宽吃掉一半。
# 计划要的是 30 fps，这里显式设并核验。
v4l2-ctl -d "$DEV" --set-parm "$FPS" >/dev/null 2>&1 || true
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
if ! ffmpeg -v error -f v4l2 -framerate "$FPS" -video_size "$SIZE" -i "$DEV" -t 2 -f null - 2>"$TMP/err"; then
    echo "失败"; cat "$TMP/err" >&2; exit 1
fi
# 数一下 2 秒里到底来了多少帧（-f null 不打印帧数时用 rawvideo 落盘算）
FRAMES=$(ffmpeg -v error -f v4l2 -framerate "$FPS" -video_size "$SIZE" -i "$DEV" -t 2 -f rawvideo -pix_fmt yuyv422 - 2>/dev/null | wc -c)
BPP=$((W * H * 2))
GOT=$((FRAMES / BPP / 2))
echo "$((FRAMES / BPP)) 帧 / 2 s ≈ ${GOT} fps"
if [ "$GOT" -ne "$FPS" ]; then
    echo "  ⚠ 不等于目标 $FPS fps：设备可能忽略 --set-parm，或带宽不足" >&2
fi

echo
echo "内参（640x480 出厂，本机实测）：fx 604.311 fy 603.709 cx 325.151 cy 244.742，畸变全零"
echo "下一步：python3 probe_camera.py plane   # 深度流拟桌面，得相机相对桌面的高度与俯角"
