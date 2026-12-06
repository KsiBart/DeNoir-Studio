#!/bin/zsh
# The brand logo -> the macOS app icon on Apple's macOS grid: the full-bleed tile (logo.svg, as iOS uses it) shrunk to an
# 824 px body in 1024, centred, with a drop shadow, so it sits like other apps in the Dock and Finder.
#   marketing/icon-1024.png, atelier/ui/brand/logo.png (Dock, 512) and build/AppIcon.icns (app bundles).
#   16 and 32 px (and their @2x) use the small-size master logo-small.svg, 128 px and up logo.svg.
# Run by scripts/apply_brand.sh after a logo change.
# --from-png: skip the render (needs Chrome) and use the committed marketing/icon-{16,32,64,1024}.png
set -e
cd "$(dirname "$0")/.."
mkdir -p build/AppIcon.iconset marketing
TMP=$(mktemp -d)
mac() {  # mac <logo.svg> <size> <out.png>: the logo on the macOS grid at that pixel size
  local s=$2 b=$(( ($2 * 824 + 1023) / 1024 ))
  (( b % 2 )) && b=$(( b + 1 ))  # an even body sits on whole pixels
  printf '<html><body style="margin:0;background:transparent"><img src="%s" width="%d" height="%d" style="position:absolute;left:%dpx;top:%dpx;filter:drop-shadow(0 %.2fpx %.2fpx rgba(0,0,0,.35))"></body></html>' \
    "$PWD/atelier/ui/brand/$1" $b $b $(( (s - b) / 2 )) $(( (s - b) / 2 )) $(( s * 12.0 / 1024 )) $(( s * 20.0 / 1024 )) > "$TMP/icon.html"
  scripts/render.sh "$TMP/icon.html" "$3" $s $s
}
if [[ "$1" != "--from-png" ]]; then
  mac logo.svg 1024 marketing/icon-1024.png
  mac logo.svg 512 atelier/ui/brand/logo.png
  for s in 16 32 64; do mac logo-small.svg $s marketing/icon-$s.png; done
fi
I=build/AppIcon.iconset
cp marketing/icon-16.png $I/icon_16x16.png
cp marketing/icon-32.png $I/icon_16x16@2x.png
cp marketing/icon-32.png $I/icon_32x32.png
cp marketing/icon-64.png $I/icon_32x32@2x.png
for s in 128 256 512; do
  sips -z $s $s marketing/icon-1024.png --out $I/icon_${s}x${s}.png >/dev/null
  sips -z $((s*2)) $((s*2)) marketing/icon-1024.png --out $I/icon_${s}x${s}@2x.png >/dev/null
done
iconutil -c icns $I -o build/AppIcon.icns
echo "built build/AppIcon.icns"
