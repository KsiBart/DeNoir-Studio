#!/bin/zsh
# After changing atelier/ui/brand/brand.json, logo.svg or logo-small.svg: regenerate everything derived from the brand.
#   the app icon (build/AppIcon.icns), the Dock icon (brand/logo.png), marketing/icon-1024.png and the DMG window
#   background (scripts/dmg/background.tiff). The app's UI, window and messages read brand.json at run time.
# Needs Google Chrome (headless). Commit the changed files afterwards.
set -e
cd "$(dirname "$0")/.."
scripts/build_icons.sh
NAME=$(.venv/bin/python -c "from atelier import config; print(config.DISPLAY_NAME)")
BG=scripts/dmg/background.html
sed "s|{{NAME}}|$NAME|g" $BG > build/dmg-background.html
cp atelier/ui/brand/logo-small.svg build/dmg-logo.svg  # 30 px: the small-size master
for s in 1 2; do
  scripts/render.sh build/dmg-background.html scripts/dmg/background$([[ $s == 2 ]] && echo @2x).png 660 420 $s
done
tiffutil -cathidpicheck scripts/dmg/background.png scripts/dmg/background@2x.png -out scripts/dmg/background.tiff >/dev/null
echo "brand applied: $NAME"
