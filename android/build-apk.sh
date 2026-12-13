#!/bin/sh
set -eu
SDK="${ANDROID_HOME:-/tmp/android-sdk}"
BT="$SDK/build-tools/34.0.0"
JAR="$SDK/platforms/android-34/android.jar"
ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC="$ROOT/app/src/main"
OUT="${TMPDIR:-/tmp}/garlic-apk-build"
rm -rf "$OUT"
mkdir -p "$OUT/compiled" "$OUT/classes" "$OUT/dex"
"$BT/aapt2" compile --dir "$SRC/res" -o "$OUT/compiled.zip"
unzip -q -o "$OUT/compiled.zip" -d "$OUT/compiled"
"$BT/aapt2" link \
  -o "$OUT/base.apk" \
  -I "$JAR" \
  --manifest "$SRC/AndroidManifest.xml" \
  -A "$SRC/assets" \
  --min-sdk-version 26 \
  --target-sdk-version 34 \
  --auto-add-overlay \
  "$OUT/compiled"/*.flat
javac --release 17 -classpath "$JAR" -d "$OUT/classes" \
  "$SRC/java/com/dynogatorlabs/garlicllm/"*.java
"$BT/d8" --lib "$JAR" --min-api 26 --output "$OUT/dex" "$OUT/classes/com/dynogatorlabs/garlicllm/"*.class
python3 - <<PY
import zipfile
apk = "$OUT/base.apk"
dex = "$OUT/dex/classes.dex"
with zipfile.ZipFile(apk, "a") as z:
    z.write(dex, "classes.dex")
PY
KS="$ROOT/debug.keystore"
if [ ! -f "$KS" ]; then
  keytool -genkeypair -keystore "$KS" -storepass android -keypass android \
    -alias androiddebugkey -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=DynoGatorLabs, OU=Garlic, O=DynoGatorLabs, L=Penrose, ST=CO, C=US"
fi
"$BT/zipalign" -f -p 4 "$OUT/base.apk" "$OUT/aligned.apk"
"$BT/apksigner" sign --ks "$KS" --ks-key-alias androiddebugkey \
  --ks-pass pass:android --key-pass pass:android \
  --out "$ROOT/garlic-llm-fork.apk" "$OUT/aligned.apk"
"$BT/apksigner" verify "$ROOT/garlic-llm-fork.apk"
ls -lh "$ROOT/garlic-llm-fork.apk"
