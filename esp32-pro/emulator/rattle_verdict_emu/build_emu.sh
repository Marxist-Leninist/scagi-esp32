#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
R="/opt/sg-private/rattle-toolchain-20261219/compiler"
CORE="/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out"

"$R" bodies --threads 1 --crate-name esp32_hw_emu --library-crates core \
    --interface "$CORE/core.rti" --codegen-interface "$CORE/core.rtc" \
    --output esp32_hw_emu.rtb esp32_hw_emu.rt
"$R" object -O3 --no-fallback --threads 1 --crate-name esp32_hw_emu --library-crates core \
    --output esp32_hw_emu.rto esp32_hw_emu.rtb "$CORE/core.rtg"
"$R" imports --crate-name esp32_hw_emu --output esp32_hw_emu_imp.o "$CORE/core.rto" esp32_hw_emu.rto
cc -shared -Wl,-z,nodelete esp32_hw_emu_imp.o -pthread -o esp32_hw_emu_base.so
"$R" link --unproved --crate-name esp32_hw_emu --output libscagi_esp32_hw_emu.so \
    --image esp32_hw_emu_base.so "$CORE/core.rto" esp32_hw_emu.rto
nm -D libscagi_esp32_hw_emu.so | grep ' T rattle_emu_'
sha256sum esp32_hw_emu.rt libscagi_esp32_hw_emu.so
echo "EMU_BUILD_OK"
