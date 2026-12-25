#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
R="/opt/sg-private/rattle-toolchain-20261219/compiler"
LOGIC_ROOT="/opt/sg-private/claude-rattle-i5-20261221/fork"
CALL_TABLE="/opt/sg-private/q4-llama-rattle-msi-385b1535/table/src"
LOGIC_HASHES="/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/linux.hashes"
CHECKED_LOGIC="/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/checked-linux"

args=(--threads 1 --crate-name esp32_hw_emu --logic-hashes "$LOGIC_HASHES" --checked-logic "$CHECKED_LOGIC")
while IFS=$'\t' read -r name path; do
  if [[ "$name" == RattleCallTable ]]; then path="$CALL_TABLE"; else path="$LOGIC_ROOT/$path"; fi
  args+=(--logic "$name=$path")
done < logic.tsv
proof=(--antt "Lib.antt=$PWD/Lib.antt" --antt "Esp32HwEmu.antt=$PWD/Esp32HwEmu.antt")

mkdir -p out
echo "[1/4] rattle theorem..."
timeout 120 nice -n 10 "$R" theorem --output out/esp32_hw_emu.theorem "${args[@]}" "${proof[@]}" esp32_hw_emu_contracts.rt
echo "[2/4] rattle typing..."
timeout 120 nice -n 10 "$R" typing --output out/esp32_hw_emu.typing "${args[@]}" out/esp32_hw_emu.theorem
echo "[3/4] rattle verdict (unconditional ELF, ZERO --unproved)..."
timeout 120 nice -n 10 "$R" verdict --output out/esp32_hw_verdict.elf "${args[@]}" out/esp32_hw_emu.theorem
./out/esp32_hw_verdict.elf
echo "Unconditional verdict ELF exited 0!"

echo "[4/4] Generating & running 6 negative soundness mutants..."
python3 - <<'PY'
from pathlib import Path
src = Path("esp32_hw_emu_contracts.rt").read_text()

mutants = {
    "mut1_flash_oob.rt": src.replace("esp32_partition_bounds_check(65536, 856064, 46349, 3089430, 4194304)",
                                     "esp32_partition_bounds_check(65536, 856064, 46349, 3300000, 4194304)"),
    "mut2_dram_wifi_oom.rt": src.replace("esp32_dram_realistic_budget(65536, 32768, 176128, 16384, 327680)",
                                         "esp32_dram_realistic_budget(131072, 32768, 176128, 16384, 327680)"),
    "mut3_xip_admit_broken.rt": src.replace("if rel_off + read_len <= part_size { 1 } else { 0 }",
                                            "if rel_off <= part_size { 1 } else { 0 }"),
    "mut4_q3_overflow.rt": src.replace("esp32_q3_mac_bound(4, 127)", "esp32_q3_mac_bound(5, 127)"),
    "mut5_cli_shell_bypass.rt": src.replace("if has_shell_meta == 0 {", "if has_shell_meta <= 1 {"),
    "mut6_cli_dotdot_bypass.rt": src.replace("if has_dotdot == 0 {", "if has_dotdot <= 1 {"),
}
for name, content in mutants.items():
    assert content != src, f"Mutant {name} identical to source!"
    Path(name).write_text(content)
PY

for m in mut1_flash_oob.rt mut2_dram_wifi_oom.rt mut3_xip_admit_broken.rt mut4_q3_overflow.rt mut5_cli_shell_bypass.rt mut6_cli_dotdot_bypass.rt; do
  rc=0
  timeout 60 nice -n 10 "$R" theorem --output "out/${m%.rt}.thm" "${args[@]}" "${proof[@]}" "$m" > "out/${m%.rt}.log" 2>&1 || rc=$?
  test "$rc" -eq 1
  echo "  REJECTED (rc=1): $m"
done
sha256sum esp32_hw_emu_contracts.rt Esp32HwEmu.antt out/esp32_hw_emu.theorem out/esp32_hw_emu.typing out/esp32_hw_verdict.elf
echo "ALL_HW_EMU_THEOREMS_TYPING_VERDICT_AND_6_MUTANTS_PASSED"
