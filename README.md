# ScAGI ESP32 — tiny offline neural language model
An initial **working host-tested** int8 recurrent character language model intended for common ESP32 and ESP32-S3 boards. It learns a next-character distribution from a small self-authored synthetic corpus; there is no network access, cloud inference, retrieval, scripted answer table, or downloaded model. This is an embedded learning demo, not a general-purpose chatbot.

## Try it on a computer (no dependencies beyond C compiler and Python 3)
```sh
python3 tests/test_host.py
cc -std=c11 -O2 main/model.c main/host.c -o scagi
./scagi "the oak"
```
The first command compares actual C hidden states and logits exactly against independently generated Python integer fixtures.

## ESP32 / ESP32-S3
With the official ESP-IDF installed and activated:
```sh
idf.py set-target esp32      # or esp32s3
idf.py build
idf.py -p /dev/ttyUSB0 flash monitor
```
On Windows replace the serial port with its COM number. On boot the serial console prints an 80-character greedy completion; enter a short prompt and press Enter for another. The console can be closed with Ctrl+]. No Wi-Fi, PSRAM, filesystem, model download, microphone or cloud account is required.

**Qualification:** only the core/host executable has been built and tested here. ESP-IDF toolchain and a physical board were not available; the firmware project is staged for those checks, not represented as already flashed, benchmarked or hardware-verified.

## Model and memory
- 44-character vocabulary, 24 recurrent hidden units; learned embedding, full recurrent matrix, output head and bias, 2,732 int8 parameters.
- Recurrent state is 24 bytes, logits 176 bytes, temporary hidden state 24 bytes. Weight payload 2,732 bytes (~2.67 KiB) in read-only firmware data, plus vocabulary and code. These are array-size calculations, not measured ESP-IDF total memory; the RTOS, standard I/O, stack and firmware image add overhead.
- Integer softsign activation, int32 accumulation, deterministic lowest-index argmax. Worst-case accumulation bounded by 25×127×127 = 403,225; numerator 51,209,575, safely within int32. Unsupported characters map to space.
- 800 seeded CPU-only training updates, 308 training sentences, 76 distinct held-out combinations. Quantized held-out next-character accuracy 89.91% (1,924/2,140), NLL 0.2574 nat/character. This highly templated corpus is deliberately tiny; high accuracy is not evidence of generalization beyond the template. Greedy continuations may repeat.
- Rattle: `rattle/integer_kernel.rt` contains a source-only host contract candidate for integer softsign magnitude. It is not yet machine-checked or compiled to ESP32. The actual firmware uses portable C, not an unverified Xtensa/RISC-V compiler backend.

## Reproduce training (offline)
Python 3 and NumPy 2.2.6:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 tools/train.py
python3 tests/test_host.py
```
The script contains all self-authored training text, freezes a separate held-out split, trains a real recurrent neural network and emits reproducible int8 weights, fixtures and measured metrics. See `tests/training.json`. Code, model weights and synthetic corpus are MIT-licensed.

Additional host checks: run `python3 tests/test_integer.py` for 132 independent standard-library integer parity prompts (including out-of-vocabulary characters) and host syntax checking of the actual firmware entry against minimal FreeRTOS API declarations. This syntax check is not an ESP-IDF or hardware qualification. The included training run was repeated on the same NumPy 2.2.6 environment and emitted byte-identical weight, fixture and metric files.
