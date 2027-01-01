# Small AI models on an ESP32

Times four INT8 models from [MLPerf Tiny](https://github.com/mlcommons/tiny) on an ESP32 and checks that the answers match a PC's. These use our own method and aren't official MLPerf results.

Tested on a LilyGO T-Beam V1.2 (original ESP32, 240 MHz, 4 MB flash, 8 MB PSRAM). The test needs PSRAM, to hold the list of timings. Wi-Fi, Bluetooth and LoRa are never started.

## Build it

You need ESP-IDF 5.5.7.

1. Download the four models into `main/models/` as `kws.tflite`, `vww.tflite`, `ic.tflite` and `ad.tflite`. Their addresses and checksums are in `../configs/T11_*.json`.
2. Make the real test inputs. `tools/make_real_inputs.py` explains which public datasets it needs. We don't redistribute the data. Then run `python tools/prepare_real_inputs.py`.
3. Build and load it:

```bash
idf.py set-target esp32 build
idf.py -p PORT flash
```

To build it without the MAC16 kernels, add `-D SDKCONFIG_DEFAULTS="sdkconfig.defaults;sdkconfig.generic"`.

## Run it

```bash
python tools/capture.py PORT capture.log     # about 15 minutes
python tools/reference.py capture.log        # compares the answers with this computer's
```

Only use the speeds if the answers match. Then, from the folder above this one, `python esp32/tools/to_results.py <log> fast` turns the log into result files.

**Don't trust the simulator for this.** In Espressif's QEMU (9.2.2), the MAC16 kernels gave wrong answers for three of the four models. On the real chip they were right.

`run_on_mac.sh` is the script we use ourselves. It backs up the board, loads a ready-made build and saves the log.
