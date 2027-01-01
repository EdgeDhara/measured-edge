# How we test

The aim is that anyone with the same hardware can repeat a test and get a similar number.

## Before a run
- 64-bit Raspberry Pi OS, with the desktop switched off and nothing else running.
- No overclocking, and the default processor governor.
- Cooling, software versions and board details are saved with every result. Room temperature and power supply rating are saved when we know them; for some early runs we don't.
- The board idles for at least 60 seconds, then until the chip is at or below 50 °C or 10 minutes have passed. The result records whether it got there.

## During a run
- One image (or input) at a time.
- 20 warm-up inferences that aren't counted.
- Then at least 200 inferences and at least 60 seconds, whichever takes longer.
- Only the inference call is timed, not loading, resizing or post-processing.
- Temperature, clock speed and power flags are sampled about every half second.
- Settings are interleaved, so no setting always runs first.

## On an ESP32
- The same counts apply: 20 warm-up inferences, then at least 200 inferences and 60 seconds, 3 repeats, settings interleaved.
- The chip times itself, around the inference call only, and the radios stay off.
- We don't report temperature, because this chip has no calibrated sensor for it.
- We compare the board's answers with a PC's on the same inputs before we use any speed.

## What we publish
- The median of 3 runs, with p95 and the spread between runs.
- "Cool start" (first 10% of a run) and "sustained" (second half), because small boards slow down as they heat up.
- The highest temperature, and the share of the run spent below full clock speed.

We aim to repeat headline settings on different days. Pages say when that hasn't happened yet.

## What we leave out
- Any run with under-voltage.
- Any run where something else was using the board, or where the cooling was faulty.
- Any INT8 speed from a model that hasn't been calibrated on real data and compared with its FP32 version on separate data.

These runs stay in the repository, and `results/run_status.csv` gives the reason.

## Fair comparisons
- Every runtime gets the same model weights and input size.
- Each runtime uses its normal recommended CPU settings, with no special tuning for one of them.
- Failures are reported too, such as a model that doesn't fit in memory.
