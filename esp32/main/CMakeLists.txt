idf_component_register(SRCS "main.cc" INCLUDE_DIRS "." PRIV_REQUIRES esp_timer esp_psram spi_flash esp_app_format
  EMBED_FILES "models/kws.tflite" "models/vww.tflite" "models/ic.tflite" "models/ad.tflite"
  "real/real_kws.bin" "real/real_vww.bin" "real/real_ic.bin" "real/real_ad.bin")
target_compile_options(${COMPONENT_LIB} PRIVATE -O2)
if(ME_QUICK)  # short run for checking answers only: idf.py -D ME_QUICK=1 -B build_quick build
  target_compile_definitions(${COMPONENT_LIB} PRIVATE ME_QUICK)
endif()
