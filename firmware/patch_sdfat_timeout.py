Import("env")
import os
import re

sdfat_src = os.path.join(
    env.subst("$PROJECT_LIBDEPS_DIR"),
    env.subst("$PIOENV"),
    "SdFat",
    "src",
    "SdCard",
)

hdr = os.path.join(sdfat_src, "SdCardInfo.h")
if os.path.isfile(hdr):
    txt = open(hdr, "r", encoding="utf-8", errors="ignore").read()
    new_txt = re.sub(
        r"const uint16_t SD_WRITE_TIMEOUT = \d+;",
        "const uint16_t SD_WRITE_TIMEOUT = 5000;",
        txt,
        count=1,
    )
    if new_txt != txt:
        open(hdr, "w", encoding="utf-8", newline="\n").write(new_txt)
        print("[patch_sdfat_timeout] SD_WRITE_TIMEOUT = 5000 ms")

spi_cpp = os.path.join(sdfat_src, "SdSpiCard", "SdSpiCard.cpp")
if os.path.isfile(spi_cpp):
    txt = open(spi_cpp, "r", encoding="utf-8", errors="ignore").read()
    old_fn = """bool SdSpiCard::waitReady(uint16_t ms) {
  Timeout timeout(ms);
  while (spiReceive() != 0XFF) {
    if (timeout.timedOut()) {
      return false;
    }
  }
  return true;
}"""
    new_fn = """bool SdSpiCard::waitReady(uint16_t ms) {
  Timeout timeout(ms);
  uint32_t polls = 0;
  while (spiReceive() != 0XFF) {
    if (timeout.timedOut()) {
      return false;
    }
    if (++polls >= 64) {
      delay(1);
      polls = 0;
    }
  }
  return true;
}"""
    if "uint32_t polls = 0;" not in txt and old_fn in txt:
        open(spi_cpp, "w", encoding="utf-8", newline="\n").write(txt.replace(old_fn, new_fn, 1))
        print("[patch_sdfat_timeout] SdSpiCard::waitReady delay(1)")
