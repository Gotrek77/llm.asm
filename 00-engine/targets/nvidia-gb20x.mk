# Target profile: NVIDIA Blackwell GB20x (SM120)
# Target SKUs: RTX 5090 (2B85), RTX 5090 Laptop (2C58)
# Status: LINUX-STATIC on RTX 5090 (bin/asm-llm-gpu) and RTX 5090 Laptop (also bin/qwen35); bare-metal UEFI driver HELP WANTED.
# Notes:
#   - Compute class BLACKWELL_COMPUTE_B (0xCEC0) takes QMD v05_00; nvrm.asm converts each v03 QMD.
#   - The SM86 kernel packs are re-encoded for SM120 at build time by -DSASS_SM120 (sass_sm86.inc).
#   - See 00-engine/PORTING_SM120.md.

TARGET_NAME       := nvidia-gb20x
GPU_VENDOR        := nvidia
GPU_ISA           := sm120
GPU_KERNEL_DIR    := sm86
SASS_ARCH         := SM120
SASS_DEFINES      := -DSASS_SM120
GPU_DRIVER        := nvidia_gb20x
GSP_FIRMWARE      ?=
BAREMETAL_DEFINES := -DQWEN35_ENGINE -DGPU_TARGET_GB20X
# Built only for SM86/SM89 and refused by gpu_init on GB20x; left out of LINUX_BINS.
UNPORTED_BINS     := multi-arch
