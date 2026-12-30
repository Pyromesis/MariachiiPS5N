# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
.SUFFIXES:
include $(DEVKITPRO)/libounce/switch2_rules

TARGET := audio_timing_cts
BUILD := build
APP_TITLE := Mariachii Audio & Timing CTS
APP_AUTHOR := Mariachii Open-Source Project
APP_VERSION := 1.0.0
ARCH := $(SWITCH2_CPU) -mtp=soft -fPIE
CFLAGS := -g -Wall -Wextra -Werror -O2 -ffunction-sections $(ARCH) $(INCLUDE) -D__SWITCH__
LDFLAGS := -specs=$(DEVKITPRO)/libnx/switch.specs -g $(ARCH)
LIBS := -lvulkan -lnx -lm
LIBDIRS := $(PORTLIBS) $(LIBNX)

ifneq ($(BUILD),$(notdir $(CURDIR)))
export OUTPUT := $(CURDIR)/$(TARGET)
export TOPDIR := $(CURDIR)
export VPATH := $(CURDIR)/source
export DEPSDIR := $(CURDIR)/$(BUILD)
export LD := $(CC)
export OFILES := main.o
export INCLUDE := $(foreach dir,$(LIBDIRS),-I$(dir)/include) -I$(DEPSDIR)
export LIBPATHS := $(foreach dir,$(LIBDIRS),-L$(dir)/lib)
export NROFLAGS += --nacp=$(OUTPUT).nacp
.PHONY: all clean
all:
	@mkdir -p $(BUILD)
	@set -e; for s in shaders/*; do \
		base=$$(basename "$$s" | tr . _); \
		glslangValidator -V --vn "$${base}_spv" -o "$(BUILD)/$${base}_spv.h" "$$s" >/dev/null; \
	done
	@$(MAKE) --no-print-directory -C $(BUILD) -f $(CURDIR)/Makefile
clean:
	@rm -fr $(BUILD) $(TARGET).nro $(TARGET).nacp $(TARGET).elf
else
.PHONY: all
all: $(OUTPUT).nro
$(OUTPUT).nro: $(OUTPUT).elf $(OUTPUT).nacp
$(OUTPUT).elf: main.o
-include main.d
endif
