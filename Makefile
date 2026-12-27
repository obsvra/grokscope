UNAME_S := $(shell uname -s)
CC ?= cc

ifeq ($(UNAME_S),Darwin)
  CFLAGS  := -O3 -std=c11 -Wall -Wextra -pthread -DACCELERATE_NEW_LAPACK
  LDFLAGS := -framework Accelerate -lm
else
  CFLAGS  := -O3 -std=c11 -Wall -Wextra -pthread
  LDFLAGS := -lopenblas -lm
endif

BUILD_DIR := build
PROGS := grokking bottleneck s5_grok poison mystery1_poison mystery2_valley mystery3_s5_prune irrep_surgery auto_curriculum_sgd transformer_and_inversion online_cast_and_pothole bypass_stress_test modern_mlp_rmsnorm_cast rmsnorm_and_blind_schur
BINS  := $(addprefix $(BUILD_DIR)/,$(PROGS))

.PHONY: all clean check run-baseline run-bottleneck run-s5 run-poison run-mystery1 run-mystery2 run-mystery3 run-irrep-surgery run-inv5 run-inv6 run-inv7 run-inv8 run-inv9 run-inv10 run-all

all: $(BINS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%: src/%.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) $< $(LDFLAGS) -o $@

clean:
	rm -rf $(BUILD_DIR)

# Fast compile + startup self-check sanity (does not overwrite data/*.json)
check: all
	./$(BUILD_DIR)/poison --calibrate
	./$(BUILD_DIR)/bottleneck --calibrate
	./$(BUILD_DIR)/rmsnorm_and_blind_schur --check

# Exact reproduction targets (writes JSON outputs into data/)
run-baseline: $(BUILD_DIR)/grokking
	cd data && ../$(BUILD_DIR)/grokking --run-all quad adamw 0.01 1500 1.0

run-bottleneck: $(BUILD_DIR)/bottleneck
	cd data && ../$(BUILD_DIR)/bottleneck --run-all 0.5 4000 0.5 6000

run-s5: $(BUILD_DIR)/s5_grok
	cd data && ../$(BUILD_DIR)/s5_grok --run-all 1.0 2500 0.8 6000

run-poison: $(BUILD_DIR)/poison
	cd data && ../$(BUILD_DIR)/poison --run-all 1.0 4.0 4000

run-mystery1: $(BUILD_DIR)/mystery1_poison
	cd data && ../$(BUILD_DIR)/mystery1_poison

run-mystery2: $(BUILD_DIR)/mystery2_valley
	cd data && ../$(BUILD_DIR)/mystery2_valley

run-mystery3: $(BUILD_DIR)/mystery3_s5_prune
	cd data && ../$(BUILD_DIR)/mystery3_s5_prune

run-irrep-surgery: $(BUILD_DIR)/irrep_surgery
	cd data && ../$(BUILD_DIR)/irrep_surgery --run-all 0.8 2000

run-inv5: $(BUILD_DIR)/auto_curriculum_sgd
	cd data && ../$(BUILD_DIR)/auto_curriculum_sgd --run-all 0.8 0.3 2.0

run-inv6: $(BUILD_DIR)/transformer_and_inversion
	cd data && ../$(BUILD_DIR)/transformer_and_inversion --run-all 0.003 2.0 2000 0.003 2.0 2000

run-inv7: $(BUILD_DIR)/online_cast_and_pothole
	cd data && ../$(BUILD_DIR)/online_cast_and_pothole --run-all 0.003 1.0 1200

run-inv8: $(BUILD_DIR)/bypass_stress_test
	cd data && ../$(BUILD_DIR)/bypass_stress_test --run-all 1.0 4.0 0.001 1.0 1200

run-inv9: $(BUILD_DIR)/modern_mlp_rmsnorm_cast
	cd data && ../$(BUILD_DIR)/modern_mlp_rmsnorm_cast --run-all 2.0

run-inv10: $(BUILD_DIR)/rmsnorm_and_blind_schur
	cd data && ../$(BUILD_DIR)/rmsnorm_and_blind_schur

run-all: run-baseline run-bottleneck run-s5 run-poison run-mystery1 run-mystery2 run-mystery3 run-irrep-surgery run-inv5 run-inv6 run-inv7 run-inv8 run-inv9 run-inv10
