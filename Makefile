# Makefile  –  Boids PDC (MPI + OpenMP + SDL2 GUI)
#
# Usage:
#   make               – builds boids_sim.exe
#   make run           – 4 ranks, 2 OMP threads, 150 boids
#   make run NP=8 N=300 THREADS=4
#   make clean

CC      = mpicc
CFLAGS  = -O2 -fopenmp -std=c11 -Wall -Wextra \
          -I"C:/msys64/mingw64/include/SDL2"
LDFLAGS = -lmingw32 -lSDL2main -lSDL2 -lm

TARGET  = boids_sim
SRCS    = boids_main.c Boid.c Avoid.c
HDRS    = boids.h

# Configurable run parameters
NP      ?= 4
N       ?= 150
THREADS ?= 2

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(CC) $(CFLAGS) -o $@ $(SRCS) $(LDFLAGS)

run: $(TARGET)
	OMP_NUM_THREADS=$(THREADS) \
	"/c/Program Files/Microsoft MPI/Bin/mpiexec" -n $(NP) ./$(TARGET).exe $(N)

clean:
	rm -f $(TARGET).exe
