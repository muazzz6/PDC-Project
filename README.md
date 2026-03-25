# PDC Boids Simulation

This project runs a boids flocking simulation using MPI + OpenMP with an SDL2 window.

## Technologies Used
- `C` (C11)
- `MPI` (Microsoft MPI / `mpiexec` for multi-process parallelism)
- `OpenMP` (`OMP_NUM_THREADS` for multi-threading per MPI rank)
- `SDL2` (real-time rendering and keyboard input)

## Files
- `boids_main.c`
- `Boid.c`
- `Avoid.c`
- `boids.h`
- `Makefile`

## Purpose Of Each File
- `boids_main.c`: Program entry point, MPI initialization/finalization, rank partitioning, simulation loop, SDL event/render handling, and global synchronization.
- `Boid.c`: Core boid behavior and math (alignment, separation, cohesion, velocity/position updates).
- `Avoid.c`: Obstacle setup and obstacle-avoidance force logic.
- `boids.h`: Shared constants, structs, and function declarations used by all C files.
- `Makefile`: Build and run recipes (compiler flags, libraries, run parameters).
- `SDL2.dll`: Runtime SDL2 dependency required by `boids_sim.exe` on Windows.

## Build
The `Makefile` builds `boids_sim.exe`.

```sh
make
```

If `make` is not installed in your PowerShell session, you can still run the already-built `boids_sim.exe` directly.

## Commands To Run
From `e:\PDC-Project` in PowerShell:

```powershell
# Build (if make is installed)
make

# Run with default-style values (4 MPI ranks, 2 OMP threads, 150 boids)
$env:OMP_NUM_THREADS="2"
& "C:\Program Files\Microsoft MPI\Bin\mpiexec.exe" -n 4 .\boids_sim.exe 150

# Run with custom values example (8 ranks, 4 threads, 300 boids)
$env:OMP_NUM_THREADS="4"
& "C:\Program Files\Microsoft MPI\Bin\mpiexec.exe" -n 8 .\boids_sim.exe 300

# Clean build output (if make is installed)
make clean
```

## How To Run (Windows)
1. Make sure these are available:
- `boids_sim.exe` in the project folder
- `SDL2.dll` in the project folder
- Microsoft MPI installed at `C:\Program Files\Microsoft MPI\Bin\mpiexec.exe`

2. Run this command in PowerShell from `e:\PDC-Project`:

```powershell
$env:OMP_NUM_THREADS="2"
& "C:\Program Files\Microsoft MPI\Bin\mpiexec.exe" -n 4 .\boids_sim.exe 150
```

Meaning:
- `-n 4`: 4 MPI ranks
- `OMP_NUM_THREADS=2`: 2 OpenMP threads per rank
- `150`: number of boids

3. Change values as needed:
- Increase/decrease `-n` for MPI process count.
- Increase/decrease `OMP_NUM_THREADS` for thread count per process.
- Change the last number (`150`) to set boid count.

## Where MPI And OpenMP Are Used
- `MPI` usage is mainly in `boids_main.c`:
- `MPI_Init` / `MPI_Finalize` start and end distributed execution.
- `create_mpi_boid_type()` builds `MPI_BOID_DATA` so boid structs can be exchanged safely.
- `MPI_Allgatherv` shares boid state from each rank to all ranks every step.
- `MPI_Bcast` broadcasts control flags (for example, quit/state sync) from rank 0 to all ranks.

- `OpenMP` usage is mainly in `boids_main.c`:
- `#pragma omp parallel for schedule(dynamic, 4)` parallelizes local boid updates across threads in each rank.
- `omp_get_max_threads()` is used for reporting active thread configuration.

In short:
- `MPI` = parallelism across processes/ranks.
- `OpenMP` = parallelism across CPU threads within each rank.

## Controls
- `ESC` or `Q`: quit
- `,`: walls mode
- `.`: circle mode
- `1`: alignment toggle
- `2`: separation toggle
- `3`: obstacle avoidance toggle
- `4`: cohesion toggle
- `5`: noise toggle
- `-` and `=`: decrease/increase scale

## Clean
```sh
make clean
```
