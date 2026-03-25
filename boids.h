/*
 * boids.h  –  shared types, constants, and inline Vec2 math
 *
 * Converted from Processing (Boids simulation) to C with
 * PDC (Parallel Distributed Computing) using MPI + OpenMP.
 *
 * Parallelism strategy
 * --------------------
 *  - MPI  : each rank owns a contiguous slice of the global boid array.
 *           MPI_Allgatherv shares every boid's position/velocity to every
 *           rank before flocking forces are computed.
 *  - OpenMP: the per-boid update loop inside each rank is threaded with
 *            #pragma omp parallel for.
 *
 * Build:
 *   mpicc -O2 -fopenmp -std=c11 -o boids_sim boids_main.c Boid.c Avoid.c -lm
 * Run:
 *   mpirun -np 4 ./boids_sim 200       (200 = number of boids, optional)
 */

#ifndef BOIDS_H
#define BOIDS_H

#define _USE_MATH_DEFINES
#ifndef M_PI
#  define M_PI 3.14159265358979323846
#endif

#include <mpi.h>
#include <omp.h>
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdbool.h>
#include <time.h>

/* ------------------------------------------------------------------ */
/*  Simulation world dimensions                                         */
/* ------------------------------------------------------------------ */
#define WIDTH        1024
#define HEIGHT       576

/* Number of simulation time-steps to run */
#define NUM_STEPS    500

/* Maximum static array sizes */
#define MAX_BOIDS    2000
#define MAX_AVOIDS   400

/* How often a boid refreshes its neighbour list (every N ticks) */
#define THINK_PERIOD 5

/* ------------------------------------------------------------------ */
/*  Tunable simulation parameters  (set by recalculate_constants)      */
/* ------------------------------------------------------------------ */
extern float g_scale;
extern float g_maxSpeed;
extern float g_friendRadius;
extern float g_crowdRadius;
extern float g_avoidRadius;
extern float g_coheseRadius;

/* Behaviour toggles */
extern bool opt_friend;   /* alignment        */
extern bool opt_crowd;    /* separation       */
extern bool opt_avoid;    /* obstacle avoidance */
extern bool opt_noise;    /* random noise     */
extern bool opt_cohese;   /* cohesion         */

/* ------------------------------------------------------------------ */
/*  MPI custom datatype handle                                          */
/* ------------------------------------------------------------------ */
extern MPI_Datatype MPI_BOID_DATA;

/* ------------------------------------------------------------------ */
/*  Core data structures                                                */
/* ------------------------------------------------------------------ */

/* Plain 2-D float vector (replaces Processing PVector) */
typedef struct { float x, y; } Vec2;

/*
 * Lightweight struct used for MPI transfers.
 * Only the fields that neighbouring ranks need are sent.
 */
typedef struct {
    float x, y;     /* position */
    float vx, vy;   /* velocity */
    float shade;    /* hue value [0,255) */
} BoidData;

/*
 * Full local boid – owns extra state that is NOT sent over the wire
 * (think timer).  Each rank stores an array of these for its slice.
 */
typedef struct {
    Vec2  pos;
    Vec2  move;
    float shade;
    int   thinkTimer;
} Boid;

/* Static obstacle – replicated on every rank (small data, broadcast once) */
typedef struct {
    float x, y;
} AvoidData;

/* ------------------------------------------------------------------ */
/*  Inline Vec2 mathematics  (replaces PVector methods)                */
/* ------------------------------------------------------------------ */

static inline Vec2  vec2_add(Vec2 a, Vec2 b)
    { return (Vec2){a.x + b.x, a.y + b.y}; }

static inline Vec2  vec2_sub(Vec2 a, Vec2 b)
    { return (Vec2){a.x - b.x, a.y - b.y}; }

static inline Vec2  vec2_scale(Vec2 v, float s)
    { return (Vec2){v.x * s, v.y * s}; }

static inline float vec2_mag(Vec2 v)
    { return sqrtf(v.x * v.x + v.y * v.y); }

static inline float vec2_dist(Vec2 a, Vec2 b)
    { Vec2 d = vec2_sub(a, b); return vec2_mag(d); }

static inline Vec2 vec2_normalize(Vec2 v)
{
    float m = vec2_mag(v);
    if (m < 1e-6f) return (Vec2){0.0f, 0.0f};
    return vec2_scale(v, 1.0f / m);
}

/* Clamp magnitude to mx – replaces PVector.limit() */
static inline Vec2 vec2_limit(Vec2 v, float mx)
{
    float m = vec2_mag(v);
    if (m > mx) return vec2_scale(vec2_normalize(v), mx);
    return v;
}

/* Set magnitude to m – replaces PVector.setMag() */
static inline Vec2 vec2_set_mag(Vec2 v, float m)
    { return vec2_scale(vec2_normalize(v), m); }

/* Angle of vector – replaces PVector.heading() */
static inline float vec2_heading(Vec2 v)
    { return atan2f(v.y, v.x); }

/* ------------------------------------------------------------------ */
/*  Utility                                                             */
/* ------------------------------------------------------------------ */

/* Uniform random float in [lo, hi) */
static inline float randf(float lo, float hi)
    { return lo + (hi - lo) * ((float)rand() / ((float)RAND_MAX + 1.0f)); }

/* ------------------------------------------------------------------ */
/*  Function declarations                                               */
/* ------------------------------------------------------------------ */

/* --- Avoid.c --- */
void avoid_data_init(AvoidData *a, float xx, float yy);
void avoid_print(const AvoidData *a);

/* --- Boid.c --- */
void boid_init(Boid *b, float xx, float yy);
void boid_go  (Boid *b,
               const BoidData *all_boids, int total_boids,
               const AvoidData *avoids,   int num_avoids);
void boid_to_data  (const Boid *b, BoidData *d);
void boid_from_data(      Boid *b, const BoidData *d);
void boid_print(int rank, int idx, const Boid *b);

/* --- boids_main.c --- */
void recalculate_constants(void);
void setup_walls (AvoidData *avoids, int *num_avoids);
void setup_circle(AvoidData *avoids, int *num_avoids);
void create_mpi_boid_type(void);

#endif /* BOIDS_H */
