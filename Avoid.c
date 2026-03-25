/*
 * Avoid.c  –  converted from Avoid.pde
 *
 * Represents a static obstacle that boids steer away from.
 * In the original Processing sketch each Avoid had a draw() method;
 * here we replace it with avoid_print() for headless terminal output.
 *
 * No MPI-specific code is needed in this file because obstacle data is
 * small and is broadcast once from rank 0 to all ranks at start-up
 * (see boids_main.c: setup_walls / setup_circle followed by MPI_Bcast).
 */

#include "boids.h"

/* ------------------------------------------------------------------ */
/*  avoid_data_init                                                     */
/*  Corresponds to: Avoid(float xx, float yy) constructor              */
/* ------------------------------------------------------------------ */
void avoid_data_init(AvoidData *a, float xx, float yy)
{
    a->x = xx;
    a->y = yy;
}

/* ------------------------------------------------------------------ */
/*  avoid_print                                                         */
/*  Replaces: void draw()  – prints obstacle position to stdout        */
/* ------------------------------------------------------------------ */
void avoid_print(const AvoidData *a)
{
    printf("  Obstacle @ (%.1f, %.1f)\n", a->x, a->y);
}
