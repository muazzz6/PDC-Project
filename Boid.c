/*
 * Boid.c  –  converted from Boid.pde
 *
 * Contains all flocking-behaviour logic for a single boid.
 *
 * Key design difference from the original Processing code
 * -------------------------------------------------------
 * In the .pde version every Boid kept its own ArrayList<Boid> friends and
 * called getFriends() (O(N) linear scan with sqrt) every THINK_PERIOD ticks.
 *
 * In the parallel MPI version the complete set of boid states is available
 * on every rank as a flat BoidData array (assembled via MPI_Allgatherv in
 * boids_main.c).  boid_go() therefore iterates directly over that array
 * instead of maintaining a separate friends list.  This eliminates the
 * dynamic memory allocation and keeps each boid fully self-contained.
 *
 * Thread safety
 * -------------
 * boid_go() reads shared read-only data (all_boids, avoids) and writes only
 * its own Boid struct, so the outer #pragma omp parallel for in boids_main.c
 * requires no locks.  rand() calls are replaced by randf() which uses the
 * C standard rand() – if thread-safety is critical, swap for rand_r() with
 * a per-thread seed passed in through a wrapper.
 */

#include "boids.h"

/* ================================================================== */
/*  Constructor                                                         */
/*  Corresponds to:  Boid(float xx, float yy)                          */
/* ================================================================== */
void boid_init(Boid *b, float xx, float yy)
{
    b->pos.x      = xx;
    b->pos.y      = yy;
    b->move.x     = 0.0f;
    b->move.y     = 0.0f;
    b->shade      = randf(0.0f, 255.0f);
    b->thinkTimer = rand() % THINK_PERIOD;
}

/* ================================================================== */
/*  Private helpers  (static = file-scope only)                        */
/* ================================================================== */

/*
 * get_average_color
 * Corresponds to: float getAverageColor()
 *
 * Returns the mean hue difference between this boid and its neighbours.
 * Wraps the [0,255) hue ring so the shortest arc is always used.
 */
static float get_average_color(const Boid *b,
                                const BoidData *all, int total)
{
    float sum  = 0.0f;
    int   count = 0;

    for (int i = 0; i < total; i++) {
        /* Cheap bounding-box pre-filter before computing real distance */
        if (fabsf(all[i].x - b->pos.x) >= g_friendRadius) continue;
        if (fabsf(all[i].y - b->pos.y) >= g_friendRadius) continue;

        float diff = all[i].shade - b->shade;
        if      (diff < -128.0f) diff += 255.0f;   /* wrap short arc */
        else if (diff >  128.0f) diff -= 255.0f;
        sum += diff;
        count++;
    }
    return (count > 0) ? sum / (float)count : 0.0f;
}

/*
 * get_average_dir
 * Corresponds to: PVector getAverageDir()
 *
 * Alignment: steer toward the average heading of nearby boids.
 * Each contribution is normalised and weighted by 1/distance so that
 * closer boids have more influence.
 */
static Vec2 get_average_dir(const Boid *b,
                             const BoidData *all, int total)
{
    Vec2 sum   = {0.0f, 0.0f};
    int  count = 0;

    for (int i = 0; i < total; i++) {
        if (fabsf(all[i].x - b->pos.x) >= g_friendRadius) continue;
        if (fabsf(all[i].y - b->pos.y) >= g_friendRadius) continue;

        Vec2  op = {all[i].x, all[i].y};
        float d  = vec2_dist(b->pos, op);

        if (d > 0.0f && d < g_friendRadius) {
            Vec2 mv = {all[i].vx, all[i].vy};
            Vec2 n  = vec2_normalize(mv);
            n       = vec2_scale(n, 1.0f / d);   /* weight by 1/dist */
            sum     = vec2_add(sum, n);
            count++;
        }
    }
    (void)count;   /* original code did not divide by count – preserved */
    return sum;
}

/*
 * get_avoid_dir
 * Corresponds to: PVector getAvoidDir()
 *
 * Separation: steer away from boids that are too close (crowdRadius).
 */
static Vec2 get_avoid_dir(const Boid *b,
                           const BoidData *all, int total)
{
    Vec2 steer = {0.0f, 0.0f};

    for (int i = 0; i < total; i++) {
        if (fabsf(all[i].x - b->pos.x) >= g_crowdRadius) continue;
        if (fabsf(all[i].y - b->pos.y) >= g_crowdRadius) continue;

        Vec2  op = {all[i].x, all[i].y};
        float d  = vec2_dist(b->pos, op);

        if (d > 0.0f && d < g_crowdRadius) {
            Vec2 diff = vec2_sub(b->pos, op);
            diff      = vec2_normalize(diff);
            diff      = vec2_scale(diff, 1.0f / d);  /* weight by 1/dist */
            steer     = vec2_add(steer, diff);
        }
    }
    return steer;
}

/*
 * get_avoid_avoids
 * Corresponds to: PVector getAvoidAvoids()
 *
 * Obstacle avoidance: steer away from AvoidData points (walls, circles …).
 * Multiplied by ×3 in boid_go, matching the original flock() weights.
 */
static Vec2 get_avoid_avoids(const Boid *b,
                              const AvoidData *avoids, int num_avoids)
{
    Vec2 steer = {0.0f, 0.0f};

    for (int i = 0; i < num_avoids; i++) {
        Vec2  op = {avoids[i].x, avoids[i].y};
        float d  = vec2_dist(b->pos, op);

        if (d > 0.0f && d < g_avoidRadius) {
            Vec2 diff = vec2_sub(b->pos, op);
            diff      = vec2_normalize(diff);
            diff      = vec2_scale(diff, 1.0f / d);
            steer     = vec2_add(steer, diff);
        }
    }
    return steer;
}

/*
 * get_cohesion
 * Corresponds to: PVector getCohesion()
 *
 * Cohesion: steer toward the centre of mass of nearby boids.
 */
static Vec2 get_cohesion(const Boid *b,
                          const BoidData *all, int total)
{
    Vec2 sum   = {0.0f, 0.0f};
    int  count = 0;

    for (int i = 0; i < total; i++) {
        if (fabsf(all[i].x - b->pos.x) >= g_coheseRadius) continue;
        if (fabsf(all[i].y - b->pos.y) >= g_coheseRadius) continue;

        Vec2  op = {all[i].x, all[i].y};
        float d  = vec2_dist(b->pos, op);

        if (d > 0.0f && d < g_coheseRadius) {
            sum = vec2_add(sum, op);
            count++;
        }
    }

    if (count > 0) {
        sum = vec2_scale(sum, 1.0f / (float)count);      /* centroid */
        Vec2 desired = vec2_sub(sum, b->pos);
        return vec2_set_mag(desired, 0.05f);              /* gentle pull */
    }
    return (Vec2){0.0f, 0.0f};
}

/* ================================================================== */
/*  Public interface                                                    */
/* ================================================================== */

/*
 * boid_go
 * Corresponds to:  void go()  +  void flock()  +  void increment()
 *                             +  void wrap()
 *
 * Performs one simulation tick for boid *b.
 *
 * Parameters:
 *   b           – the boid to update (local to this rank)
 *   all_boids   – global array of ALL boid states (from MPI_Allgatherv)
 *   total_boids – total number of elements in all_boids
 *   avoids      – array of obstacle positions (replicated on every rank)
 *   num_avoids  – number of obstacles
 *
 * This function is called inside an OpenMP parallel-for loop in
 * boids_main.c; it must not write to shared data.
 */
void boid_go(Boid *b,
             const BoidData *all_boids, int total_boids,
             const AvoidData *avoids,   int num_avoids)
{
    /* --- increment() : advance think timer, wrap position --- */
    b->thinkTimer = (b->thinkTimer + 1) % THINK_PERIOD;

    /* wrap() : toroidal world boundary */
    b->pos.x = fmodf(b->pos.x + (float)WIDTH,  (float)WIDTH );
    b->pos.y = fmodf(b->pos.y + (float)HEIGHT, (float)HEIGHT);

    /* --- flock() : compute the five steering forces --- */

    /* 1. Alignment  (×1) */
    Vec2 allign        = get_average_dir  (b, all_boids, total_boids);
    allign             = vec2_scale(allign,        opt_friend ? 1.0f : 0.0f);

    /* 2. Separation (×1) */
    Vec2 avoid_dir     = get_avoid_dir    (b, all_boids, total_boids);
    avoid_dir          = vec2_scale(avoid_dir,     opt_crowd  ? 1.0f : 0.0f);

    /* 3. Obstacle avoidance (×3 – matches original) */
    Vec2 avoid_objects = get_avoid_avoids (b, avoids, num_avoids);
    avoid_objects      = vec2_scale(avoid_objects, opt_avoid  ? 3.0f : 0.0f);

    /* 4. Random noise (×0.1) */
    Vec2 noise = { randf(-1.0f, 1.0f), randf(-1.0f, 1.0f) };
    noise              = vec2_scale(noise,         opt_noise  ? 0.1f : 0.0f);

    /* 5. Cohesion (×1) */
    Vec2 cohese        = get_cohesion     (b, all_boids, total_boids);
    cohese             = vec2_scale(cohese,        opt_cohese ? 1.0f : 0.0f);

    /* Accumulate forces and clamp speed */
    b->move = vec2_add(b->move, allign);
    b->move = vec2_add(b->move, avoid_dir);
    b->move = vec2_add(b->move, avoid_objects);
    b->move = vec2_add(b->move, noise);
    b->move = vec2_add(b->move, cohese);
    b->move = vec2_limit(b->move, g_maxSpeed);

    /* Colour drift – shade wraps on [0,255) */
    float col_avg = get_average_color(b, all_boids, total_boids);
    b->shade += col_avg * 0.03f;
    b->shade += randf(-1.0f, 1.0f);
    b->shade  = fmodf(b->shade + 255.0f, 255.0f);

    /* Integrate position */
    b->pos = vec2_add(b->pos, b->move);
}

/*
 * boid_to_data / boid_from_data
 * Pack/unpack a Boid into the flat BoidData struct used for MPI transfers.
 */
void boid_to_data(const Boid *b, BoidData *d)
{
    d->x     = b->pos.x;
    d->y     = b->pos.y;
    d->vx    = b->move.x;
    d->vy    = b->move.y;
    d->shade = b->shade;
}

void boid_from_data(Boid *b, const BoidData *d)
{
    b->pos.x  = d->x;
    b->pos.y  = d->y;
    b->move.x = d->vx;
    b->move.y = d->vy;
    b->shade  = d->shade;
}

/* Debug helper – replaces void draw() */
void boid_print(int rank, int idx, const Boid *b)
{
    printf("[rank %d | boid %4d] pos=(%.1f, %.1f)  "
           "vel=(%.3f, %.3f)  shade=%.0f\n",
           rank, idx,
           b->pos.x, b->pos.y,
           b->move.x, b->move.y,
           b->shade);
}
