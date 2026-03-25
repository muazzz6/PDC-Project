/*
 * boids_main.c  –  converted from boids.pde
 *                  WITH SDL2 real-time graphical window
 *
 * =====================================================================
 *  PDC Parallelism Design  (MPI + OpenMP hybrid)
 * =====================================================================
 *
 *  MPI layer  –  distributed-memory
 *  ---------------------------------
 *  N boids split across P ranks (rank r owns slice [displs[r]..]).
 *  Each frame:
 *    Phase 1 – Pack  : local Boid → BoidData flat array
 *    Phase 2 – Share : MPI_Allgatherv → every rank has all boid states
 *    Phase 3 – Update: OpenMP parallel-for updates local boids
 *    Phase 4 – Render: RANK 0 ONLY draws the SDL2 window
 *    Phase 5 – Sync  : MPI_Bcast quit flag from rank 0 to all others
 *
 *  OpenMP layer  –  shared-memory within each rank
 *  ------------------------------------------------
 *  #pragma omp parallel for distributes local_count boids over threads.
 *
 *  SDL2 rendering  (rank 0 only)
 *  ------------------------------
 *   • Semi-transparent black rect each frame  → motion-blur trail effect
 *   • Boids    → filled triangles (SDL_RenderGeometry), colour from shade
 *   • Avoids   → filled cyan circles
 *   • Keys: Q / Esc = quit | W = place obstacle | 1-5 = toggle behaviours
 *            '-' / '=' = decrease/increase scale
 *
 *  Compile:
 *    mpicc -O2 -fopenmp -std=c11 \
 *          -I"C:/msys64/mingw64/include/SDL2" \
 *          -o boids_sim boids_main.c Boid.c Avoid.c \
 *          -lmingw32 -lSDL2main -lSDL2 -lm
 *
 *  Run:
 *    mpiexec -n 4 ./boids_sim 200
 * =====================================================================
 */

#define SDL_MAIN_HANDLED          /* prevent SDL from hijacking main()  */
#include <SDL2/SDL.h>

#include "boids.h"
#include <string.h>

/* ------------------------------------------------------------------ */
/*  Global variable definitions  (declared extern in boids.h)          */
/* ------------------------------------------------------------------ */
float g_scale         = 0.91f;
float g_maxSpeed      = 0.0f;
float g_friendRadius  = 0.0f;
float g_crowdRadius   = 0.0f;
float g_avoidRadius   = 0.0f;
float g_coheseRadius  = 0.0f;

bool  opt_friend      = true;
bool  opt_crowd       = true;
bool  opt_avoid       = true;
bool  opt_noise       = true;
bool  opt_cohese      = true;

MPI_Datatype MPI_BOID_DATA;

/* ================================================================== */
/*  Simulation constants                                                */
/* ================================================================== */
void recalculate_constants(void)
{
    g_maxSpeed     = 2.1f  * g_scale;
    g_friendRadius = 60.0f * g_scale;
    g_crowdRadius  = g_friendRadius / 1.3f;
    g_avoidRadius  = 90.0f * g_scale;
    g_coheseRadius = g_friendRadius;
}

void setup_walls(AvoidData *avoids, int *num_avoids)
{
    *num_avoids = 0;
    for (int x = 0; x < WIDTH; x += 20) {
        avoid_data_init(&avoids[(*num_avoids)++], (float)x, 10.0f);
        avoid_data_init(&avoids[(*num_avoids)++], (float)x, (float)(HEIGHT - 10));
    }
}

void setup_circle(AvoidData *avoids, int *num_avoids)
{
    *num_avoids = 0;
    for (int i = 0; i < 50; i++) {
        float dir = ((float)i / 50.0f) * 2.0f * (float)M_PI;
        avoid_data_init(&avoids[(*num_avoids)++],
            (float)WIDTH  * 0.5f + cosf(dir) * (float)HEIGHT * 0.4f,
            (float)HEIGHT * 0.5f + sinf(dir) * (float)HEIGHT * 0.4f);
    }
}

/* ================================================================== */
/*  MPI derived datatype                                                */
/* ================================================================== */
void create_mpi_boid_type(void)
{
    const int    nfields         = 5;
    int          blocklengths[5] = {1, 1, 1, 1, 1};
    MPI_Datatype types[5]        = {MPI_FLOAT, MPI_FLOAT,
                                    MPI_FLOAT, MPI_FLOAT,
                                    MPI_FLOAT};
    MPI_Aint     offsets[5];
    BoidData     probe = {0};
    MPI_Aint     base;

    MPI_Get_address(&probe,       &base);
    MPI_Get_address(&probe.x,     &offsets[0]);
    MPI_Get_address(&probe.y,     &offsets[1]);
    MPI_Get_address(&probe.vx,    &offsets[2]);
    MPI_Get_address(&probe.vy,    &offsets[3]);
    MPI_Get_address(&probe.shade, &offsets[4]);

    for (int i = 0; i < nfields; i++)
        offsets[i] -= base;

    MPI_Type_create_struct(nfields, blocklengths, offsets, types,
                           &MPI_BOID_DATA);
    MPI_Type_commit(&MPI_BOID_DATA);
}

static void build_scatter_map(int total, int size,
                               int *counts, int *displs)
{
    int base  = total / size;
    int extra = total % size;
    int off   = 0;
    for (int r = 0; r < size; r++) {
        counts[r] = (r == 0) ? base + extra : base;
        displs[r] = off;
        off       += counts[r];
    }
}

/* ================================================================== */
/*  SDL2 rendering helpers  (rank 0 only)                              */
/* ================================================================== */

/*
 * hsv_to_sdl_color
 * Converts Processing HSB(h/255 * 360, s, b) to SDL_Color.
 * Matches original:  fill(shade, 90, 200)  with colorMode(HSB)
 *   shade  → hue   [0..255)  → [0..360) degrees
 *   90     → sat   [0..255)  → 0.353
 *   200    → val   [0..255)  → 0.784
 */
static SDL_Color hsv_to_sdl_color(float h_0_255, float s_0_255, float v_0_255)
{
    float H = (h_0_255 / 255.0f) * 360.0f;
    float S = s_0_255  / 255.0f;
    float V = v_0_255  / 255.0f;

    float C  = V * S;
    float X  = C * (1.0f - fabsf(fmodf(H / 60.0f, 2.0f) - 1.0f));
    float m  = V - C;
    float r1, g1, b1;

    if      (H < 60 ) { r1=C; g1=X; b1=0; }
    else if (H < 120) { r1=X; g1=C; b1=0; }
    else if (H < 180) { r1=0; g1=C; b1=X; }
    else if (H < 240) { r1=0; g1=X; b1=C; }
    else if (H < 300) { r1=X; g1=0; b1=C; }
    else              { r1=C; g1=0; b1=X; }

    SDL_Color col;
    col.r = (Uint8)((r1 + m) * 255.0f);
    col.g = (Uint8)((g1 + m) * 255.0f);
    col.b = (Uint8)((b1 + m) * 255.0f);
    col.a = 255;
    return col;
}

/*
 * draw_boid_triangle
 * Renders a single boid as a filled triangle pointing in its direction.
 * Matches Processing:
 *   vertex(15*globalScale, 0)
 *   vertex(-7*globalScale,  7*globalScale)
 *   vertex(-7*globalScale, -7*globalScale)
 */
static void draw_boid_triangle(SDL_Renderer *renderer, const BoidData *b)
{
    float angle  = atan2f(b->vy, b->vx);
    float cos_a  = cosf(angle);
    float sin_a  = sinf(angle);
    float gs     = g_scale;

    /* local-space triangle vertices */
    float lx[3] = { 15.0f * gs, -7.0f * gs, -7.0f * gs };
    float ly[3] = {  0.0f,       7.0f * gs, -7.0f * gs };

    SDL_Color col = hsv_to_sdl_color(b->shade, 90.0f, 200.0f);

    SDL_Vertex verts[3];
    for (int i = 0; i < 3; i++) {
        /* rotate then translate */
        verts[i].position.x  = lx[i] * cos_a - ly[i] * sin_a + b->x;
        verts[i].position.y  = lx[i] * sin_a + ly[i] * cos_a + b->y;
        verts[i].color       = col;
        verts[i].tex_coord.x = 0.0f;
        verts[i].tex_coord.y = 0.0f;
    }
    SDL_RenderGeometry(renderer, NULL, verts, 3, NULL, 0);
}

/*
 * draw_filled_circle
 * SDL2 has no native filled-circle primitive; we scanline-fill it.
 * Matches Processing: ellipse(pos.x, pos.y, 15, 15)  radius = 7
 */
static void draw_filled_circle(SDL_Renderer *renderer,
                                int cx, int cy, int radius)
{
    for (int dy = -radius; dy <= radius; dy++) {
        int dx = (int)sqrtf((float)(radius * radius - dy * dy));
        SDL_RenderDrawLine(renderer, cx - dx, cy + dy,
                                     cx + dx, cy + dy);
    }
}

/*
 * render_frame
 * Full frame render for rank 0:
 *   1. Fade background (semi-transparent black rect → motion trail)
 *   2. Draw all avoids (cyan circles)
 *   3. Draw all boids (coloured triangles)
 *   4. Present
 */
static void render_frame(SDL_Renderer  *renderer,
                         const BoidData *boids,    int num_boids,
                         const AvoidData *avoids,  int num_avoids,
                         int step, int total_boids, int mpi_size)
{
    /* --- 1. Fade background with alpha = ~39 (≈100/255 from original) --- */
    SDL_SetRenderDrawBlendMode(renderer, SDL_BLENDMODE_BLEND);
    SDL_SetRenderDrawColor(renderer, 0, 0, 0, 39);
    SDL_RenderFillRect(renderer, NULL);

    /* --- 2. Obstacles: bright cyan when avoidance ON, dim grey when OFF --- */
    if (opt_avoid) {
        SDL_Color avoid_col = hsv_to_sdl_color(0.0f, 255.0f, 200.0f);
        SDL_SetRenderDrawColor(renderer,
                               avoid_col.r, avoid_col.g, avoid_col.b, 255);
    } else {
        /* visually signal that avoidance is disabled */
        SDL_SetRenderDrawColor(renderer, 60, 60, 60, 120);
    }
    for (int i = 0; i < num_avoids; i++)
        draw_filled_circle(renderer,
                           (int)avoids[i].x, (int)avoids[i].y, 7);

    /* --- 3. Boids: filled triangles --- */
    for (int i = 0; i < num_boids; i++)
        draw_boid_triangle(renderer, &boids[i]);

    /* --- 4. HUD text (SDL2 has no built-in text; use title bar) --- */
    /* (Updating window title is cheap and shows live stats) */
    (void)step; (void)total_boids; (void)mpi_size;   /* used via title */

    SDL_RenderPresent(renderer);
}

/* ================================================================== */
/*  main                                                                */
/* ================================================================== */
int main(int argc, char **argv)
{
    SDL_SetMainReady();   /* because SDL_MAIN_HANDLED is defined */

    /* ---- MPI bootstrap ---- */
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    srand((unsigned)time(NULL) ^ ((unsigned)rank * 2654435761u));

    recalculate_constants();
    create_mpi_boid_type();

    /* ---- Parse optional boid count ---- */
    int total_boids = 150;
    if (argc > 1) {
        total_boids = atoi(argv[1]);
        if (total_boids < size)     total_boids = size;
        if (total_boids > MAX_BOIDS) total_boids = MAX_BOIDS;
    }

    int *counts = (int *)malloc(size * sizeof(int));
    int *displs = (int *)malloc(size * sizeof(int));
    build_scatter_map(total_boids, size, counts, displs);
    int local_count = counts[rank];

    BoidData *global_buf  = (BoidData *)malloc(total_boids * sizeof(BoidData));
    BoidData *local_data  = (BoidData *)malloc(local_count  * sizeof(BoidData));
    Boid     *local_boids = (Boid *)    malloc(local_count  * sizeof(Boid));

    if (!global_buf || !local_data || !local_boids) {
        fprintf(stderr, "rank %d: malloc failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* ---- Obstacle setup (rank 0 creates, bcast to all) ---- */
    AvoidData avoids[MAX_AVOIDS];
    int       num_avoids = 0;
    if (rank == 0) setup_circle(avoids, &num_avoids);
    MPI_Bcast(&num_avoids, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(avoids, num_avoids * (int)sizeof(AvoidData),
              MPI_BYTE, 0, MPI_COMM_WORLD);

    /* ---- Boid initialisation on rank 0, scatter ---- */
    BoidData *send_buf = NULL;
    if (rank == 0) {
        send_buf = (BoidData *)malloc(total_boids * sizeof(BoidData));
        int idx = 0;
        for (int x = 100; x < WIDTH - 100 && idx < total_boids; x += 60)
            for (int y = 100; y < HEIGHT - 100 && idx < total_boids; y += 60) {
                Boid tmp;
                boid_init(&tmp, (float)x + randf(0,3), (float)y + randf(0,3));
                boid_to_data(&tmp, &send_buf[idx++]);
            }
        while (idx < total_boids) {
            Boid tmp;
            boid_init(&tmp, randf(50, WIDTH-50), randf(50, HEIGHT-50));
            boid_to_data(&tmp, &send_buf[idx++]);
        }
    }

    MPI_Scatterv(send_buf,   counts, displs, MPI_BOID_DATA,
                 local_data, local_count,    MPI_BOID_DATA,
                 0, MPI_COMM_WORLD);

    for (int i = 0; i < local_count; i++) {
        boid_init(&local_boids[i], local_data[i].x, local_data[i].y);
        boid_from_data(&local_boids[i], &local_data[i]);
    }
    if (rank == 0 && send_buf) { free(send_buf); send_buf = NULL; }

    /* ================================================================
     * SDL2 setup  –  rank 0 only
     * ================================================================ */
    SDL_Window   *window   = NULL;
    SDL_Renderer *renderer = NULL;
    char win_title[128];

    if (rank == 0) {
        if (SDL_Init(SDL_INIT_VIDEO) != 0) {
            fprintf(stderr, "SDL_Init error: %s\n", SDL_GetError());
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        snprintf(win_title, sizeof(win_title),
                 "Boids PDC  |  %d boids  |  %d MPI ranks  |  %d OMP threads",
                 total_boids, size, omp_get_max_threads());
        window = SDL_CreateWindow(win_title,
                                  SDL_WINDOWPOS_CENTERED,
                                  SDL_WINDOWPOS_CENTERED,
                                  WIDTH, HEIGHT, 0);
        if (!window) {
            fprintf(stderr, "SDL_CreateWindow error: %s\n", SDL_GetError());
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        renderer = SDL_CreateRenderer(window, -1,
                                      SDL_RENDERER_ACCELERATED |
                                      SDL_RENDERER_PRESENTVSYNC);
        if (!renderer) {
            /* fall back to software renderer */
            renderer = SDL_CreateRenderer(window, -1,
                                          SDL_RENDERER_SOFTWARE);
        }
        /* Clear to black */
        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 255);
        SDL_RenderClear(renderer);
        SDL_RenderPresent(renderer);

        printf("=== Boids Flocking Simulation  [PDC: MPI + OpenMP + SDL2] ===\n");
        printf("  World       : %d x %d\n", WIDTH, HEIGHT);
        printf("  Boids       : %d  across %d MPI rank%s\n",
               total_boids, size, size > 1 ? "s" : "");
        printf("  OMP threads : %d per rank\n", omp_get_max_threads());
        printf("  Obstacles   : %d  (circle layout — press [3] to toggle avoidance)\n", num_avoids);
        printf("  Controls    : ESC/Q=quit  ,=walls  .=circle\n");
        printf("                1=align 2=separate 3=avoid 4=cohese 5=noise\n");
        printf("                -/= decrease/increase scale\n\n");
        fflush(stdout);
    }

    /* ================================================================
     * Main simulation + render loop
     * ================================================================ */
    int   running = 1;
    int   step    = 0;
    double t_start = MPI_Wtime();

    while (running) {

        /* ---- Phase 1: Pack ---- */
        for (int i = 0; i < local_count; i++)
            boid_to_data(&local_boids[i], &local_data[i]);

        /* ---- Phase 2: MPI_Allgatherv ---- */
        MPI_Allgatherv(local_data,  local_count,  MPI_BOID_DATA,
                       global_buf,  counts, displs, MPI_BOID_DATA,
                       MPI_COMM_WORLD);

        /* ---- Phase 3: OpenMP update ---- */
        #pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < local_count; i++)
            boid_go(&local_boids[i],
                    global_buf, total_boids,
                    avoids,     num_avoids);

        /* ---- Phase 4: Render (rank 0 only) ---- */
        if (rank == 0) {
            render_frame(renderer,
                         global_buf,  total_boids,
                         avoids,      num_avoids,
                         step, total_boids, size);

            /* Update title bar every 60 frames with live FPS */
            if (step % 60 == 0) {
                double elapsed = MPI_Wtime() - t_start;
                double fps = (elapsed > 0) ? (double)step / elapsed : 0.0;
                snprintf(win_title, sizeof(win_title),
                         "Boids PDC  |  %d boids  |  %d ranks x %d thr  "
                         "|  step %d  |  %.1f fps",
                         total_boids, size, omp_get_max_threads(),
                         step, fps);
                SDL_SetWindowTitle(window, win_title);
            }

            /* ---- Handle SDL events ---- */
            SDL_Event e;
            while (SDL_PollEvent(&e)) {
                if (e.type == SDL_QUIT) {
                    running = 0;
                } else if (e.type == SDL_KEYDOWN) {
                    switch (e.key.keysym.sym) {
                    case SDLK_ESCAPE:
                    case SDLK_q:
                        running = 0;
                        break;
                    case SDLK_1:
                        opt_friend = !opt_friend;
                        printf("Alignment    : %s\n", opt_friend ? "ON" : "OFF");
                        break;
                    case SDLK_2:
                        opt_crowd = !opt_crowd;
                        printf("Separation   : %s\n", opt_crowd  ? "ON" : "OFF");
                        break;
                    case SDLK_3:
                        opt_avoid = !opt_avoid;
                        printf("Obstacle avoid: %s\n", opt_avoid ? "ON" : "OFF");
                        break;
                    case SDLK_4:
                        opt_cohese = !opt_cohese;
                        printf("Cohesion     : %s\n", opt_cohese ? "ON" : "OFF");
                        break;
                    case SDLK_5:
                        opt_noise = !opt_noise;
                        printf("Noise        : %s\n", opt_noise  ? "ON" : "OFF");
                        break;
                    case SDLK_MINUS:
                        g_scale *= 0.8f;
                        recalculate_constants();
                        printf("Scale decreased: %.3f\n", g_scale);
                        break;
                    case SDLK_EQUALS:
                        g_scale /= 0.8f;
                        recalculate_constants();
                        printf("Scale increased: %.3f\n", g_scale);
                        break;
                    case SDLK_COMMA:
                        setup_walls(avoids, &num_avoids);
                        printf("Layout: walls\n");
                        break;
                    case SDLK_PERIOD:
                        setup_circle(avoids, &num_avoids);
                        printf("Layout: circle\n");
                        break;
                    }
                    fflush(stdout);
                }
            }
        }

        /* ---- Phase 5: broadcast quit/toggle flags to all ranks ---- */
        int flags[7] = { running,
                         (int)opt_friend, (int)opt_crowd,
                         (int)opt_avoid,  (int)opt_noise,
                         (int)opt_cohese, num_avoids };
        MPI_Bcast(flags, 7, MPI_INT, 0, MPI_COMM_WORLD);
        running    = flags[0];
        opt_friend = (bool)flags[1];
        opt_crowd  = (bool)flags[2];
        opt_avoid  = (bool)flags[3];
        opt_noise  = (bool)flags[4];
        opt_cohese = (bool)flags[5];
        num_avoids = flags[6];

        /* Broadcast updated avoids + scale to non-zero ranks after changes */
        MPI_Bcast(avoids, num_avoids * (int)sizeof(AvoidData),
                  MPI_BYTE, 0, MPI_COMM_WORLD);
        MPI_Bcast(&g_scale, 1, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&g_maxSpeed,     1, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&g_friendRadius, 1, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&g_crowdRadius,  1, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&g_avoidRadius,  1, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&g_coheseRadius, 1, MPI_FLOAT, 0, MPI_COMM_WORLD);

        step++;
    }

    /* ================================================================
     * Shutdown
     * ================================================================ */
    double t_total = MPI_Wtime() - t_start;
    if (rank == 0) {
        printf("\nSimulation ended after %d steps.\n", step);
        printf("Wall time : %.3f s  |  avg %.1f fps\n",
               t_total, step > 0 ? (double)step / t_total : 0.0);
        SDL_DestroyRenderer(renderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
    }

    free(global_buf);
    free(local_data);
    free(local_boids);
    free(counts);
    free(displs);

    MPI_Type_free(&MPI_BOID_DATA);
    MPI_Finalize();
    return 0;
}
