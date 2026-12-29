/* UCI host for the 280-character engine.
 *
 * The engine is #included byte for byte; nothing here searches, evaluates or
 * filters moves. The host only
 *   - turns a FEN / move list into the engine's board encoding,
 *   - calls s() at depth 1, 2, 3... until the clock runs out,
 *   - prints the move from the last depth that finished.
 * If the engine picks an illegal move, the illegal move is what gets printed.
 *
 *   gcc -std=gnu89 -w -O3 host.c -o engine            (add -pthread off Windows)
 *   ./engine                                          UCI on stdin/stdout
 *   ./engine "<fen>" <milliseconds>                   one move, then exit
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef ENGINE
#define ENGINE "engine.c"
#endif
#include ENGINE
static int cells[999]; /* the engine only declares the pointer b */
#define BEST(d) b[~(d)] /* s() leaves the best move of each depth here */

#ifdef _WIN32
#include <windows.h>
#else
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#endif

#define EDGE (-2147483647 - 1) /* blocks both colours: negating it is a no-op */
#define BASE 4      /* s() counts this many capture-only plies inside its depth argument */
#define MAXDEPTH 9  /* mate scores are (depth + 1) kings and must fit an int */

/* T/(x*x^7) is odd exactly when the piece may step by x on a 10-wide board,
 * T%9 is odd exactly when it slides, T%3 is 0 only for pawns, and T itself is
 * the material value. A pawn that may advance two squares right now has its own
 * code (PAWN2), the way FEN has flags for castling.
 * tests/test_engine.py checks all of these properties. */
#define PAWN2 10315512
static int code(int ch) {
    switch (ch | 32) {
    case 'p': return 9259404;
    case 'n': return 30818353;
    case 'b': return 32903533;
    case 'r': return 46368007;
    case 'q': return 84850867;
    case 'k': return 119329987;
    }
    return 0;
}

/* a1 = 20, h1 = 27, a8 = 90. Columns 8-9 and rows 0,1,10,11 are EDGE. */
static int side;
static int sq(const char *t) { return (t[1] - '1' + 2) * 10 + t[0] - 'a'; }

static void setfen(const char *f) {
    int r = 9, c = 0, i;
    b = cells + 200;
    for (i = -1; i < 120; i++) b[i] = 0;
    for (i = -1; i < 120; i++) /* -1: a knight on a1 looks one cell below the board */
        if (i < 20 || i > 99 || i % 10 > 7) b[i] = EDGE;
    for (; *f && *f != ' '; f++) {
        if (*f == '/') r--, c = 0;
        else if (*f >= '1' && *f <= '8') c += *f - '0';
        else if (r > 1 && c < 8) b[r * 10 + c++] = code(*f) * (*f & 32 ? -1 : 1);
    }
    side = strstr(f, " b") == f ? -1 : 1;
}

static void play(const char *t) {
    int f = sq(t), g = sq(t + 2), p = b[f];
    if (abs(p) == code('p') && (g - f) % 10 && !b[g]) b[g - 10 * side] = 0;
    if (abs(p) == code('k') && abs(g - f) == 2) {
        int h = g > f ? f + 3 : f - 4;
        b[(f + g) / 2] = b[h];
        b[h] = 0;
    }
    b[f] = 0;
    b[g] = strchr("nbrq", t[4] ? t[4] : '-') ? code(t[4]) * side : p;
    side = -side;
}

/* ---- run s() until the deadline, without touching the engine ---- */
struct result { volatile int depth, move, score; };
static struct result *res;
static int maxdepth;

static void deepen(void) {
    int d;
    for (d = 1; d <= maxdepth; d++) {
                int v = s(side, d + BASE, -1800000000, 1800000000);
        res->move = BEST(d + BASE);
        res->score = v;
        res->depth = d;
        if (v > 250000000 || v < -250000000) break; /* forced mate either way */
    }
}

#ifdef _WIN32
static struct result store;
static DWORD WINAPI worker(LPVOID x) { deepen(); return 0; }
static void search(int ms) {
    static int saved[999];
    int n;
    HANDLE t;
    memcpy(saved, cells, sizeof saved);
    res = &store;
    memset(&store, 0, sizeof store);
    t = CreateThread(0, 64 << 20, worker, 0, STACK_SIZE_PARAM_IS_A_RESERVATION, 0);
    if (WaitForSingleObject(t, ms) == WAIT_TIMEOUT) {
        /* depth 1 always gets to finish, up to 10x the budget; after that: no move */
        for (n = 0; !store.depth && n < ms * 9 / 16 + 9; n++) Sleep(16);
        TerminateThread(t, 0);
        WaitForSingleObject(t, INFINITE);
    }
    CloseHandle(t);
    memcpy(cells, saved, sizeof saved);
}
#else
static void search(int ms) {
    struct timespec nap = {0, 1000000}, t0, t1;
    pid_t kid;
    if (!res) res = mmap(0, sizeof *res, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    memset((void *)res, 0, sizeof *res);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (!(kid = fork())) { deepen(); _exit(0); }
    for (;;) {
        if (waitpid(kid, 0, WNOHANG) == kid) return;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        /* depth 1 always gets to finish, up to 10x the budget; after that: no move */
        if ((t1.tv_sec - t0.tv_sec) * 1000. + (t1.tv_nsec - t0.tv_nsec) / 1e6 >= ms * (res->depth ? 1. : 10.)) break;
        nanosleep(&nap, 0);
    }
    kill(kid, SIGKILL);
    waitpid(kid, 0, 0);
}
#endif

/* give pawns that may move two squares now their own code, or take it away again */
static void mark(int on) {
    int i, k;
    for (i = 30; i < 88; i++)
        for (k = 1; k > -2; k -= 2)
            if (on ? b[i] == k * code('p') && i / 10 == (k > 0 ? 3 : 8) && !b[i + 10 * k] && !b[i + 20 * k] : b[i] == k * PAWN2)
                b[i] = k * (on ? PAWN2 : code('p'));
}

static void go(int ms, int depth) {
    int f, g;
    maxdepth = depth;
    mark(1);
    search(ms);
    mark(0);
    f = res->move >> 8;
    g = res->move & 255;
    printf("info depth %d score cp %d\n", res->depth, (int)(res->score / 92594.));
    if (!res->move) puts("bestmove 0000");
    else
        printf("bestmove %c%d%c%d%s\n", f % 10 + 'a', f / 10 - 1, g % 10 + 'a', g / 10 - 1,
               abs(b[f]) == code('p') && (g / 10 == 9 || g / 10 == 2) ? "q" : "");
    fflush(stdout);
}

static int num(const char *line, const char *key, int dflt) {
    const char *p = strstr(line, key);
    return p ? atoi(p + strlen(key)) : dflt;
}

int main(int argc, char **argv) {
    static char line[1 << 16];
    char *p;
    if (argc > 1) {
        setfen(argv[1]);
        go(argc > 2 ? atoi(argv[2]) : 1000, MAXDEPTH);
        return 0;
    }
    setfen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w");
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\r\n")] = 0;
        if (!strcmp(line, "uci")) puts("id name 280-character engine\nid author see README\nuciok");
        else if (!strcmp(line, "isready")) puts("readyok");
        else if (!strncmp(line, "position", 8)) {
            if ((p = strstr(line, "fen "))) setfen(p + 4);
            else setfen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w");
            if ((p = strstr(line, "moves ")))
                for (p = strtok(p + 6, " "); p; p = strtok(0, " ")) {
                    char t[6] = {0};
                    strncpy(t, p, 5);
                    play(t);
                }
        } else if (!strncmp(line, "go", 2)) {
            int depth = num(line, "depth ", 0), ms = num(line, "movetime ", 0);
            if (!ms && !depth) {
                int left = num(line, side > 0 ? "wtime " : "btime ", 30000);
                ms = left / 30 + num(line, side > 0 ? "winc " : "binc ", 0) * 3 / 4;
                if (ms > left / 2) ms = left / 2;
            }
            go(ms ? ms : 1 << 30, depth ? depth : MAXDEPTH);
        } else if (!strcmp(line, "quit")) break;
        fflush(stdout);
    }
    return 0;
}
