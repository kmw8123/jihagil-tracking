// One translation unit. The five included sources are unmodified.
#include <iostream>
#include <stdexcept>
#include <iterator>
#ifndef _WIN32
// The original Windows exports are unnecessary in a stand-alone executable.
#define __declspec(x)
#endif
#include "stage8_progress/native.cpp"
#ifndef _WIN32
#undef __declspec
#endif

namespace {
// Flat buffers match the original C API. Synthetic local coordinates only.
// [x, y, floor, connected component before adding gate arcs]
const double points[] = {
    0,0,0,0, 1,0,0,0, 2,0,0,0,                    // 0..2 unpaid
    3,0,0,1, 4,0,0,1, 5,0,0,1, 6,0,0,1,          // 3..6 paid
    8,0,1,2, 9,0,1,2, 10,0,1,2,                   // 7..9 upstairs
    1,1,0,3, 2,1,0,3, 3,1,0,3                     // 10..12 across a wall
};
const double elev[] = {0,0,0,0,0,0,0,4,4,4,0,0,0};
const int edges[] = {0,1, 1,2, 3,4, 4,5, 5,6, 7,8, 8,9, 10,11, 11,12};
const int facilities[] = {2,3,1,2,3, 6,7,2,-1,-1};
static_assert(std::size(points) == 4*std::size(elev));

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void exercise(Lag* lag) {
    // Stand-ins for causal outputs of the previous tracker, not a reference route.
    // aim[2] is behind the wall, aim[4] would require a reverse gate crossing.
    const int baseline[] = {0,1,2,3,4,5,6,6,6,6,6,7,8,9};
    const int aim[]      = {0,1,11,3,1,5,6,6,6,6,6,7,8,9};
    const double height[] = {0,0,0,0,0,0,0,.8,1.6,2.4,3.2,4,4,4};
    constexpr int n = int(std::size(baseline));
    static_assert(std::size(aim)==n && std::size(height)==n);
    double b[20*n] = {};
    Frame out[n] = {};
    for (int t=0; t<n; ++t) {
        double* r = b+20*t;
        const int v = baseline[t];
        // During the stair movement the display remains at the entrance.
        r[2] = t>=7 && t<=10 ? 6.+.4*(t-6) : points[4*v];
        r[3] = points[4*v+1];
        r[0] = t ? r[2]-b[20*(t-1)+2] : 0.;
        r[4] = r[5] = r[9] = v;
        r[6] = points[4*v+2];
        r[7] = t==11 ? 6 : -1;
        r[8] = t==11 ? 11 : -1;
        r[10] = t==11 ? 1 : -1;
        r[11] = t==3 ? 0 : -1;
        r[12] = t==11;
        r[17] = r[2];
        r[18] = r[3];
        r[19] = height[t];
    }
    progress(lag,n,b,aim,elev,1,out);
    std::cout << "tick,aim,id,smoothed,link,gate,correction,arrival,window,redo\n";
    for (int t=0;t<n;++t) {
        const auto& f = out[t];
        std::cout << t << ',' << aim[t] << ',' << f.id << ',' << f.smoothed << ','
                  << f.link << ',' << f.gate << ',' << f.correction << ','
                  << f.arrival << ',' << f.window << ',' << f.redo << '\n';
        check(f.id >= 0 && f.id < 10, "crossed wall");
        check(f.arrival <= t && f.window <= W, "invalid history window");
        check(f.gate == (t==3 ? 0 : -1), "incorrect gate event");
        check(f.link == (t==11 ? 1 : -1), "incorrect stair event");
    }
    check(out[2].id==2 && out[4].id==4, "invalid candidate fallback");
    check(out[10].smoothed==6 && out[11].correction==1 && out[11].id==7,
          "inconsistent stair endpoints");
    check(out[n-1].id==9, "unexpected end");

    // Even if the proposed AND baseline positions both jump to the wrong
    // side of the gate, reverse travel through a one-way gate is blocked.
    double blocked[40] = {};
    const int reverse[] = {3,2};
    for(int t=0;t<2;++t) {
        auto r = blocked + 20*t;
        r[0]=-t;
        r[2]=r[4]=r[5]=r[9]=reverse[t];
        r[7]=r[8]=r[10]=r[11]=-1;
    }
    Frame held[2] = {};
    progress(lag,2,blocked,reverse,elev,1,held);
    check(held[1].id==3 && held[1].gate==-1,"one-way gate bypassed");
    std::cerr << "PASS: synthetic progress, wall, gate, stairs, reverse gate\n";
}
}

int main() {
    Model* model = create(int(std::size(elev)),points,int(std::size(edges)/2),edges,
                          int(std::size(facilities)/5),facilities);
    Lag* lag = allocate_lag(model);
    int status=0;
    try { exercise(lag); }
    catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; status=1; }
    release_lag(lag);
    release(model);
    return status;
}
