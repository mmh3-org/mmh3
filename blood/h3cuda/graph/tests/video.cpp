#include "../video.h"

#include <cassert>
#include <cstdint>

int main() {
    video::Shape s = {24, 16, 2, 2, 2, 3, 2, 2, 3, 3, 3, 1, 1, 0, 0};
    assert(s.valid());
    assert(s.depth() == 54);
    uint64_t i = 0;
    assert(!s.source(0, 0, i));
    assert(!s.source(12, 9 * 2, i));
    assert(s.source(0, 18 * 2, i) && i == 8);
    assert(s.source(0, 22 * 2 + 1, i) && i == 1);
    assert(s.source(5, 26 * 2, i) && i == 2);
    assert(s.source(17, 26 * 2, i) && i == 26);
    assert(s.source(18, 13 * 2, i) && i == 24);

    s.zeros = 1;
    assert(!s.source(0, 4 * 2, i));
    assert(!s.source(0, 9 * 2, i));
    assert(s.source(0, 13 * 2, i) && i == 0);
    assert(s.source(0, 22 * 2 + 1, i) && i == 13);
    assert(!s.source(6, 22 * 2, i));
    assert(!s.source(11, 17 * 2, i));

    s = {8, 32, 16, 3, 4, 4, 2, 2, 2, 3, 3, 2, 2, 0, 0};
    assert(s.valid());
    assert(s.source(7, 26 * 16 + 4, i) && i == (2 * 16 + 2 * 4 + 2) * 16 + 4);
    s.rows = 7;
    assert(!s.valid());
    s.rows = 8;
    s.time_stride = 0;
    assert(!s.valid());
    s.time_stride = 1;
    s.channels = UINT32_MAX;
    assert(!s.valid());
}
