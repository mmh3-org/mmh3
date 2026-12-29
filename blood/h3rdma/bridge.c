#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef H3RDMA_VERBS
#include "../../crates/mmh3-rdma/src/rdma.c"
#else
#define MMH3_RDMA_PARTS 4
#define MMH3_RDMA_NAME_BYTES 64
typedef struct { int id; } Mmh3Rdma;
typedef struct { int id; } Mmh3RdmaLink;
typedef struct {
    uint32_t queue_pair, sequence;
    uint16_t local_id;
    uint8_t global_id[16];
} Mmh3RdmaAddress;
typedef struct {
    Mmh3RdmaLink *link;
    void *region;
    char *local;
    size_t bytes;
    uint64_t remote_address;
    uint32_t remote_key;
} Mmh3RdmaPart;
#ifdef H3RDMA_TEST
#include "tests/fixture.c"
#else
static int mmh3_rdma_device_names(char *names, int capacity) { return 0; }
static Mmh3Rdma *mmh3_rdma_open(const char *name, int gid) { return NULL; }
static void mmh3_rdma_close(Mmh3Rdma *d) {}
static Mmh3RdmaLink *mmh3_rdma_link_open(Mmh3Rdma *d) { return NULL; }
static void mmh3_rdma_link_close(Mmh3RdmaLink *l) {}
static int mmh3_rdma_link_address(Mmh3RdmaLink *l, Mmh3RdmaAddress *a) { return -1; }
static int mmh3_rdma_link_connect(Mmh3RdmaLink *l, const Mmh3RdmaAddress *a) { return -1; }
static void *mmh3_rdma_register(Mmh3Rdma *d, void *p, size_t n, uint32_t *k) { return NULL; }
static void mmh3_rdma_unregister(void *p) {}
static int mmh3_rdma_read_all(const Mmh3RdmaPart *p, int n, int ms) { return -1; }
static int mmh3_rdma_write_all(const Mmh3RdmaPart *p, int n, int ms) { return -1; }
#endif
#endif

#define PATHS MMH3_RDMA_PARTS
#define WIDTH MMH3_RDMA_NAME_BYTES
_Static_assert(PATHS == 4 && WIDTH == 64 && sizeof(size_t) == 8, "unexpected RDMA ABI");

typedef struct {
    Mmh3Rdma *path[PATHS];
    int count;
    atomic_int refs;
} Device;
typedef struct {
    Device *device;
    Mmh3RdmaLink *path[PATHS];
    int connected;
} Link;
typedef struct {
    Device *device;
    void *path[PATHS];
    char *data;
    uint64_t size;
} Region;

static int compare_names(const void *a, const void *b) { return strcmp(a, b); }

int h3rdma_names(char *names) {
    int n = mmh3_rdma_device_names(names, PATHS);
    if (n > 1) qsort(names, n, WIDTH, compare_names);
    return n;
}

void h3rdma_close(Device *d) {
    if (--d->refs) return;
    for (int i = 0; i < d->count; i++) mmh3_rdma_close(d->path[i]);
    free(d);
}

int h3rdma_open(const char *name, uint64_t length, int gid, Device **out) {
    if (length >= WIDTH || (length && (!name || memchr(name, 0, length)))) return -1;
    char names[PATHS][WIDTH] = {0};
    int n = 1;
    if (length) memcpy(names[0], name, length);
    else n = h3rdma_names(names[0]);
    Device *d = calloc(1, sizeof *d);
    if (!d) return -1;
    atomic_init(&d->refs, 1);
    for (int i = 0; i < n; i++) {
        Mmh3Rdma *p = mmh3_rdma_open(names[i], gid);
        if (p) d->path[d->count++] = p;
    }
    if (!d->count) { h3rdma_close(d); return 0; }
    *out = d;
    return d->count;
}

static void disconnect(Link *l) {
    for (int i = 0; i < l->device->count; i++) {
        if (l->path[i]) mmh3_rdma_link_close(l->path[i]);
        l->path[i] = NULL;
    }
    l->connected = -1;
}

void h3rdma_unlink(Link *l) {
    disconnect(l);
    h3rdma_close(l->device);
    free(l);
}

int h3rdma_link(Device *d, Link **out) {
    Link *l = calloc(1, sizeof *l);
    if (!l) return -1;
    l->device = d;
    d->refs++;
    for (int i = 0; i < d->count; i++) {
        l->path[i] = mmh3_rdma_link_open(d->path[i]);
        if (!l->path[i]) { h3rdma_unlink(l); return -1; }
    }
    *out = l;
    return 0;
}

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "RDMA wire addresses require a little-endian host"
#endif

int h3rdma_address(Link *l, uint64_t i, uint8_t *bytes) {
    if (i >= (uint64_t)l->device->count || !l->path[i]) return -1;
    Mmh3RdmaAddress a = {0};
    int status = mmh3_rdma_link_address(l->path[i], &a);
    memcpy(bytes, &a.queue_pair, 4);
    memcpy(bytes + 4, &a.sequence, 4);
    memcpy(bytes + 8, &a.local_id, 2);
    memcpy(bytes + 10, a.global_id, 16);
    return status;
}

int h3rdma_connect(Link *l, uint64_t i, const uint8_t *bytes) {
    if (l->connected || i >= (uint64_t)l->device->count || !l->path[i]) return -1;
    Mmh3RdmaAddress a;
    memcpy(&a.queue_pair, bytes, 4);
    memcpy(&a.sequence, bytes + 4, 4);
    memcpy(&a.local_id, bytes + 8, 2);
    memcpy(a.global_id, bytes + 10, 16);
    int status = mmh3_rdma_link_connect(l->path[i], &a);
    if (status) disconnect(l);
    else if (i + 1 == (uint64_t)l->device->count) l->connected = 1;
    return status;
}

void h3rdma_unregister(Region *r) {
    for (int i = 0; i < r->device->count; i++)
        if (r->path[i]) mmh3_rdma_unregister(r->path[i]);
    free(r->data);
    h3rdma_close(r->device);
    free(r);
}

int h3rdma_register(Device *d, uint64_t size, Region **out, uint64_t *address, uint32_t *keys) {
    if (!size) return -1;
    Region *r = calloc(1, sizeof *r);
    if (!r) return -1;
    r->device = d;
    d->refs++;
    r->size = size;
    r->data = calloc(1, size);
    if (!r->data) { h3rdma_unregister(r); return -1; }
    for (int i = 0; i < d->count; i++) {
        r->path[i] = mmh3_rdma_register(d->path[i], r->data, size, keys + i);
        if (!r->path[i]) { h3rdma_unregister(r); return -1; }
    }
    *address = (uintptr_t)r->data;
    *out = r;
    return 0;
}

static int contains(const Region *r, uint64_t offset, uint64_t bytes) {
    return offset <= r->size && bytes <= r->size - offset;
}

int h3rdma_put(Region *r, uint64_t offset, const void *p, uint64_t n) {
    if (!contains(r, offset, n)) return -1;
    if (n) memcpy(r->data + offset, p, n);
    return 0;
}

int h3rdma_get(Region *r, uint64_t offset, void *p, uint64_t n) {
    if (!contains(r, offset, n)) return -1;
    if (n) memcpy(p, r->data + offset, n);
    return 0;
}

int h3rdma_transfer(Link *l, Region *r, uint64_t offset, uint64_t address,
                    const uint32_t *keys, int count, uint64_t bytes, uint64_t each,
                    int ms, int writing) {
    if (l->device != r->device || l->connected != 1) return -1;
    if (count < 1 || count > l->device->count || each > bytes / (uint64_t)count ||
        !contains(r, offset, bytes) || bytes > UINT64_MAX - address) return -1;
    Mmh3RdmaPart parts[PATHS];
    for (int i = 0; i < count; i++) {
        uint64_t start = i * each;
        parts[i] = (Mmh3RdmaPart){l->path[i], r->path[i], r->data + offset + start,
            i + 1 == count ? bytes - start : each, address + start, keys[i]};
    }
    int status = writing ? mmh3_rdma_write_all(parts, count, ms)
                         : mmh3_rdma_read_all(parts, count, ms);
    // A failed poll can leave work in flight against the registered memory.
    if (status) disconnect(l);
    return status;
}
