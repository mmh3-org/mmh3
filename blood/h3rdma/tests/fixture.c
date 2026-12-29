#include <assert.h>
#include <pthread.h>

typedef struct Registration {
    char *base;
    size_t size;
    int id;
    struct Registration *next;
} Registration;

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static Registration *regions;
static int links, devices;

static int mmh3_rdma_device_names(char *names, int capacity) {
    assert(capacity == 4);
    strcpy(names, "b");
    strcpy(names + 64, "a");
    return 2;
}
static Mmh3Rdma *mmh3_rdma_open(const char *name, int gid) {
    if (gid != 3 || (*name != 'a' && *name != 'b')) return NULL;
    Mmh3Rdma *d = malloc(sizeof *d);
    d->id = *name - 'a';
    pthread_mutex_lock(&lock);
    devices++;
    pthread_mutex_unlock(&lock);
    return d;
}
static void mmh3_rdma_close(Mmh3Rdma *d) {
    free(d);
    pthread_mutex_lock(&lock);
    if (!--devices) assert(!links && !regions);
    pthread_mutex_unlock(&lock);
}
static Mmh3RdmaLink *mmh3_rdma_link_open(Mmh3Rdma *d) {
    Mmh3RdmaLink *l = malloc(sizeof *l);
    l->id = d->id;
    pthread_mutex_lock(&lock);
    links++;
    pthread_mutex_unlock(&lock);
    return l;
}
static void mmh3_rdma_link_close(Mmh3RdmaLink *l) {
    pthread_mutex_lock(&lock);
    links--;
    pthread_mutex_unlock(&lock);
    free(l);
}
static int mmh3_rdma_link_address(Mmh3RdmaLink *l, Mmh3RdmaAddress *a) {
    a->queue_pair = 0x228 + l->id;
    a->sequence = 0xee6711;
    a->local_id = 0x1234;
    a->global_id[15] = 229;
    return 0;
}
static int mmh3_rdma_link_connect(Mmh3RdmaLink *l, const Mmh3RdmaAddress *a) {
    return a->queue_pair == 0x228u + l->id && a->sequence == 0xee6711 &&
           a->local_id == 0x1234 && a->global_id[15] == 229 ? 0 : -2;
}
static void *mmh3_rdma_register(Mmh3Rdma *d, void *p, size_t n, uint32_t *k) {
    if (n == 7 && d->id == 1) return NULL;
    *k = 40 + d->id;
    Registration *r = malloc(sizeof *r);
    if (!r) return NULL;
    pthread_mutex_lock(&lock);
    *r = (Registration){p, n, d->id, regions};
    regions = r;
    pthread_mutex_unlock(&lock);
    return r;
}

static void mmh3_rdma_unregister(void *p) {
    pthread_mutex_lock(&lock);
    Registration **slot = &regions;
    while (*slot && *slot != p) slot = &(*slot)->next;
    assert(*slot);
    *slot = (*slot)->next;
    pthread_mutex_unlock(&lock);
    free(p);
}

static int covers(const Registration *r, uintptr_t address, size_t bytes) {
    uintptr_t offset = address - (uintptr_t)r->base;
    return offset <= r->size && bytes <= r->size - offset;
}

static int valid_parts(const Mmh3RdmaPart *p, int n) {
    assert(n == 1 || n == 2);
    size_t total = p[0].bytes;
    if (n == 2) {
        total += p[1].bytes;
        assert(p[0].bytes == total / 8192 * 4096);
        assert(p[1].local == p[0].local + p[0].bytes);
        assert(p[1].remote_address == p[0].remote_address + p[0].bytes);
    }
    for (int i = 0; i < n; i++) {
        int id = p[i].link->id;
        Registration *local = p[i].region;
        assert(n == 1 || id == i);
        assert(local->id == id && local->base == ((Registration *)p->region)->base);
        assert(covers(local, (uintptr_t)p[i].local, p[i].bytes));
        if (p[i].remote_key != 40u + id) return 0;
        Registration *peer = regions;
        while (peer && (peer->id != id || !covers(peer, p->remote_address, total)))
            peer = peer->next;
        if (!peer) return 0;
    }
    return 1;
}

static int copy_parts(const Mmh3RdmaPart *p, int n, int ms, int writing) {
    if (ms == 1) return -42;
    if (ms <= 0) return -1;
    pthread_mutex_lock(&lock);
    int valid = valid_parts(p, n);
    if (valid) {
        for (int i = 0; i < n; i++) {
            void *peer = (void *)(uintptr_t)p[i].remote_address;
            if (writing) memmove(peer, p[i].local, p[i].bytes);
            else memmove(p[i].local, peer, p[i].bytes);
        }
    }
    pthread_mutex_unlock(&lock);
    return valid ? 0 : -2;
}
static int mmh3_rdma_read_all(const Mmh3RdmaPart *p, int n, int ms) {
    return copy_parts(p, n, ms, 0);
}
static int mmh3_rdma_write_all(const Mmh3RdmaPart *p, int n, int ms) {
    return copy_parts(p, n, ms, 1);
}
