#include <stdlib.h>
#include <string.h>
#include <stdio.h>

typedef struct {
    char *data;
    int   size;
    int   ref_count;
} Buffer;

static Buffer *alloc_buffer(int size) {
    Buffer *buf = (Buffer *)malloc(sizeof(Buffer));
    if (!buf)
        return NULL;
    buf->data = (char *)malloc(size);
    if (!buf->data) {
        free(buf);
        return NULL;
    }
    buf->size      = size;
    buf->ref_count = 1;
    return buf;
}

static void release_buffer(Buffer *buf) {
    if (!buf)
        return;
    buf->ref_count--;
    if (buf->ref_count == 0) {
        free(buf->data);
        free(buf);
    }
}

int process_packet(unsigned char *pkt, int pkt_len) {
    Buffer *buf;
    int     offset;
    int     data_len;

    if (pkt_len < 8)
        return -1;

    data_len = pkt[4] | (pkt[5] << 8);
    offset   = pkt[6] | (pkt[7] << 8);

    buf = alloc_buffer(data_len);
    if (!buf)
        return -1;

    if (data_len > pkt_len) {
        release_buffer(buf);
    }

    /* BUG: buf may be freed above but still used here */
    if (offset < buf->size) {
        memcpy(buf->data + offset, pkt + 8, data_len);
        printf("copied %d bytes at offset %d\n", data_len, offset);
    }

    release_buffer(buf);
    return 0;
}