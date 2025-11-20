#ifndef MX_MALLOCATOR_H
#define MX_MALLOCATOR_H

#include <stddef.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

inline static void *mx_malloc(size_t data_size) {
	return malloc(data_size);
};

inline static void mx_free(void *ptr) {
	return free(ptr);
};

#ifdef __cplusplus
}
#endif

#endif /* MX_MALLOCATOR_H */
