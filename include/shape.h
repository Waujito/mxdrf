#ifndef MX_SHAPE_H
#define MX_SHAPE_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MAX_SHAPE_DIMS 16

struct TensorShape {
	/**
	 * Shape is null-terminated array
	 */
	size_t shape[MAX_SHAPE_DIMS];
};

size_t mx_shape_depth(struct TensorShape *shape);
int mx_are_shapes_equal(struct TensorShape *a, struct TensorShape *b);
size_t mx_shape_storage_size(struct TensorShape *shape);

#ifdef __cplusplus
}
#endif

#endif /* MX_SHAPE_H */
